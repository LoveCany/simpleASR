from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..config import AppConfig, resolve_path
from ..cuda import select_device
from ..types import TimedUnit, Transcript
from .base import ASRAdapter, ProgressCallback, require_local_model

_LANGUAGES = {"ja": "Japanese", "en": "English", "zh": "Chinese", "ko": "Korean"}


@dataclass(slots=True)
class _ChunkResult:
    text: str
    language: str
    time_stamps: object | None


def _report(
    progress: ProgressCallback | None,
    stage: str,
    current: int,
    total: int,
    processed_s: float | None = None,
    total_s: float | None = None,
) -> None:
    if progress:
        progress(stage, current, total, processed_s, total_s)


def _processed_seconds(chunks, completed: int, total_s: float) -> float:
    if completed <= 0:
        return 0.0
    if completed >= len(chunks):
        return total_s
    # The next chunk's absolute offset is the exact end of the completed range.
    return min(float(chunks[completed][1]), total_s)


def _validate_window(target_s: float, search_s: float, hard_limit_s: float, energy_window_ms: float = 100.0) -> None:
    if target_s <= 0:
        raise ValueError("alignment.max_window_s must be positive")
    if search_s < 0:
        raise ValueError("alignment.boundary_search_s cannot be negative")
    if energy_window_ms <= 0:
        raise ValueError("alignment.energy_window_ms must be positive")
    if target_s + search_s > hard_limit_s:
        raise ValueError(
            "alignment.max_window_s + alignment.boundary_search_s "
            f"must not exceed the ForcedAligner limit ({hard_limit_s:g}s)"
        )


def _items(alignment):
    return getattr(alignment, "items", alignment) if alignment else ()


def _merge_chunk_results(results, offsets_s: list[float]) -> tuple[str, str, list[TimedUnit]]:
    texts: list[str] = []
    languages: list[str] = []
    units: list[TimedUnit] = []
    for result, offset_s in zip(results, offsets_s, strict=True):
        if result.text:
            texts.append(str(result.text))
        language = str(result.language or "")
        if language and (not languages or languages[-1] != language):
            languages.append(language)
        for item in _items(result.time_stamps):
            start_s = float(item.start_time) + offset_s
            end_s = float(item.end_time) + offset_s
            if str(item.text) and end_s > start_s:
                units.append(TimedUnit(str(item.text), round(start_s * 1000), round(end_s * 1000)))
    return "".join(texts), "/".join(languages), units


class Qwen3ASRAdapter(ASRAdapter):
    name = "qwen3-asr-1.7b"

    def __init__(self, config: AppConfig, base: Path, progress: ProgressCallback | None = None) -> None:
        if not config.alignment.enabled:
            raise ValueError("Qwen3-ASR requires alignment.enabled=true for ASS timestamps")
        asr_path, aligner_path = (
            resolve_path(config.models.qwen3_asr, base),
            resolve_path(config.models.qwen3_aligner, base),
        )
        require_local_model(asr_path, "Qwen3-ASR-1.7B")
        require_local_model(aligner_path, "Qwen3-ForcedAligner-0.6B")
        self.device = select_device(config.inference.device)
        try:
            import torch
            from qwen_asr import Qwen3ASRModel
            from qwen_asr.inference.utils import (
                MAX_FORCE_ALIGN_INPUT_SECONDS,
                SAMPLE_RATE,
                normalize_audios,
                split_audio_into_chunks,
            )
        except ImportError as exc:
            raise RuntimeError("qwen-asr is not installed") from exc
        _validate_window(
            config.alignment.max_window_s,
            config.alignment.boundary_search_s,
            MAX_FORCE_ALIGN_INPUT_SECONDS,
            config.alignment.energy_window_ms,
        )
        if self.device.startswith("cuda"):
            dtype = (
                torch.bfloat16
                if config.inference.precision in {"auto", "bfloat16"}
                else getattr(torch, config.inference.precision)
            )
            device_map = self.device
        else:
            dtype, device_map = torch.float32, "cpu"
        self.config = config
        self.torch = torch
        self.language = _LANGUAGES.get(config.inference.language, config.inference.language)
        self.sample_rate = SAMPLE_RATE
        self.normalize_audios = normalize_audios
        self.split_audio_into_chunks = split_audio_into_chunks
        aligner_device = "cpu" if config.qwen.staged_gpu and self.device.startswith("cuda") else device_map
        _report(progress, "load-qwen-models", 0, 2)
        self.model = Qwen3ASRModel.from_pretrained(
            str(asr_path),
            dtype=dtype,
            device_map=device_map,
            max_inference_batch_size=config.qwen.max_inference_batch_size,
            max_new_tokens=config.qwen.max_new_tokens,
            forced_aligner=str(aligner_path),
            forced_aligner_kwargs={"dtype": dtype, "device_map": aligner_device},
            local_files_only=True,
        )
        _report(progress, "load-qwen-models", 2, 2)

    def _empty_cuda_cache(self) -> None:
        if self.device.startswith("cuda"):
            self.torch.cuda.empty_cache()

    def _raise_oom(self, stage: str, exc: BaseException) -> None:
        self._empty_cuda_cache()
        raise RuntimeError(
            f"CUDA ran out of memory during Qwen {stage}. "
            "qwen.max_inference_batch_size is already limited to one; "
            f"reduce alignment.max_window_s from {self.config.alignment.max_window_s:g} "
            "to 120, 90, or 60 seconds."
        ) from exc

    def _activate_asr(self) -> None:
        if self.config.qwen.staged_gpu and self.device.startswith("cuda"):
            self.model.forced_aligner.model.to("cpu")
            self._empty_cuda_cache()
            self.model.model.to(self.device)

    def _activate_aligner(self) -> None:
        if self.config.qwen.staged_gpu and self.device.startswith("cuda"):
            self.model.model.to("cpu")
            self._empty_cuda_cache()
            self.model.forced_aligner.model.to(self.device)

    def transcribe(self, audio: Path, progress: ProgressCallback | None = None) -> Transcript:
        _report(progress, "split-audio", 0, 1)
        waveform = self.normalize_audios(str(audio))[0]
        total_audio_s = len(waveform) / float(self.sample_rate)
        chunks = self.split_audio_into_chunks(
            wav=waveform,
            sr=self.sample_rate,
            max_chunk_sec=self.config.alignment.max_window_s,
            search_expand_sec=self.config.alignment.boundary_search_s,
            min_window_ms=self.config.alignment.energy_window_ms,
        )
        _report(progress, "split-audio", 1, 1, total_audio_s, total_audio_s)

        # Run both stages sequentially. Keeping the 1.7B ASR and 0.6B aligner on
        # the GPU together wastes scarce VRAM even though they never execute together.
        self._activate_asr()
        raw_results = []
        _report(progress, "qwen-transcribe", 0, len(chunks), 0.0, total_audio_s)
        for index, (wave, _) in enumerate(chunks, 1):
            try:
                raw_results.append(
                    self.model.transcribe(
                        audio=(wave, self.sample_rate),
                        context=self.config.inference.context,
                        language=self.language,
                        return_time_stamps=False,
                    )[0]
                )
            except self.torch.cuda.OutOfMemoryError as exc:
                self._raise_oom("transcription", exc)
            self._empty_cuda_cache()
            _report(
                progress,
                "qwen-transcribe",
                index,
                len(chunks),
                _processed_seconds(chunks, index, total_audio_s),
                total_audio_s,
            )

        try:
            self._activate_aligner()
        except self.torch.cuda.OutOfMemoryError as exc:
            self._raise_oom("model switch", exc)
        results: list[_ChunkResult] = []
        _report(progress, "qwen-align", 0, len(chunks), 0.0, total_audio_s)
        for index, ((wave, _), raw) in enumerate(zip(chunks, raw_results, strict=True), 1):
            text = str(raw.text or "")
            language = str(raw.language or self.language)
            alignment = None
            if text.strip():
                try:
                    alignment = self.model.forced_aligner.align(
                        audio=(wave, self.sample_rate),
                        text=text,
                        language=language,
                    )[0]
                except self.torch.cuda.OutOfMemoryError as exc:
                    self._raise_oom("alignment", exc)
            results.append(_ChunkResult(text, language, alignment))
            self._empty_cuda_cache()
            _report(
                progress,
                "qwen-align",
                index,
                len(chunks),
                _processed_seconds(chunks, index, total_audio_s),
                total_audio_s,
            )

        if self.config.qwen.staged_gpu and self.device.startswith("cuda"):
            self.model.forced_aligner.model.to("cpu")
            self._empty_cuda_cache()
        offsets_s = [float(offset) for _, offset in chunks]
        text, language, units = _merge_chunk_results(results, offsets_s)
        if not units:
            raise RuntimeError("Qwen3 ForcedAligner returned no timestamps")
        return Transcript(
            self.name,
            language or self.language,
            text,
            units,
            {
                "alignment": "Qwen3-ForcedAligner-0.6B",
                "chunk_strategy": "low-energy/no-overlap/no-gap",
                "chunk_count": len(chunks),
                "chunk_offsets_s": offsets_s,
                "target_window_s": self.config.alignment.max_window_s,
                "inference_batch_size": self.config.qwen.max_inference_batch_size,
                "staged_gpu": self.config.qwen.staged_gpu,
            },
        )
