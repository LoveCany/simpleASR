from __future__ import annotations

import logging
from pathlib import Path

from ..chunking import ChunkPlan, PlannedChunk, plan_legacy_chunks
from ..config import AppConfig, resolve_path
from ..cuda import select_device
from ..media import AudioSource
from ..staged import LocalTimedUnit, RecognizedSpan, assemble_legacy, report, run_staged
from ..timeline import AudioTimeline
from ..types import Transcript
from .base import ASRAdapter, ProgressCallback, require_local_model

_LANGUAGES = {"ja": "Japanese", "en": "English", "zh": "Chinese", "ko": "Korean"}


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
        self.hard_limit_s = MAX_FORCE_ALIGN_INPUT_SECONDS
        self.normalize_audios = normalize_audios
        self.split_audio_into_chunks = split_audio_into_chunks
        aligner_device = "cpu" if config.qwen.staged_gpu and self.device.startswith("cuda") else device_map
        report(progress, "load-qwen-models", 0, 2)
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
        report(progress, "load-qwen-models", 2, 2)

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

    def _plan(self, audio: Path, source: AudioSource | None) -> ChunkPlan:
        waveform = self.normalize_audios(str(audio))[0]
        timeline = AudioTimeline(self.sample_rate, len(waveform))
        if source is not None and (
            source.timeline.sample_rate != timeline.sample_rate or source.timeline.sample_count != timeline.sample_count
        ):
            raise ValueError("Qwen normalized waveform does not match media audio timeline")
        # The path-only API has no media identity; this identifier is run-local.
        audio_id = source.audio_id if source else f"normalized:{audio}"
        chunks = self.split_audio_into_chunks(
            wav=waveform,
            sr=self.sample_rate,
            max_chunk_sec=self.config.alignment.max_window_s,
            search_expand_sec=self.config.alignment.boundary_search_s,
            min_window_ms=self.config.alignment.energy_window_ms,
        )
        return plan_legacy_chunks(
            audio_id, source.timeline if source else timeline, waveform, chunks, self.hard_limit_s
        )

    def _recognize(self, chunk: PlannedChunk) -> tuple[str, str]:
        try:
            raw = self.model.transcribe(
                audio=(chunk.waveform, self.sample_rate),
                context=self.config.inference.context,
                language=self.language,
                return_time_stamps=False,
            )[0]
        except self.torch.cuda.OutOfMemoryError as exc:
            self._raise_oom("transcription", exc)
        return str(raw.text or ""), str(raw.language or self.language)

    def _align(self, span: RecognizedSpan) -> tuple[LocalTimedUnit, ...]:
        try:
            alignment = self.model.forced_aligner.align(
                audio=(span.chunk.waveform, self.sample_rate),
                text=span.text,
                language=span.language,
            )[0]
        except self.torch.cuda.OutOfMemoryError as exc:
            self._raise_oom("alignment", exc)
        items = getattr(alignment, "items", alignment) if alignment else ()
        return tuple(LocalTimedUnit(str(item.text), float(item.start_time), float(item.end_time)) for item in items)

    def _switch_to_alignment(self) -> None:
        try:
            self._activate_aligner()
        except self.torch.cuda.OutOfMemoryError as exc:
            self._raise_oom("model switch", exc)

    def _release_after_failure(self) -> None:
        # Attempt both moves even if one fails. Do not mask the original exception.
        if self.config.qwen.staged_gpu and self.device.startswith("cuda"):
            for model in (self.model.model, self.model.forced_aligner.model):
                try:
                    model.to("cpu")
                except Exception:
                    logging.getLogger(__name__).exception("Could not offload Qwen model after failure")
            try:
                self._empty_cuda_cache()
            except Exception:
                logging.getLogger(__name__).exception("Could not clear Qwen CUDA cache after failure")

    def transcribe_audio(self, audio: AudioSource, progress: ProgressCallback | None = None) -> Transcript:
        return self._transcribe(audio.path, progress, audio)

    def transcribe(self, audio: Path, progress: ProgressCallback | None = None) -> Transcript:
        return self._transcribe(audio, progress, None)

    def _transcribe(self, audio: Path, progress: ProgressCallback | None, source: AudioSource | None) -> Transcript:
        try:
            report(progress, "split-audio", 0, 1)
            plan = self._plan(audio, source)
            total_audio_s = float(plan.timeline.duration_s)
            report(progress, "split-audio", 1, 1, total_audio_s, total_audio_s)
            results = run_staged(
                plan,
                activate_recognition=self._activate_asr,
                recognize=self._recognize,
                activate_alignment=self._switch_to_alignment,
                align=self._align,
                after_chunk=self._empty_cuda_cache,
                progress=progress,
                stage_prefix="qwen",
            )
            if self.config.qwen.staged_gpu and self.device.startswith("cuda"):
                self.model.forced_aligner.model.to("cpu")
                self._empty_cuda_cache()
        except BaseException:
            self._release_after_failure()
            raise

        text, language, units = assemble_legacy(results)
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
                "chunk_count": len(plan.chunks),
                "chunk_offsets_s": [chunk.legacy_offset_s for chunk in plan.chunks],
                "target_window_s": self.config.alignment.max_window_s,
                "inference_batch_size": self.config.qwen.max_inference_batch_size,
                "staged_gpu": self.config.qwen.staged_gpu,
            },
        )
