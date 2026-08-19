from __future__ import annotations

from pathlib import Path

from ..config import AppConfig, resolve_path
from ..cuda import configure_cuda_dlls, select_device
from ..types import TimedUnit, Transcript
from .base import ASRAdapter, ProgressCallback, require_local_model


class FasterWhisperAdapter(ASRAdapter):
    def __init__(self, version: str, config: AppConfig, base: Path) -> None:
        self.name = f"faster-whisper-{version}"
        value = config.models.faster_whisper_v2 if version == "v2" else config.models.faster_whisper_v3
        model_path = resolve_path(value, base)
        require_local_model(model_path, f"Whisper Large {version}")
        self.device = select_device(config.inference.device)
        if self.device.startswith("cuda"):
            configure_cuda_dlls()
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("faster-whisper is not installed") from exc
        if self.device.startswith("cuda"):
            index = int(self.device.split(":", 1)[1]) if ":" in self.device else 0
            compute = "float16" if config.inference.precision == "auto" else config.inference.precision
            runtime = "cuda"
        else:
            index, runtime = 0, "cpu"
            compute = "int8" if config.inference.precision == "auto" else config.inference.precision
        self.config = config
        self.model = WhisperModel(
            str(model_path), device=runtime, device_index=index, compute_type=compute, local_files_only=True
        )

    def transcribe(self, audio: Path, progress: ProgressCallback | None = None) -> Transcript:
        common, vad, own = self.config.inference, self.config.vad, self.config.whisper
        segments, info = self.model.transcribe(
            str(audio),
            language=common.language,
            task="transcribe",
            beam_size=common.beam_size,
            initial_prompt=common.context or None,
            condition_on_previous_text=common.condition_on_previous_text,
            temperature=0.0,
            word_timestamps=True,
            vad_filter=vad.enabled,
            vad_parameters={
                "threshold": vad.threshold,
                "min_speech_duration_ms": vad.min_speech_ms,
                "min_silence_duration_ms": vad.min_silence_ms,
                "speech_pad_ms": vad.speech_pad_ms,
                "max_speech_duration_s": common.max_segment_s,
            }
            if vad.enabled
            else None,
            hallucination_silence_threshold=own.hallucination_silence_s,
            repetition_penalty=own.repetition_penalty,
            no_repeat_ngram_size=own.no_repeat_ngram_size,
            multilingual=False,
            log_progress=True,
        )
        units: list[TimedUnit] = []
        texts: list[str] = []
        for segment in segments:
            if segment.text:
                texts.append(segment.text.strip())
            for word in segment.words or []:
                value = str(word.word or "")
                if value.strip() and word.start is not None and word.end is not None and word.end > word.start:
                    units.append(
                        TimedUnit(
                            value, round(word.start * 1000), round(word.end * 1000), getattr(word, "probability", None)
                        )
                    )
        return Transcript(
            self.name,
            getattr(info, "language", common.language),
            "".join(texts),
            units,
            {
                "duration_s": getattr(info, "duration", None),
                "duration_after_vad_s": getattr(info, "duration_after_vad", None),
                "alignment": "whisper-cross-attention",
            },
        )
