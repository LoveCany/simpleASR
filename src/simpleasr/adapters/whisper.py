from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from ..config import AppConfig
from ..cuda import configure_cuda_dlls, select_device
from ..execution import ExecutionPlan, report_ignored_options, resolve_execution_plan
from ..types import TimedUnit, Transcript
from .base import ASRAdapter, ProgressCallback, require_local_model


class FasterWhisperAdapter(ASRAdapter):
    def __init__(self, version: str, config: AppConfig | ExecutionPlan, base: Path | None = None) -> None:
        self.name = f"faster-whisper-{version}"
        if isinstance(config, ExecutionPlan):
            plan = config
            if plan.capability.name != self.name:
                raise ValueError("Whisper adapter version does not match execution plan")
        else:
            if base is None:
                raise ValueError("configuration base path is required")
            plan = resolve_execution_plan(replace(config, engine=self.name), base)
            report_ignored_options(plan)
        config = plan.config
        model = plan.model(self.name)
        require_local_model(model.path, model.label)
        self.device = select_device(plan.requested_device)
        if self.device.startswith("cuda"):
            configure_cuda_dlls()
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("faster-whisper is not installed") from exc
        if self.device.startswith("cuda"):
            index = int(self.device.split(":", 1)[1]) if ":" in self.device else 0
            runtime = "cuda"
        else:
            index, runtime = 0, "cpu"
        self.plan = plan
        self.config = config
        self.model = WhisperModel(
            str(model.path),
            device=runtime,
            device_index=index,
            compute_type=plan.precision_for(self.device),
            local_files_only=True,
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
