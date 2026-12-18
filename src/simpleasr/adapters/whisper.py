from __future__ import annotations

from dataclasses import replace
from math import isfinite
from pathlib import Path

from ..artifacts import AcousticArtifact
from ..config import AppConfig
from ..cuda import configure_cuda_dlls, select_device
from ..evidence import EvidenceBundle, RawSpan, RawTiming, raw_number
from ..execution import ExecutionPlan, report_ignored_options, resolve_execution_plan
from ..media import AudioSource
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
        transcript, _ = self._transcribe(audio)
        return transcript

    def transcribe_artifact(self, audio: AudioSource, progress: ProgressCallback | None = None) -> AcousticArtifact:
        transcript, evidence = self._transcribe(audio.path)
        return AcousticArtifact.from_result(audio, transcript, evidence, plan=self.plan, device=self.device)

    def _transcribe(self, audio: Path) -> tuple[Transcript, EvidenceBundle]:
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
        spans = []
        links = []
        language = getattr(info, "language", common.language)
        for index, segment in enumerate(segments):
            span_id = f"span-{index}"
            raw_units = []
            if segment.text:
                texts.append(segment.text.strip())
            for unit_index, word in enumerate(segment.words or []):
                raw_id = f"{span_id}/timing-{unit_index}"
                value = str(word.word or "")
                confidence = raw_number(getattr(word, "probability", None))
                raw_units.append(RawTiming(raw_id, value, raw_number(word.start), raw_number(word.end), confidence))
                if (
                    value.strip()
                    and word.start is not None
                    and word.end is not None
                    and isfinite(word.start * 1000)
                    and isfinite(word.end * 1000)
                    and word.end > word.start
                ):
                    start_ms, end_ms = round(word.start * 1000), round(word.end * 1000)
                    if start_ms >= 0 and end_ms > start_ms:
                        units.append(
                            TimedUnit(value, start_ms, end_ms, confidence if isinstance(confidence, float) else None)
                        )
                        links.append((raw_id,))
            spans.append(
                RawSpan(
                    span_id,
                    str(segment.text or ""),
                    str(language or ""),
                    "normalized-audio",
                    "word",
                    tuple(raw_units),
                    start_s=raw_number(getattr(segment, "start", None)),
                    end_s=raw_number(getattr(segment, "end", None)),
                )
            )
        transcript = Transcript(
            self.name,
            str(language or ""),
            "".join(texts),
            units,
            {
                "duration_s": getattr(info, "duration", None),
                "duration_after_vad_s": getattr(info, "duration_after_vad", None),
                "alignment": "whisper-cross-attention",
            },
        )
        return transcript, EvidenceBundle(tuple(spans), tuple(links))
