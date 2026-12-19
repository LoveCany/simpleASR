from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

from ..artifacts import AcousticArtifact
from ..chunking import ChunkPlan, PlannedChunk, plan_contiguous_chunks, plan_legacy_chunks, validate_chunk_policy
from ..config import AppConfig
from ..cuda import select_device
from ..evidence import EvidenceBundle
from ..execution import ExecutionPlan, report_ignored_options, resolve_execution_plan, validate_alignment_window
from ..media import AudioSource
from ..speech import VadPolicy, detect_speech
from ..staged import LocalTimedUnit, RecognizedSpan, project_legacy, report, run_staged
from ..timeline import AudioTimeline
from ..types import Transcript
from .base import ASRAdapter, ProgressCallback, require_local_model


def _validate_window(target_s: float, search_s: float, hard_limit_s: float, energy_window_ms: float = 100.0) -> None:
    validate_alignment_window(target_s, search_s, hard_limit_s, energy_window_ms)


class Qwen3ASRAdapter(ASRAdapter):
    name = "qwen3-asr-1.7b"

    def __init__(
        self, config: AppConfig | ExecutionPlan, base: Path | None = None, progress: ProgressCallback | None = None
    ) -> None:
        if isinstance(config, ExecutionPlan):
            plan = config
            if plan.capability.name != "qwen3-asr":
                raise ValueError("Qwen adapter requires a Qwen execution plan")
        else:
            if base is None:
                raise ValueError("configuration base path is required")
            plan = resolve_execution_plan(replace(config, engine="qwen3-asr"), base)
            report_ignored_options(plan)
        if plan.language is None:
            raise ValueError("Qwen execution plan requires a language")
        config = plan.config
        asr, aligner = plan.model("qwen3-asr"), plan.model("qwen3-aligner")
        require_local_model(asr.path, asr.label)
        require_local_model(aligner.path, aligner.label)
        self.device = select_device(plan.requested_device)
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
        if plan.chunking == "legacy-low-energy":
            _validate_window(
                config.alignment.max_window_s,
                config.alignment.boundary_search_s,
                MAX_FORCE_ALIGN_INPUT_SECONDS,
                config.alignment.energy_window_ms,
            )
        else:
            validate_chunk_policy(
                config.chunking.target_s,
                config.chunking.search_s if plan.chunking == "vad-guided" else 0,
                MAX_FORCE_ALIGN_INPUT_SECONDS,
            )
        dtype = getattr(torch, plan.precision_for(self.device))
        device_map = self.device if self.device.startswith("cuda") else "cpu"
        self.plan = plan
        self.config = config
        self.torch = torch
        self.language = plan.language
        self.sample_rate = SAMPLE_RATE
        self.hard_limit_s = MAX_FORCE_ALIGN_INPUT_SECONDS
        self.normalize_audios = normalize_audios
        self.split_audio_into_chunks = split_audio_into_chunks
        aligner_device = "cpu" if config.qwen.staged_gpu and self.device.startswith("cuda") else device_map
        report(progress, "load-qwen-models", 0, 2)
        self.model = Qwen3ASRModel.from_pretrained(
            str(asr.path),
            dtype=dtype,
            device_map=device_map,
            max_inference_batch_size=config.qwen.max_inference_batch_size,
            max_new_tokens=config.qwen.max_new_tokens,
            forced_aligner=str(aligner.path),
            forced_aligner_kwargs={"dtype": dtype, "device_map": aligner_device},
            local_files_only=True,
        )
        report(progress, "load-qwen-models", 2, 2)

    def _empty_cuda_cache(self) -> None:
        if self.device.startswith("cuda"):
            self.torch.cuda.empty_cache()

    def _raise_oom(self, stage: str, exc: BaseException) -> None:
        self._empty_cuda_cache()
        key = "alignment.max_window_s" if self.config.chunking.strategy == "legacy-low-energy" else "chunking.target_s"
        target = (
            self.config.alignment.max_window_s
            if self.config.chunking.strategy == "legacy-low-energy"
            else self.config.chunking.target_s
        )
        raise RuntimeError(
            f"CUDA ran out of memory during Qwen {stage}. "
            "qwen.max_inference_batch_size is already limited to one; "
            f"reduce {key} from {target:g} to a shorter window."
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
        strategy = self.config.chunking.strategy
        if strategy != "legacy-low-energy":
            policy = self.config.chunking
            timeline = source.timeline if source else timeline
            ranges = None
            if strategy == "vad-guided":
                evidence = detect_speech(audio_id, timeline, waveform)
                ranges = evidence.speech_ranges(
                    VadPolicy(policy.vad_threshold, 0, policy.vad_min_silence_ms, policy.vad_speech_pad_ms)
                )
                if not ranges:
                    logging.getLogger(__name__).warning("VAD found no speech; preserving all samples with fixed cuts")
            elif strategy != "fixed":
                raise ValueError(f"unsupported chunking strategy: {strategy}")
            return plan_contiguous_chunks(
                audio_id,
                timeline,
                waveform,
                target_s=policy.target_s,
                search_s=policy.search_s if strategy == "vad-guided" else 0,
                hard_limit_s=self.hard_limit_s,
                speech_ranges=ranges,
                preferred_pause_ms=policy.preferred_pause_ms if strategy == "vad-guided" else 0,
            )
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
        return tuple(
            LocalTimedUnit(
                str(item.text),
                None if item.start_time is None else float(item.start_time),
                None if item.end_time is None else float(item.end_time),
            )
            for item in items
        )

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
        transcript, _ = self._transcribe(audio.path, progress, audio)
        self._require_timestamps(transcript)
        return transcript

    def transcribe(self, audio: Path, progress: ProgressCallback | None = None) -> Transcript:
        transcript, _ = self._transcribe(audio, progress, None)
        self._require_timestamps(transcript)
        return transcript

    @staticmethod
    def _require_timestamps(transcript: Transcript) -> None:
        if not transcript.units:
            raise RuntimeError("Qwen3 ForcedAligner returned no timestamps")

    def transcribe_artifact(self, audio: AudioSource, progress: ProgressCallback | None = None) -> AcousticArtifact:
        transcript, evidence = self._transcribe(audio.path, progress, audio)
        return AcousticArtifact.from_result(
            audio,
            transcript,
            evidence,
            plan=getattr(self, "plan", None),
            device=self.device,
            render_error=None if transcript.units else "Qwen3 ForcedAligner returned no timestamps",
        )

    def _transcribe(
        self, audio: Path, progress: ProgressCallback | None, source: AudioSource | None
    ) -> tuple[Transcript, EvidenceBundle]:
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

        text, language, units, evidence = project_legacy(results, plan.timeline.sample_rate)
        transcript = Transcript(
            self.name,
            language or self.language,
            text,
            units,
            {
                "alignment": "Qwen3-ForcedAligner-0.6B",
                "chunk_strategy": "low-energy/no-overlap/no-gap"
                if self.config.chunking.strategy == "legacy-low-energy"
                else self.config.chunking.strategy,
                "chunk_count": len(plan.chunks),
                "chunk_offsets_s": [
                    chunk.legacy_offset_s
                    if chunk.legacy_offset_s is not None
                    else float(plan.timeline.normalized_time_s(chunk.window.core.start))
                    for chunk in plan.chunks
                ],
                "target_window_s": self.config.alignment.max_window_s
                if self.config.chunking.strategy == "legacy-low-energy"
                else self.config.chunking.target_s,
                "inference_batch_size": self.config.qwen.max_inference_batch_size,
                "staged_gpu": self.config.qwen.staged_gpu,
            },
        )
        return transcript, evidence
