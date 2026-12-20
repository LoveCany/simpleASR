"""Versioned acoustic artifact independent of review.v1 and ASS presentation."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from importlib.metadata import PackageNotFoundError, version
from math import isfinite
from pathlib import Path
from typing import Any, Literal

from . import __version__
from .engines import MODEL_SPECS
from .evidence import EvidenceBundle, RawSpan, RawTiming
from .execution import ExecutionPlan
from .media import AudioSource
from .timeline import AudioTimeline, AudioWindow, SampleRange, validate_partition
from .types import TimedUnit, Transcript

SCHEMA = "simpleasr.acoustic.v1"


def _json_object(value: dict[str, Any]) -> str:
    if not isinstance(value, dict):
        raise ValueError("metadata and manifest must be JSON objects")
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class AudioReference:
    source_id: str
    audio_id: str
    timeline: AudioTimeline
    stream_index: int | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.source_id, str)
            or not self.source_id
            or not isinstance(self.audio_id, str)
            or not self.audio_id
        ):
            raise ValueError("artifact requires source and audio asset IDs")
        if not isinstance(self.timeline, AudioTimeline):
            raise ValueError("audio reference requires an exact audio timeline")
        if self.stream_index is not None and (type(self.stream_index) is not int or self.stream_index < 0):
            raise ValueError("audio stream index must be non-negative or unknown")

    @classmethod
    def from_audio(cls, audio: AudioSource) -> AudioReference:
        return cls(audio.source_id, audio.audio_id, audio.timeline, audio.stream_index)


@dataclass(frozen=True, slots=True)
class EffectiveUnit:
    id: str
    timing: TimedUnit
    raw_ids: tuple[str, ...]
    granularity: Literal["word", "segment", "unknown"] = "unknown"

    def __post_init__(self) -> None:
        if not isinstance(self.timing, TimedUnit):
            raise ValueError("effective unit requires a validated timed unit")
        if self.granularity not in ("word", "segment", "unknown"):
            raise ValueError("invalid effective timing granularity")
        if not isinstance(self.id, str) or not self.id or not isinstance(self.raw_ids, tuple):
            raise ValueError("effective unit requires an ID and evidence links")
        if not all(isinstance(raw_id, str) and raw_id for raw_id in self.raw_ids) or len(set(self.raw_ids)) != len(
            self.raw_ids
        ):
            raise ValueError("invalid effective evidence links")
        if (
            type(self.timing.start_ms) is not int
            or type(self.timing.end_ms) is not int
            or not isinstance(self.timing.text, str)
        ):
            raise ValueError("effective timestamps must be integer milliseconds")
        confidence = self.timing.confidence
        if confidence is not None and (type(confidence) not in (int, float) or not isfinite(confidence)):
            raise ValueError("effective confidence must be finite or unavailable")


def _granularity(raw_ids: tuple[str, ...], granularities: dict) -> Literal["word", "segment", "unknown"]:
    if not raw_ids:
        return "unknown"
    if any(raw_id not in granularities for raw_id in raw_ids):
        raise ValueError("effective unit references unknown raw timing")
    return "segment" if any(granularities[raw_id] == "segment" for raw_id in raw_ids) else "word"


@dataclass(frozen=True, slots=True)
class Issue:
    code: str
    target: str


def _manifest(plan: ExecutionPlan | None, device: str | None) -> dict[str, Any]:
    if plan is None:
        return {"application_version": __version__, "device": device, "plan": None}
    config = plan.config
    parameters = asdict(config.inference)
    for name in ("beam_size", "max_segment_s", "condition_on_previous_text"):
        if f"inference.{name}" in plan.inactive_options:
            parameters.pop(name, None)
    active = {"inference": parameters}
    if plan.capability.external_alignment:
        active.update(alignment=asdict(config.alignment), qwen=asdict(config.qwen))
        if plan.chunking != "legacy-low-energy":
            active["alignment"] = {"enabled": config.alignment.enabled}
            active["chunking"] = asdict(config.chunking)
            if plan.chunking == "fixed":
                active["chunking"] = {"strategy": "fixed", "target_s": config.chunking.target_s}
    else:
        active["whisper"] = asdict(config.whisper)
        active["vad"] = asdict(config.vad) if plan.native_vad_enabled else {"enabled": False}
    package = "qwen-asr" if plan.capability.adapter_family == "qwen" else "faster-whisper"
    try:
        backend_version = version(package)
    except PackageNotFoundError:
        backend_version = None
    return {
        "application_version": __version__,
        "backend_package": package,
        "backend_version": backend_version,
        "engine": plan.capability.name,
        "device": device,
        "requested_device": plan.requested_device,
        "precision": plan.precision_for(device) if device is not None else None,
        "language": plan.language,
        "stages": list(plan.stages),
        "chunking": plan.chunking,
        "models": [
            {
                "name": model.name,
                "expected_repository": MODEL_SPECS[model.name].repository,
                "revision": None,
                "local_path": str(model.path),
            }
            for model in plan.models
        ],
        "parameters": active,
    }


@dataclass(frozen=True, slots=True)
class AcousticArtifact:
    audio: AudioReference
    engine: str
    language: str
    text: str
    raw_spans: tuple[RawSpan, ...] | None
    effective_units: tuple[EffectiveUnit, ...]
    _metadata_json: str
    _manifest_json: str
    render_error: str | None = None

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) for value in (self.engine, self.language, self.text)) or not self.engine:
            raise ValueError("artifact requires engine, language and transcript text")
        if self.render_error is not None and (not isinstance(self.render_error, str) or not self.render_error):
            raise ValueError("render error must be a non-empty message")
        if not isinstance(self.audio, AudioReference) or not isinstance(self.effective_units, tuple):
            raise ValueError("invalid artifact audio or effective units")
        if self.raw_spans is not None and (
            not isinstance(self.raw_spans, tuple) or not all(isinstance(span, RawSpan) for span in self.raw_spans)
        ):
            raise ValueError("raw spans must be a tuple or unavailable")
        raw_ids = set()
        granularities = {}
        span_ids = set()
        for span in self.raw_spans or ():
            if span.id in span_ids:
                raise ValueError("duplicate raw span ID")
            span_ids.add(span.id)
            if span.window:
                span.window.validate_against(self.audio.audio_id, self.audio.timeline)
            for unit in span.units:
                if unit.id in raw_ids:
                    raise ValueError("duplicate raw timing ID")
                raw_ids.add(unit.id)
                granularities[unit.id] = span.granularity
        if span_ids & raw_ids:
            raise ValueError("span and timing IDs must be distinct")
        unit_ids = set()
        for unit in self.effective_units:
            if not isinstance(unit, EffectiveUnit):
                raise ValueError("invalid effective unit")
            if unit.id in unit_ids or unit.id in span_ids or unit.id in raw_ids:
                raise ValueError("duplicate effective unit ID")
            unit_ids.add(unit.id)
            if not set(unit.raw_ids) <= raw_ids:
                raise ValueError("effective unit references unknown raw timing")
            if self.raw_spans is not None and not unit.raw_ids:
                raise ValueError("effective unit requires raw evidence when capture is available")
            if unit.granularity != _granularity(unit.raw_ids, granularities):
                raise ValueError("effective timing granularity disagrees with raw evidence")
        _json_object(json.loads(self._metadata_json))
        manifest = json.loads(self._manifest_json)
        _json_object(manifest)
        if manifest.get("chunking") in ("legacy-low-energy", "fixed", "vad-guided") and self.raw_spans is not None:
            if any(span.window is None for span in self.raw_spans):
                raise ValueError("contiguous chunk evidence requires a source window per span")
            validate_partition((span.window.core for span in self.raw_spans if span.window), self.audio.timeline)

    @classmethod
    def from_result(
        cls,
        audio: AudioSource,
        transcript: Transcript,
        evidence: EvidenceBundle | None = None,
        *,
        plan: ExecutionPlan | None = None,
        device: str | None = None,
        render_error: str | None = None,
    ) -> AcousticArtifact:
        if evidence is None:
            evidence = EvidenceBundle(None, tuple(() for _ in transcript.units))
        if len(evidence.links) != len(transcript.units):
            raise ValueError("effective units and evidence links must have matching counts")
        granularities = {unit.id: span.granularity for span in evidence.spans or () for unit in span.units}
        units = tuple(
            EffectiveUnit(f"unit-{index}", unit, links, _granularity(links, granularities))
            for index, (unit, links) in enumerate(zip(transcript.units, evidence.links, strict=True))
        )
        return cls(
            AudioReference.from_audio(audio),
            transcript.engine,
            transcript.language,
            transcript.text,
            evidence.spans,
            units,
            _json_object(transcript.metadata),
            _json_object(_manifest(plan, device)),
            render_error,
        )

    def require_renderable(self) -> None:
        if self.render_error:
            raise RuntimeError(self.render_error)

    def to_transcript(self) -> Transcript:
        """Review v1 and ASS consume only the existing compatibility projection."""
        return Transcript(
            self.engine,
            self.language,
            self.text,
            [u.timing for u in self.effective_units],
            json.loads(self._metadata_json),
        )

    def with_refined_units(self, units: tuple[EffectiveUnit, ...], refinement: dict[str, Any]) -> AcousticArtifact:
        """Non-destructive one-to-one refinement; keep raw evidence and identities intact."""
        if [(u.id, u.raw_ids, u.granularity) for u in units] != [
            (u.id, u.raw_ids, u.granularity) for u in self.effective_units
        ]:
            raise ValueError("refinement must preserve effective unit identities and raw links")
        metadata = json.loads(self._metadata_json)
        metadata["refinement"] = refinement
        return replace(self, effective_units=units, _metadata_json=_json_object(metadata))

    def with_recovered_units(
        self,
        units: tuple[EffectiveUnit, ...],
        recovery: dict[str, Any],
        *,
        revised_anchor_ids: frozenset[str] = frozenset(),
        allow_cross_span_edge: bool = False,
    ) -> AcousticArtifact:
        """Non-destructive additive recovery for omitted zero-duration model-input word units.

        By default every original effective unit must remain byte-identical. Only when
        ``revised_anchor_ids`` is explicitly supplied may those directly adjacent original
        word anchors shrink to a strict sub-interval of their original effective timing,
        preserving IDs, text, confidence, granularity, and raw evidence links unchanged.
        When ``allow_cross_span_edge`` is enabled, a span-edge recovered run may be bracketed
        on its outer side by an immutable contiguous cross-core anchor while keeping strict
        owning-core timing bounds and permitting revision only of its owning-span anchor.
        """
        metadata = json.loads(self._metadata_json)
        if metadata.get("recovery") is not None:
            raise ValueError("already recovered; replay from an unrecovered acoustic artifact")
        _json_object(recovery)
        if self.raw_spans is None:
            raise ValueError("recovery requires raw timing evidence")
        if not isinstance(units, tuple) or not all(isinstance(u, EffectiveUnit) for u in units):
            raise ValueError("recovered effective units must be a tuple of EffectiveUnit")
        old_by_id = {u.id: u for u in self.effective_units}
        old_ids = set(old_by_id)
        if not set(revised_anchor_ids) <= old_ids:
            raise ValueError("revised anchor IDs must reference existing effective units")
        kept_old = tuple(u for u in units if u.id in old_ids)
        if not revised_anchor_ids:
            if kept_old != self.effective_units:
                raise ValueError("recovery must preserve all existing effective units and their order unchanged")
        else:
            if tuple(u.id for u in kept_old) != tuple(u.id for u in self.effective_units):
                raise ValueError("recovery must preserve all existing effective unit IDs and their order")
            for old_u, new_u in zip(self.effective_units, kept_old, strict=True):
                if old_u.id not in revised_anchor_ids:
                    if new_u != old_u:
                        raise ValueError("recovery must preserve unrelated existing effective units unchanged")
                    continue
                if (
                    new_u.raw_ids != old_u.raw_ids
                    or len(new_u.raw_ids) != 1
                    or new_u.granularity != old_u.granularity
                    or new_u.granularity != "word"
                    or new_u.timing.text != old_u.timing.text
                    or new_u.timing.confidence != old_u.timing.confidence
                ):
                    raise ValueError("revised anchor must preserve text, confidence, granularity, and raw links")
                if (new_u.timing.start_ms, new_u.timing.end_ms) == (old_u.timing.start_ms, old_u.timing.end_ms):
                    raise ValueError("revised anchor must record an actual effective timing change")
                if not (old_u.timing.start_ms <= new_u.timing.start_ms < new_u.timing.end_ms <= old_u.timing.end_ms):
                    raise ValueError("revised anchor timing must stay a positive sub-interval of its original timing")
        raw_lookup = {raw.id: (span, raw) for span in self.raw_spans for raw in span.units}
        raw_positions = {raw.id: (span.id, i) for span in self.raw_spans for i, raw in enumerate(span.units)}
        span_indices = {span.id: idx for idx, span in enumerate(self.raw_spans)}
        old_linked = {raw_id for u in self.effective_units for raw_id in u.raw_ids}
        seen_new_raw: set[str] = set()
        adjacent_to_recovered: set[str] = set()
        cross_span_edge_runs: set[str] = set()
        rate = self.audio.timeline.sample_rate
        duration_ms = round(float(self.audio.timeline.duration_s) * 1000)
        for index, unit in enumerate(units):
            if unit.id in old_ids:
                continue
            if len(unit.raw_ids) != 1:
                raise ValueError("recovered effective unit must link to a single raw timing unit")
            raw_id = unit.raw_ids[0]
            if raw_id not in raw_lookup:
                raise ValueError("recovered effective unit references unknown raw timing")
            if raw_id in old_linked or raw_id in seen_new_raw:
                raise ValueError("recovered effective unit duplicates an existing raw link")
            span, raw_unit = raw_lookup[raw_id]
            if span.coordinates != "model-input" or span.granularity != "word" or span.window is None:
                raise ValueError("recovered effective unit must reference a model-input word span")
            if unit.granularity != "word":
                raise ValueError("recovered effective unit must have word granularity")
            if (
                type(raw_unit.start_s) not in (int, float)
                or type(raw_unit.end_s) not in (int, float)
                or raw_unit.start_s < 0
                or raw_unit.start_s != raw_unit.end_s
            ):
                raise ValueError("recovered effective unit must reference a zero-duration raw timing unit")
            span.window.source_sample(round(raw_unit.start_s * rate))
            if unit.timing.text != raw_unit.text:
                raise ValueError("recovered effective unit text must match its raw timing unit")
            if (
                unit.timing.start_ms < 0
                or unit.timing.end_ms <= unit.timing.start_ms
                or unit.timing.end_ms > duration_ms
            ):
                raise ValueError("recovered effective unit timing must be positive and within audio")
            if index == 0 or index + 1 >= len(units):
                raise ValueError("recovered effective unit must be bracketed by existing units")
            previous, following = units[index - 1], units[index + 1]
            span_id, raw_index = raw_positions[raw_id]
            span_idx = span_indices[span_id]
            prev_ok_same = len(previous.raw_ids) == 1 and raw_positions.get(previous.raw_ids[0]) == (
                span_id,
                raw_index - 1,
            )
            next_ok_same = len(following.raw_ids) == 1 and raw_positions.get(following.raw_ids[0]) == (
                span_id,
                raw_index + 1,
            )
            prev_ok_cross = False
            next_ok_cross = False
            if allow_cross_span_edge:
                if (
                    not prev_ok_same
                    and raw_index == 0
                    and span_idx > 0
                    and previous.id in old_ids
                    and previous.id not in revised_anchor_ids
                    and len(previous.raw_ids) == 1
                ):
                    prev_span = self.raw_spans[span_idx - 1]
                    if (
                        prev_span.coordinates == "model-input"
                        and prev_span.granularity == "word"
                        and prev_span.window is not None
                        and prev_span.window.core.end == span.window.core.start
                        and raw_positions.get(previous.raw_ids[0]) == (prev_span.id, len(prev_span.units) - 1)
                    ):
                        prev_ok_cross = True
                if (
                    not next_ok_same
                    and raw_index == len(span.units) - 1
                    and span_idx + 1 < len(self.raw_spans)
                    and following.id in old_ids
                    and following.id not in revised_anchor_ids
                    and len(following.raw_ids) == 1
                ):
                    next_span = self.raw_spans[span_idx + 1]
                    if (
                        next_span.coordinates == "model-input"
                        and next_span.granularity == "word"
                        and next_span.window is not None
                        and span.window.core.end == next_span.window.core.start
                        and raw_positions.get(following.raw_ids[0]) == (next_span.id, 0)
                    ):
                        next_ok_cross = True
            if (
                not (prev_ok_same or prev_ok_cross)
                or not (next_ok_same or next_ok_cross)
                or (prev_ok_cross and next_ok_cross)
            ):
                raise ValueError("recovered effective units must preserve contiguous same-span raw order")
            if previous.id in old_ids and prev_ok_same:
                adjacent_to_recovered.add(previous.id)
            if following.id in old_ids and next_ok_same:
                adjacent_to_recovered.add(following.id)
            if units[index - 1].timing.end_ms > unit.timing.start_ms:
                raise ValueError("recovered effective unit overlaps or precedes previous unit")
            if unit.timing.end_ms > units[index + 1].timing.start_ms:
                raise ValueError("recovered effective unit overlaps or follows next unit")
            if any(
                other_idx != index
                and other.timing.start_ms < unit.timing.end_ms
                and other.timing.end_ms > unit.timing.start_ms
                for other_idx, other in enumerate(units)
            ):
                raise ValueError("recovered effective unit overlaps an existing unit")
            start_ms = round(span.window.input_range.start * 1000 / rate)
            end_ms = round(span.window.input_range.end * 1000 / rate)
            if not start_ms <= unit.timing.start_ms < unit.timing.end_ms <= end_ms:
                raise ValueError("recovered effective unit lies outside its source span")
            if prev_ok_cross or next_ok_cross:
                cross_span_edge_runs.add(raw_id)
                core_start_ms = round(span.window.core.start * 1000 / rate)
                core_end_ms = round(span.window.core.end * 1000 / rate)
                if not core_start_ms <= unit.timing.start_ms < unit.timing.end_ms <= core_end_ms:
                    raise ValueError("recovered edge effective unit lies outside its owning span core")
            seen_new_raw.add(raw_id)
        if allow_cross_span_edge and cross_span_edge_runs:
            # Enforce strict owning-core bounds on every token belonging to a multi-token cross-span edge run.
            for idx, unit in enumerate(units):
                if unit.id in old_ids:
                    continue
                if unit.raw_ids[0] not in cross_span_edge_runs:
                    left_edge = (
                        idx > 0
                        and units[idx - 1].id not in old_ids
                        and units[idx - 1].raw_ids[0] in cross_span_edge_runs
                    )
                    if not left_edge:
                        continue
                    cross_span_edge_runs.add(unit.raw_ids[0])
                span, _ = raw_lookup[unit.raw_ids[0]]
                assert span.window is not None
                core_start_ms = round(span.window.core.start * 1000 / rate)
                core_end_ms = round(span.window.core.end * 1000 / rate)
                if not core_start_ms <= unit.timing.start_ms < unit.timing.end_ms <= core_end_ms:
                    raise ValueError("recovered edge effective unit lies outside its owning span core")
            for idx in range(len(units) - 1, -1, -1):
                unit = units[idx]
                if unit.id in old_ids or unit.raw_ids[0] in cross_span_edge_runs:
                    continue
                right_edge = (
                    idx + 1 < len(units)
                    and units[idx + 1].id not in old_ids
                    and units[idx + 1].raw_ids[0] in cross_span_edge_runs
                )
                if not right_edge:
                    continue
                cross_span_edge_runs.add(unit.raw_ids[0])
                span, _ = raw_lookup[unit.raw_ids[0]]
                assert span.window is not None
                core_start_ms = round(span.window.core.start * 1000 / rate)
                core_end_ms = round(span.window.core.end * 1000 / rate)
                if not core_start_ms <= unit.timing.start_ms < unit.timing.end_ms <= core_end_ms:
                    raise ValueError("recovered edge effective unit lies outside its owning span core")
        if revised_anchor_ids and not (revised_anchor_ids <= adjacent_to_recovered):
            raise ValueError("revised anchors must be directly adjacent to newly recovered units")
        metadata["recovery"] = recovery
        return replace(self, effective_units=units, _metadata_json=_json_object(metadata))

    @property
    def issues(self) -> tuple[Issue, ...]:
        # Non-destructive QA: report anomalies; do not clip/sort/repair or enforce
        # global non-overlap on acoustic data (simultaneous speech is legal).
        issues = []
        linked_ids = {raw_id for unit in self.effective_units for raw_id in unit.raw_ids}
        duration = float(self.audio.timeline.duration_s)
        rate = self.audio.timeline.sample_rate
        if self.render_error:
            issues.append(Issue("render-blocked", self.audio.audio_id))
        if self.raw_spans is None:
            issues.append(Issue("raw-evidence-unavailable", self.audio.audio_id))
        for span in self.raw_spans or ():
            if span.text.strip() and not span.units:
                issues.append(Issue("missing-timing", span.id))
            for unit in span.units:
                start, end = unit.start_s, unit.end_s
                if not isinstance(start, (float, int)) or not isinstance(end, (float, int)):
                    issues.append(Issue("missing-or-nonfinite-timing", unit.id))
                elif start < 0 or end <= start:
                    issues.append(Issue("invalid-interval", unit.id))
                else:
                    if span.window:
                        window = span.window
                        if end > window.model_sample_count / rate:
                            issues.append(Issue("outside-model-input", unit.id))
                        elif (
                            start < window.padding_before / rate
                            or end > (window.padding_before + window.input_range.count) / rate
                        ):
                            issues.append(Issue("synthetic-padding", unit.id))
                    elif end > duration:
                        issues.append(Issue("outside-audio", unit.id))
                if isinstance(unit.confidence, str):
                    issues.append(Issue("nonfinite-confidence", unit.id))
                if unit.id not in linked_ids:
                    issues.append(Issue("unprojected-timing", unit.id))
        previous_start = -1
        for unit in self.effective_units:
            if unit.timing.start_ms < previous_start:
                issues.append(Issue("effective-out-of-order", unit.id))
            previous_start = unit.timing.start_ms
            if unit.timing.end_ms > round(duration * 1000):
                issues.append(Issue("effective-outside-audio", unit.id))
        return tuple(issues)

    def to_dict(self) -> dict[str, Any]:
        timeline = self.audio.timeline
        origin = timeline.media_origin_s
        return {
            "schema": SCHEMA,
            "audio": {
                "source_id": self.audio.source_id,
                "audio_id": self.audio.audio_id,
                "stream_index": self.audio.stream_index,
                "sample_rate": timeline.sample_rate,
                "sample_count": timeline.sample_count,
                "media_origin_s": None if origin is None else [origin.numerator, origin.denominator],
            },
            "manifest": json.loads(self._manifest_json),
            "raw_spans": None
            if self.raw_spans is None
            else [{**asdict(span), "units": [asdict(u) for u in span.units]} for span in self.raw_spans],
            "effective": {
                "coordinates": "normalized-audio",
                "time_unit": "ms",
                "engine": self.engine,
                "language": self.language,
                "text": self.text,
                "units": [{**asdict(unit), "raw_ids": list(unit.raw_ids)} for unit in self.effective_units],
                "metadata": json.loads(self._metadata_json),
            },
            "issues": [asdict(issue) for issue in self.issues],
            "render_error": self.render_error,
        }


def _record(value: Any, keys: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError("invalid acoustic artifact record fields")
    return value


def _array(value: Any) -> list:
    if not isinstance(value, list):
        raise ValueError("expected acoustic artifact array")
    return value


def _window(value: dict | None) -> AudioWindow | None:
    if value is None:
        return None
    value = _record(value, {"audio_id", "core", "input_range", "padding_before", "padding_after"})
    return AudioWindow(
        value["audio_id"],
        SampleRange(**_record(value["core"], {"start", "end"})),
        SampleRange(**_record(value["input_range"], {"start", "end"})),
        value["padding_before"],
        value["padding_after"],
    )


def artifact_from_dict(document: dict[str, Any]) -> AcousticArtifact:
    """Validate shape and references; recompute rather than trust stored QA issues."""
    data = _record(document, {"schema", "audio", "manifest", "raw_spans", "effective", "issues", "render_error"})
    if data["schema"] != SCHEMA:
        raise ValueError(f"not a {SCHEMA} document")
    source = _record(
        data["audio"], {"source_id", "audio_id", "stream_index", "sample_rate", "sample_count", "media_origin_s"}
    )
    origin = source["media_origin_s"]
    if origin is not None:
        origin = _array(origin)
        if len(origin) != 2 or any(type(value) is not int for value in origin) or origin[1] <= 0:
            raise ValueError("media origin must be an exact rational number")
        origin = Fraction(*origin)
    audio = AudioReference(
        source["source_id"],
        source["audio_id"],
        AudioTimeline(source["sample_rate"], source["sample_count"], origin),
        source["stream_index"],
    )
    spans = None
    if data["raw_spans"] is not None:
        spans = []
        for item in _array(data["raw_spans"]):
            value = _record(
                item,
                {
                    "id",
                    "text",
                    "language",
                    "coordinates",
                    "granularity",
                    "units",
                    "window",
                    "start_s",
                    "end_s",
                    "cut_reason",
                    "speaker_id",
                    "speaker_scope",
                },
            ).copy()
            value["units"] = tuple(
                RawTiming(**_record(unit, {"id", "text", "start_s", "end_s", "confidence"}))
                for unit in _array(value["units"])
            )
            value["window"] = _window(value["window"])
            spans.append(RawSpan(**value))
    effective = _record(
        data["effective"], {"engine", "language", "text", "units", "metadata", "coordinates", "time_unit"}
    )
    if effective["coordinates"] != "normalized-audio" or effective["time_unit"] != "ms":
        raise ValueError("effective timing must use normalized-audio milliseconds")
    units = []
    for item in _array(effective["units"]):
        value = _record(item, {"id", "timing", "raw_ids", "granularity"})
        timing = _record(value["timing"], {"text", "start_ms", "end_ms", "confidence"})
        if (
            not isinstance(timing["text"], str)
            or type(timing["start_ms"]) is not int
            or type(timing["end_ms"]) is not int
        ):
            raise ValueError("invalid effective timing values")
        confidence = timing["confidence"]
        if confidence is not None and (type(confidence) not in (int, float) or not isfinite(confidence)):
            raise ValueError("invalid effective confidence")
        units.append(
            EffectiveUnit(value["id"], TimedUnit(**timing), tuple(_array(value["raw_ids"])), value["granularity"])
        )
    artifact = AcousticArtifact(
        audio,
        effective["engine"],
        effective["language"],
        effective["text"],
        None if spans is None else tuple(spans),
        tuple(units),
        _json_object(effective["metadata"]),
        _json_object(data["manifest"]),
        data["render_error"],
    )
    if _array(data["issues"]) != [asdict(issue) for issue in artifact.issues]:
        raise ValueError("acoustic artifact issues do not match evidence")
    return artifact


def write_artifact(path: Path, artifact: AcousticArtifact) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(artifact.to_dict(), ensure_ascii=False, allow_nan=False, indent=2)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".acoustic-", suffix=".tmp", delete=False
        ) as output:
            temporary = Path(output.name)
            output.write(payload)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_artifact(path: Path) -> AcousticArtifact:
    try:
        return artifact_from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (TypeError, KeyError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid {SCHEMA}: {exc}") from exc
