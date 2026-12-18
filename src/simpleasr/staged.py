"""Orchestration for external chunks with separate recognition and alignment."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Callable

from .chunking import ChunkPlan, PlannedChunk
from .evidence import EvidenceBundle, RawSpan, RawTiming, raw_number
from .types import ProgressCallback, TimedUnit


@dataclass(frozen=True, slots=True)
class RecognizedSpan:
    chunk: PlannedChunk
    text: str
    language: str


@dataclass(frozen=True, slots=True)
class LocalTimedUnit:
    """Unfiltered alignment evidence in model-input seconds."""

    text: str
    start_s: float | None
    end_s: float | None


@dataclass(frozen=True, slots=True)
class AlignedSpan:
    recognized: RecognizedSpan
    units: tuple[LocalTimedUnit, ...]


def report(
    progress: ProgressCallback | None,
    stage: str,
    current: int,
    total: int,
    processed_s: float | None = None,
    total_s: float | None = None,
) -> None:
    if progress:
        progress(stage, current, total, processed_s, total_s)


def run_staged(
    plan: ChunkPlan,
    *,
    activate_recognition: Callable[[], None],
    recognize: Callable[[PlannedChunk], tuple[str, str]],
    activate_alignment: Callable[[], None],
    align: Callable[[RecognizedSpan], tuple[LocalTimedUnit, ...]],
    after_chunk: Callable[[], None],
    progress: ProgressCallback | None = None,
    stage_prefix: str,
) -> tuple[AlignedSpan, ...]:
    """Finish every recognition before alignment; pair audio and text by construction."""
    count = len(plan.chunks)
    total_s = float(plan.timeline.duration_s)
    recognition_stage = f"{stage_prefix}-transcribe"
    alignment_stage = f"{stage_prefix}-align"
    activate_recognition()
    report(progress, recognition_stage, 0, count, 0.0, total_s)
    recognized = []
    for index, chunk in enumerate(plan.chunks, 1):
        text, language = recognize(chunk)
        recognized.append(RecognizedSpan(chunk, text, language))
        after_chunk()
        report(progress, recognition_stage, index, count, plan.processed_seconds(index), total_s)

    activate_alignment()
    report(progress, alignment_stage, 0, count, 0.0, total_s)
    aligned = []
    for index, span in enumerate(recognized, 1):
        units = align(span) if span.text.strip() else ()
        aligned.append(AlignedSpan(span, units))
        after_chunk()
        report(progress, alignment_stage, index, count, plan.processed_seconds(index), total_s)
    return tuple(aligned)


def project_legacy(
    results: tuple[AlignedSpan, ...], sample_rate: int | None = None
) -> tuple[str, str, list[TimedUnit], EvidenceBundle]:
    """Compatibility projection; raw local times are not corrected in this phase."""
    texts: list[str] = []
    languages: list[str] = []
    units: list[TimedUnit] = []
    spans = []
    links = []
    for index, result in enumerate(results):
        span = result.recognized
        if span.text:
            texts.append(span.text)
        if span.language and (not languages or languages[-1] != span.language):
            languages.append(span.language)
        offset_s = span.chunk.legacy_offset_s
        window = span.chunk.window
        if window.padding_before or window.core != window.input_range:
            raise ValueError("assembly requires contiguous input without leading padding")
        if offset_s is None:
            if sample_rate is None or sample_rate <= 0:
                raise ValueError("source sample rate required for chunk assembly")
            offset_s = window.input_range.start / sample_rate
        span_id = f"span-{index}"
        raw_units = []
        for unit_index, item in enumerate(result.units):
            raw_id = f"{span_id}/timing-{unit_index}"
            raw_units.append(RawTiming(raw_id, item.text, raw_number(item.start_s), raw_number(item.end_s)))
            if item.start_s is None or item.end_s is None:
                continue
            start_s = item.start_s + offset_s
            end_s = item.end_s + offset_s
            if item.text and isfinite(start_s * 1000) and isfinite(end_s * 1000) and end_s > start_s:
                start_ms, end_ms = round(start_s * 1000), round(end_s * 1000)
                if start_ms >= 0 and end_ms > start_ms:
                    units.append(TimedUnit(item.text, start_ms, end_ms))
                    links.append((raw_id,))
        spans.append(
            RawSpan(
                span_id,
                span.text,
                span.language,
                "model-input",
                "word",
                tuple(raw_units),
                window,
                cut_reason=span.chunk.cut_reason,
            )
        )
    return "".join(texts), "/".join(languages), units, EvidenceBundle(tuple(spans), tuple(links))


def assemble_legacy(results: tuple[AlignedSpan, ...]) -> tuple[str, str, list[TimedUnit]]:
    text, language, units, _ = project_legacy(results)
    return text, language, units
