"""Sample-indexed plans for externally chunked recognition."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING, Sequence

from .timeline import AudioTimeline, AudioWindow, SampleRange, validate_partition

if TYPE_CHECKING:
    from numpy import ndarray


@dataclass(frozen=True, slots=True)
class PlannedChunk:
    window: AudioWindow
    waveform: ndarray = field(repr=False, compare=False)
    cut_reason: str
    # Only the legacy planner needs the upstream float for compatibility rounding.
    legacy_offset_s: float | None = None

    def __post_init__(self) -> None:
        if self.waveform.ndim != 1 or len(self.waveform) != self.window.model_sample_count:
            raise ValueError("chunk waveform does not match its audio window")


@dataclass(frozen=True, slots=True)
class ChunkPlan:
    audio_id: str
    timeline: AudioTimeline
    chunks: tuple[PlannedChunk, ...]
    hard_limit_s: float

    def __post_init__(self) -> None:
        if not isfinite(self.hard_limit_s) or self.hard_limit_s <= 0:
            raise ValueError("chunk hard limit must be finite and positive")
        if not self.audio_id:
            raise ValueError("chunk plan requires an audio asset ID")
        for chunk in self.chunks:
            window = chunk.window
            window.validate_against(self.audio_id, self.timeline)
            if chunk.legacy_offset_s is not None:
                offset_samples = chunk.legacy_offset_s * self.timeline.sample_rate
                if not isfinite(offset_samples) or abs(offset_samples - window.input_range.start) > 1e-4:
                    raise ValueError("legacy chunk offset disagrees with source window")
            if window.model_sample_count > self.hard_limit_s * self.timeline.sample_rate:
                raise ValueError("chunk model input exceeds the hard limit (including padding)")
        validate_partition((chunk.window.core for chunk in self.chunks), self.timeline)

    def processed_seconds(self, completed: int) -> float:
        if not 0 <= completed <= len(self.chunks):
            raise ValueError("completed chunk count is outside the plan")
        return float(self.timeline.normalized_time_s(self.chunks[completed - 1].window.core.end)) if completed else 0.0


def plan_legacy_chunks(
    audio_id: str,
    timeline: AudioTimeline,
    waveform: ndarray,
    chunks: Sequence[tuple[ndarray, float]],
    hard_limit_s: float,
) -> ChunkPlan:
    """Describe the upstream splitter's unchanged inputs, checking source coverage and padding."""
    import numpy as np

    if waveform.ndim != 1 or len(waveform) != timeline.sample_count:
        raise ValueError("normalized waveform does not match its source timeline")
    if not timeline.sample_count:
        raise ValueError("cannot transcribe empty audio")
    if not chunks:
        raise ValueError("splitter returned no chunks")
    offsets: list[int] = []
    for _, offset in chunks:
        samples = float(offset) * timeline.sample_rate
        if not isfinite(samples) or abs(samples - round(samples)) > 1e-4:
            raise ValueError("legacy chunk offset is not a source sample boundary")
        offsets.append(round(samples))
    planned = []
    for i, (wave, offset_s) in enumerate(chunks):
        start = offsets[i]
        end = offsets[i + 1] if i + 1 < len(chunks) else timeline.sample_count
        span = SampleRange(start, end)
        if not timeline.source_range.contains(span) or not span.count:
            raise ValueError("legacy chunk must own a non-empty source range")
        padding = len(wave) - span.count
        if padding < 0 or wave.ndim != 1:
            raise ValueError("legacy chunk is shorter than its source range or not mono")
        if not np.array_equal(wave[: span.count], waveform[start:end]) or np.any(wave[span.count :] != 0):
            raise ValueError("legacy chunk changes source samples or contains non-zero padding")
        window = AudioWindow(audio_id, span, span, padding_after=padding)
        planned.append(
            PlannedChunk(window, wave, "source-end" if end == timeline.sample_count else "low-energy", float(offset_s))
        )
    return ChunkPlan(audio_id, timeline, tuple(planned), hard_limit_s)
