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


def validate_chunk_policy(target_s: float, search_s: float, hard_limit_s: float, *, min_input_s: float = 0.5) -> None:
    for value, label in ((target_s, "target_s"), (search_s, "search_s"), (hard_limit_s, "hard_limit_s")):
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError(f"chunking.{label} must be a finite non-negative number")
    if target_s < min_input_s or search_s >= target_s or target_s + search_s > hard_limit_s:
        raise ValueError(
            "chunking requires target_s >= 0.5, search_s < target_s and target_s + search_s <= the aligner hard limit"
        )


def plan_contiguous_chunks(
    audio_id: str,
    timeline: AudioTimeline,
    waveform: ndarray,
    *,
    target_s: float,
    search_s: float,
    hard_limit_s: float,
    speech_ranges: Sequence[SampleRange] | None = None,
    min_input_s: float = 0.5,
    preferred_pause_ms: int = 0,
) -> ChunkPlan:
    """Fixed or speech-safe contiguous planning; never remove silence or use low-energy fallback.

    None requests the fixed control. Empty speech evidence requests fixed cuts
    with a separate no-speech reason, and still processes every source sample.
    """
    import numpy as np

    validate_chunk_policy(target_s, search_s, hard_limit_s, min_input_s=min_input_s)
    if type(preferred_pause_ms) is not int or preferred_pause_ms < 0:
        raise ValueError("preferred_pause_ms must be a non-negative integer")
    if waveform.ndim != 1 or len(waveform) != timeline.sample_count or not timeline.sample_count:
        raise ValueError("chunking requires non-empty mono audio matching its timeline")
    rate = timeline.sample_rate
    target = max(1, int(target_s * rate))
    search = int(search_s * rate)
    cap = int(hard_limit_s * rate)
    minimum = max(1, round(min_input_s * rate))
    if cap < minimum:
        raise ValueError("model input hard limit is shorter than minimum model input")

    gaps = []
    if speech_ranges:
        cursor = 0
        for span in speech_ranges:
            if not span.count or span.start < cursor or span.end > timeline.sample_count:
                raise ValueError("speech ranges must be ordered, non-overlapping source ranges")
            if span.start > cursor:
                gaps.append(SampleRange(cursor, span.start))
            cursor = span.end
        if cursor < timeline.sample_count:
            gaps.append(SampleRange(cursor, timeline.sample_count))

    planned = []
    cursor = 0
    gap_index = 0
    count = timeline.sample_count
    while cursor < count:
        nominal = min(cursor + target, count)
        end = nominal
        if nominal == count:
            reason = "source-end"
        elif speech_ranges is None:
            reason = "fixed"
        elif not speech_ranges:
            reason = "vad-no-speech"
        else:
            reason = "vad-forced-cut"
            lower = max(cursor + minimum, nominal - search)
            upper = min(cursor + cap, nominal + search, count - 1)
            while gap_index < len(gaps) and gaps[gap_index].end < lower:
                gap_index += 1
            candidates = []
            for index in range(gap_index, len(gaps)):
                gap = gaps[index]
                if gap.start > upper:
                    break
                lo, hi = max(lower, gap.start), min(upper, gap.end)
                if lo <= hi:
                    cut = (lo + hi) // 2
                    # A longer VAD gap is a better pause candidate than a micro-gap
                    # nearest the target. A pause is not evidence of a sentence end.
                    margin = min(cut - gap.start, gap.end - cut)
                    strong = 2 * margin * 1000 >= preferred_pause_ms * rate
                    candidates.append((not strong, abs(cut - nominal), -(hi - lo), cut))
            if candidates:
                end = min(candidates)[3]
                reason = "vad-silence"
        span = SampleRange(cursor, end)
        padding = max(0, minimum - span.count)
        wave = waveform[cursor:end]
        if padding:
            wave = np.pad(wave, (0, padding))
        window = AudioWindow(audio_id, span, span, padding_after=padding)
        planned.append(PlannedChunk(window, wave, reason))
        cursor = end
    return ChunkPlan(audio_id, timeline, tuple(planned), hard_limit_s)
