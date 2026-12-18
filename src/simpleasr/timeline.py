"""Coordinate contracts independent of media codecs, models and subtitle formats."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable


def _nonnegative_integer(value: int, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class SampleRange:
    """Half-open range [start, end) in samples of a single audio asset."""

    start: int
    end: int

    def __post_init__(self) -> None:
        _nonnegative_integer(self.start, "sample start")
        _nonnegative_integer(self.end, "sample end")
        if self.end < self.start:
            raise ValueError("sample range end must not precede start")

    @property
    def count(self) -> int:
        return self.end - self.start

    def contains(self, other: SampleRange) -> bool:
        return self.start <= other.start and other.end <= self.end


@dataclass(frozen=True, slots=True)
class AudioTimeline:
    """Exact normalized audio clock; media presentation mapping is optional."""

    sample_rate: int
    sample_count: int
    media_origin_s: Fraction | None = None

    def __post_init__(self) -> None:
        if type(self.sample_rate) is not int or self.sample_rate <= 0:
            raise ValueError("sample rate must be a positive integer")
        _nonnegative_integer(self.sample_count, "sample count")
        if self.media_origin_s is not None and not isinstance(self.media_origin_s, Fraction):
            raise ValueError("media origin must be an exact rational time or None")

    @property
    def source_range(self) -> SampleRange:
        return SampleRange(0, self.sample_count)

    @property
    def duration_s(self) -> Fraction:
        return self.normalized_time_s(self.sample_count)

    def normalized_time_s(self, sample: int) -> Fraction:
        """Time relative to the normalized audio, including the final endpoint."""
        _nonnegative_integer(sample, "sample index")
        if sample > self.sample_count:
            raise ValueError("sample index lies outside the audio timeline")
        return Fraction(sample, self.sample_rate)

    def media_time_s(self, sample: int) -> Fraction:
        """Map to the media clock only when an affine mapping is established."""
        relative = self.normalized_time_s(sample)
        if self.media_origin_s is None:
            raise ValueError("media presentation origin is not established")
        return self.media_origin_s + relative


@dataclass(frozen=True, slots=True)
class AudioWindow:
    """Source ownership, actual model input, and synthetic padding are distinct."""

    audio_id: str
    core: SampleRange
    input_range: SampleRange
    padding_before: int = 0
    padding_after: int = 0

    def __post_init__(self) -> None:
        if not self.audio_id:
            raise ValueError("audio window requires an audio asset ID")
        if not self.core.count or not self.input_range.contains(self.core):
            raise ValueError("non-empty core must be contained in the model input range")
        _nonnegative_integer(self.padding_before, "leading padding")
        _nonnegative_integer(self.padding_after, "trailing padding")

    @property
    def model_sample_count(self) -> int:
        return self.input_range.count + self.padding_before + self.padding_after

    def validate_against(self, audio_id: str, timeline: AudioTimeline) -> None:
        if self.audio_id != audio_id:
            raise ValueError("audio window references a different audio asset")
        if not timeline.source_range.contains(self.input_range):
            raise ValueError("audio window input exceeds the source sample range")

    def source_sample(self, model_sample: int) -> int:
        """Map a model-relative endpoint, rejecting synthetic padding."""
        _nonnegative_integer(model_sample, "model sample index")
        relative = model_sample - self.padding_before
        if not 0 <= relative <= self.input_range.count:
            raise ValueError("model sample lies in padding or outside the model input")
        return self.input_range.start + relative


def validate_partition(ranges: Iterable[SampleRange], timeline: AudioTimeline) -> None:
    """Require an ordered, gap-free and overlap-free partition of source samples."""
    cursor = 0
    for span in ranges:
        if not span.count or span.start != cursor or span.end > timeline.sample_count:
            raise ValueError("sample ranges must partition the source without gaps or overlaps")
        cursor = span.end
    if cursor != timeline.sample_count:
        raise ValueError("sample ranges do not cover the entire source")
