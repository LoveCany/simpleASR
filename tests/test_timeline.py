from fractions import Fraction

import pytest

from simpleasr.timeline import AudioTimeline, AudioWindow, SampleRange, validate_partition


@pytest.mark.parametrize("start,end", [(-1, 0), (2, 1), (0.1, 2), (False, 2)])
def test_invalid_sample_ranges_are_rejected(start, end) -> None:
    with pytest.raises(ValueError):
        SampleRange(start, end)


def test_audio_clock_is_exact_and_does_not_assume_media_origin() -> None:
    timeline = AudioTimeline(16000, 16001)
    assert timeline.duration_s == Fraction(16001, 16000)
    assert timeline.normalized_time_s(1) == Fraction(1, 16000)
    assert timeline.source_range == SampleRange(0, 16001)
    with pytest.raises(ValueError, match="origin"):
        timeline.media_time_s(1)
    with pytest.raises(ValueError, match="outside"):
        timeline.normalized_time_s(16002)
    mapped = AudioTimeline(16000, 16001, Fraction(-1, 4))
    assert mapped.media_time_s(8000) == Fraction(1, 4)


@pytest.mark.parametrize("rate,count", [(0, 1), (-1, 1), (16000, -1), (16000, 1.5)])
def test_invalid_audio_clock_is_rejected(rate, count) -> None:
    with pytest.raises(ValueError):
        AudioTimeline(rate, count)


def test_source_partition_and_padding_are_independent() -> None:
    timeline = AudioTimeline(16000, 100)
    first = AudioWindow("source", SampleRange(0, 40), SampleRange(0, 45), padding_before=5)
    second = AudioWindow("source", SampleRange(40, 100), SampleRange(35, 100), padding_after=20)
    for window in (first, second):
        window.validate_against("source", timeline)
    validate_partition([first.core, second.core], timeline)
    assert first.model_sample_count == 50
    assert second.model_sample_count == 85
    assert first.source_sample(5) == 0
    assert first.source_sample(50) == 45
    assert second.source_sample(65) == 100
    for window, position in ((first, 4), (second, 66)):
        with pytest.raises(ValueError, match="padding"):
            window.source_sample(position)
    with pytest.raises(ValueError, match="different"):
        first.validate_against("wrong", timeline)
    with pytest.raises(ValueError, match="exceeds"):
        second.validate_against("source", AudioTimeline(16000, 99))


@pytest.mark.parametrize(
    "ranges",
    [
        [SampleRange(0, 4), SampleRange(5, 10)],
        [SampleRange(0, 6), SampleRange(5, 10)],
        [SampleRange(0, 9)],
        [SampleRange(0, 11)],
        [SampleRange(0, 0), SampleRange(0, 10)],
        [SampleRange(5, 10), SampleRange(0, 5)],
    ],
)
def test_partition_rejects_gaps_overlaps_and_out_of_order(ranges) -> None:
    with pytest.raises(ValueError):
        validate_partition(ranges, AudioTimeline(16000, 10))


def test_empty_source_can_have_empty_partition_but_not_empty_window() -> None:
    validate_partition([], AudioTimeline(16000, 0))
    with pytest.raises(ValueError, match="non-empty"):
        AudioWindow("source", SampleRange(0, 0), SampleRange(0, 0))
    with pytest.raises(ValueError, match="contained"):
        AudioWindow("source", SampleRange(0, 10), SampleRange(1, 10))
    with pytest.raises(ValueError, match="padding"):
        AudioWindow("source", SampleRange(0, 10), SampleRange(0, 10), padding_after=-1)
