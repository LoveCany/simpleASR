import numpy as np
import pytest

from simpleasr.chunking import ChunkPlan, plan_legacy_chunks
from simpleasr.timeline import AudioTimeline, SampleRange


def test_legacy_plan_retains_waveforms_offsets_and_short_tail_padding() -> None:
    rate = 16000
    waveform = np.arange(16501, dtype=np.float32)
    waves = [waveform[:16001], np.pad(waveform[16001:], (0, 7500))]
    offset = 16001 / rate
    plan = plan_legacy_chunks(
        "source", AudioTimeline(rate, len(waveform)), waveform, [(waves[0], 0), (waves[1], offset)], 180
    )
    first, tail = plan.chunks
    assert first.window.core == SampleRange(0, 16001)
    assert tail.window.core == SampleRange(16001, 16501)
    assert tail.window.input_range == tail.window.core
    assert tail.window.padding_after == 7500
    assert tail.window.model_sample_count == 8000
    assert first.waveform is waves[0]
    assert tail.waveform is waves[1]
    assert tail.legacy_offset_s == offset
    assert [plan.processed_seconds(i) for i in range(3)] == [0.0, offset, len(waveform) / rate]
    with pytest.raises(ValueError, match="padding"):
        tail.window.source_sample(501)
    with pytest.raises(ValueError, match="hard limit"):
        ChunkPlan(plan.audio_id, plan.timeline, plan.chunks, 0.75)


@pytest.mark.parametrize(
    "chunks, match",
    [
        ([], "no chunks"),
        ([(np.ones(3), 0.25)], "partition"),
        ([(np.ones(2), 0), (np.ones(1), 0.75)], "shorter"),
        ([(np.ones(3), 0), (np.ones(2), 0.5)], "padding"),
        ([(np.ones(4), 0.001)], "sample boundary"),
        ([(np.ones(4), float("nan"))], "sample boundary"),
        ([(np.ones(2), 0), (np.ones(3), 0)], "non-empty"),
        ([(np.ones(4), 0), (np.ones(1), 1.0)], "non-empty"),
        ([(np.zeros(4), 0)], "changes source"),
    ],
)
def test_legacy_plan_rejects_broken_partitions(chunks, match) -> None:
    with pytest.raises(ValueError, match=match):
        plan_legacy_chunks("source", AudioTimeline(4, 4), np.ones(4), chunks, 180)


def test_legacy_plan_rejects_empty_audio() -> None:
    with pytest.raises(ValueError, match="empty audio"):
        plan_legacy_chunks("source", AudioTimeline(16000, 0), np.zeros(0), [(np.zeros(0), 0)], 180)
