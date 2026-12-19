import sys
from types import SimpleNamespace

import numpy as np
import pytest

from simpleasr.chunking import plan_contiguous_chunks
from simpleasr.config import AppConfig
from simpleasr.execution import resolve_execution_plan
from simpleasr.speech import SpeechEvidence, VadPolicy, detect_speech
from simpleasr.timeline import AudioTimeline, SampleRange


def test_speech_hysteresis_padding_and_reuse() -> None:
    evidence = SpeechEvidence("audio", AudioTimeline(1000, 100), 10, (0, 0.8, 0.3, 0.1, 0.1, 0.8, 0.1, 0.1, 0.1, 0))
    assert evidence.speech_ranges(VadPolicy(0.35, 0, 20, 5)) == (SampleRange(5, 35), SampleRange(45, 65))
    assert evidence.speech_ranges(VadPolicy(0.35, 20, 20, 0)) == (SampleRange(10, 30),)
    assert evidence.speech_ranges(VadPolicy(0.9, 0, 20, 0)) == ()
    tail = SpeechEvidence("audio", AudioTimeline(1000, 13), 10, (0, 0.8))
    assert tail.speech_ranges(VadPolicy(0.35, 0, 20, 5)) == (SampleRange(5, 13),)
    with pytest.raises(ValueError, match="cover"):
        SpeechEvidence("audio", AudioTimeline(1000, 13), 10, (0.8,))


def test_silero_backend_pads_only_inference_tail(monkeypatch) -> None:
    wave = np.ones(513, dtype=np.float32)

    def model(data):
        assert len(data) == 1024
        np.testing.assert_array_equal(data[:513], wave)
        assert not data[513:].any()
        return np.array([[0.8], [0.9]])

    monkeypatch.setitem(sys.modules, "faster_whisper.vad", SimpleNamespace(get_vad_model=lambda: model))
    evidence = detect_speech("audio", AudioTimeline(16000, 513), wave)
    assert evidence.speech_ranges(VadPolicy()) == (SampleRange(0, 513),)
    assert len(wave) == 513
    assert detect_speech("audio", AudioTimeline(16000, 0), wave[:0]).probabilities == ()


@pytest.mark.parametrize(
    "speech,ends,reasons",
    [
        (None, [30, 60, 61], ["fixed", "fixed", "source-end"]),
        ((), [30, 60, 61], ["vad-no-speech", "vad-no-speech", "source-end"]),
        ((SampleRange(0, 61),), [30, 60, 61], ["vad-forced-cut", "vad-forced-cut", "source-end"]),
        ((SampleRange(0, 25), SampleRange(27, 55)), [26, 57, 61], ["vad-silence", "vad-silence", "source-end"]),
    ],
)
def test_contiguous_chunk_ownership(speech, ends, reasons) -> None:
    wave = np.arange(61, dtype=np.float32)
    plan = plan_contiguous_chunks(
        "audio", AudioTimeline(10, 61), wave, target_s=3, search_s=1, hard_limit_s=4, speech_ranges=speech
    )
    assert [c.window.core.end for c in plan.chunks] == ends
    assert [c.cut_reason for c in plan.chunks] == reasons
    assert [plan.processed_seconds(i) for i in range(1, len(ends) + 1)] == [e / 10 for e in ends]
    joined = np.concatenate([c.waveform[: c.window.core.count] for c in plan.chunks])
    np.testing.assert_array_equal(joined, wave)
    assert all(c.legacy_offset_s is None and 5 <= len(c.waveform) <= 40 for c in plan.chunks)
    assert plan.chunks[-1].window.padding_after == 5 - (61 - ends[-2])


def test_reject_overlapping_speech_and_invalid_window() -> None:
    args = ("audio", AudioTimeline(10, 61), np.zeros(61))
    with pytest.raises(ValueError, match="ordered"):
        plan_contiguous_chunks(
            *args, target_s=3, search_s=1, hard_limit_s=4, speech_ranges=(SampleRange(0, 30), SampleRange(29, 45))
        )
    with pytest.raises(ValueError, match="hard limit"):
        plan_contiguous_chunks(*args, target_s=3, search_s=2, hard_limit_s=4)


def test_vad_prefers_longer_pause_over_nearby_microgap() -> None:
    wave = np.arange(80, dtype=np.float32)
    speech = (SampleRange(0, 21), SampleRange(27, 29), SampleRange(31, 80))
    plan = plan_contiguous_chunks(
        "audio",
        AudioTimeline(10, 80),
        wave,
        target_s=3,
        search_s=1,
        hard_limit_s=4,
        speech_ranges=speech,
        preferred_pause_ms=350,
    )
    assert plan.chunks[0].window.core.end == 24
    baseline = plan_contiguous_chunks(
        "audio",
        AudioTimeline(10, 80),
        wave,
        target_s=3,
        search_s=1,
        hard_limit_s=4,
        speech_ranges=speech,
        preferred_pause_ms=0,
    )
    assert baseline.chunks[0].window.core.end == 30


@pytest.mark.parametrize("strategy", ["fixed", "vad-guided"])
def test_plan_strategy_selection(strategy, tmp_path) -> None:
    config = AppConfig(engine="qwen3-asr")
    config.chunking.strategy = strategy
    config.chunking.target_s = 30
    assert resolve_execution_plan(config, tmp_path).chunking == strategy
    config.chunking.target_s = 181
    with pytest.raises(ValueError, match="hard limit"):
        resolve_execution_plan(config, tmp_path)
