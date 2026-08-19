from types import SimpleNamespace

import numpy as np
import pytest

from simpleasr.adapters.qwen import Qwen3ASRAdapter, _merge_chunk_results, _validate_window
from simpleasr.config import AppConfig


def _result(text, language, *items):
    return SimpleNamespace(
        text=text,
        language=language,
        time_stamps=SimpleNamespace(items=list(items)),
    )


def _item(text, start, end):
    return SimpleNamespace(text=text, start_time=start, end_time=end)


def test_chunk_timestamps_are_restored_to_absolute_timeline() -> None:
    results = [
        _result("前半。", "Japanese", _item("前半。", 1.0, 2.0)),
        _result("後半。", "Japanese", _item("後半。", 0.25, 1.5)),
    ]
    text, language, units = _merge_chunk_results(results, [0.0, 174.75])
    assert text == "前半。後半。"
    assert language == "Japanese"
    assert [(u.start_ms, u.end_ms) for u in units] == [(1000, 2000), (175000, 176250)]


def test_window_including_search_margin_must_fit_aligner_limit() -> None:
    _validate_window(175.0, 5.0, 180.0)
    with pytest.raises(ValueError, match="must not exceed"):
        _validate_window(176.0, 5.0, 180.0)
    with pytest.raises(ValueError, match="energy_window_ms"):
        _validate_window(175.0, 5.0, 180.0, 0.0)


class _MovableModel:
    def __init__(self) -> None:
        self.moves = []

    def to(self, device):
        self.moves.append(str(device))
        return self


class _FakeAligner:
    def __init__(self) -> None:
        self.model = _MovableModel()
        self.calls = 0

    def align(self, audio, text, language):
        self.calls += 1
        return [SimpleNamespace(items=[_item(text, 0.1, 0.9)])]


class _FakeQwen:
    def __init__(self) -> None:
        self.model = _MovableModel()
        self.forced_aligner = _FakeAligner()
        self.calls = 0

    def transcribe(self, **kwargs):
        assert kwargs["return_time_stamps"] is False
        self.calls += 1
        return [SimpleNamespace(text=f"片{self.calls}。", language="Japanese")]


def test_qwen_runs_chunks_sequentially_with_staged_gpu_and_progress() -> None:
    adapter = Qwen3ASRAdapter.__new__(Qwen3ASRAdapter)
    adapter.device = "cuda:0"
    adapter.config = AppConfig()
    adapter.config.qwen.staged_gpu = True
    adapter.language = "Japanese"
    adapter.sample_rate = 16000
    adapter.model = _FakeQwen()
    adapter.torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None))
    adapter.normalize_audios = lambda _: [np.zeros(32000, dtype=np.float32)]
    adapter.split_audio_into_chunks = lambda **_: [
        (np.zeros(16000, dtype=np.float32), 0.0),
        (np.zeros(16000, dtype=np.float32), 1.0),
    ]
    progress = []

    transcript = adapter.transcribe("audio.wav", lambda *event: progress.append(event))

    assert adapter.model.calls == 2
    assert adapter.model.forced_aligner.calls == 2
    assert adapter.model.model.moves == ["cuda:0", "cpu"]
    assert adapter.model.forced_aligner.model.moves == ["cpu", "cuda:0", "cpu"]
    assert transcript.metadata["staged_gpu"] is True
    assert [(unit.start_ms, unit.end_ms) for unit in transcript.units] == [(100, 900), (1100, 1900)]
    assert ("qwen-transcribe", 1, 2, 1.0, 2.0) in progress
    assert ("qwen-transcribe", 2, 2, 2.0, 2.0) in progress
    assert ("qwen-align", 1, 2, 1.0, 2.0) in progress
    assert ("qwen-align", 2, 2, 2.0, 2.0) in progress
