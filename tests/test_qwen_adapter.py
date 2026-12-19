from types import SimpleNamespace

import numpy as np
import pytest

from simpleasr.adapters.qwen import Qwen3ASRAdapter, _validate_window
from simpleasr.chunking import PlannedChunk
from simpleasr.config import AppConfig
from simpleasr.staged import AlignedSpan, LocalTimedUnit, RecognizedSpan, assemble_legacy
from simpleasr.timeline import AudioWindow, SampleRange


def _item(text, start, end):
    return SimpleNamespace(text=text, start_time=start, end_time=end)


def test_chunk_timestamps_are_restored_to_absolute_timeline() -> None:
    def aligned(text, offset, start, end):
        sample = round(offset * 16000)
        span = SampleRange(sample, sample + 32000)
        window = AudioWindow("audio", span, span)
        chunk = PlannedChunk(window, np.zeros(32000), "test", offset)
        return AlignedSpan(RecognizedSpan(chunk, text, "Japanese"), (LocalTimedUnit(text, start, end),))

    results = (aligned("first", 0.0, 1.0, 2.0), aligned("second", 174.75, 0.25, 1.5))
    text, language, units = assemble_legacy(results)
    assert text == "firstsecond"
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
    adapter.hard_limit_s = 180.0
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


def test_qwen_recognizes_all_unequal_chunks_before_matching_alignment() -> None:
    rate = 16000
    waves = [np.full(12000, 0.1, dtype=np.float32), np.full(20000, 0.2, dtype=np.float32)]
    original = np.concatenate(waves)
    calls = []

    class FakeAligner(_FakeAligner):
        def align(self, audio, text, language):
            index = self.calls
            assert calls[:2] == ["recognize:0", "recognize:1"]
            assert audio[0] is waves[index]
            assert audio[1] == rate
            assert text == f"chunk {index}"
            assert language == "Japanese"
            calls.append(f"align:{index}")
            self.calls += 1
            return [SimpleNamespace(items=[_item(text, 0.1, 0.5)])]

    class FakeQwen(_FakeQwen):
        def transcribe(self, **kwargs):
            index = self.calls
            assert kwargs["audio"][0] is waves[index]
            assert kwargs["audio"][1] == rate
            assert kwargs["context"] == "names"
            assert kwargs["language"] == "Japanese"
            assert kwargs["return_time_stamps"] is False
            calls.append(f"recognize:{index}")
            self.calls += 1
            return [SimpleNamespace(text=f"chunk {index}", language="Japanese")]

    adapter = Qwen3ASRAdapter.__new__(Qwen3ASRAdapter)
    adapter.device = "cpu"
    adapter.config = AppConfig()
    adapter.config.inference.context = "names"
    adapter.language = "Japanese"
    adapter.sample_rate = rate
    adapter.hard_limit_s = 180.0
    adapter.model = FakeQwen()
    adapter.model.forced_aligner = FakeAligner()
    adapter.normalize_audios = lambda _: [original]

    def split(**kwargs):
        assert kwargs["wav"] is original
        assert kwargs["sr"] == rate
        assert kwargs["max_chunk_sec"] == 170.0
        assert kwargs["search_expand_sec"] == 5.0
        assert kwargs["min_window_ms"] == 100.0
        return [(waves[0], 0.0), (waves[1], 0.75)]

    adapter.split_audio_into_chunks = split
    progress = []
    transcript = adapter.transcribe("audio.wav", lambda *event: progress.append(event))
    assert calls == ["recognize:0", "recognize:1", "align:0", "align:1"]
    assert [(u.start_ms, u.end_ms) for u in transcript.units] == [(100, 500), (850, 1250)]
    for stage in ("qwen-transcribe", "qwen-align"):
        assert (stage, 1, 2, 0.75, 2.0) in progress
        assert (stage, 2, 2, 2.0, 2.0) in progress


class _FakeOOM(Exception):
    pass


def _fake_adapter():
    adapter = Qwen3ASRAdapter.__new__(Qwen3ASRAdapter)
    adapter.device = "cuda:0"
    adapter.config = AppConfig()
    adapter.language = "Japanese"
    adapter.sample_rate = 16000
    adapter.hard_limit_s = 180
    adapter.torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None, OutOfMemoryError=_FakeOOM))
    adapter.model = _FakeQwen()
    wave = np.zeros(16000, dtype=np.float32)
    adapter.normalize_audios = lambda _: [wave]
    adapter.split_audio_into_chunks = lambda **_: [(wave, 0.0)]
    return adapter


@pytest.mark.parametrize("strategy", ["fixed", "vad-guided"])
def test_new_chunk_routes_preserve_offsets_and_bypass_legacy_splitter(strategy, monkeypatch) -> None:
    adapter = _fake_adapter()
    adapter.config.chunking.strategy = strategy
    adapter.config.chunking.target_s = 1
    adapter.config.chunking.search_s = 0.25
    adapter.normalize_audios = lambda _: [np.zeros(32000, dtype=np.float32)]

    def unexpected(**kwargs):
        pytest.fail("new route must not invoke the legacy splitter")

    adapter.split_audio_into_chunks = unexpected
    monkeypatch.setattr(
        "simpleasr.adapters.qwen.detect_speech",
        lambda *args: SimpleNamespace(speech_ranges=lambda _: (SampleRange(0, 14000), SampleRange(18000, 32000))),
    )
    progress = []
    transcript = adapter.transcribe("audio.wav", lambda *event: progress.append(event))
    assert [(u.start_ms, u.end_ms) for u in transcript.units] == [(100, 900), (1100, 1900)]
    assert transcript.metadata["chunk_strategy"] == strategy
    assert transcript.metadata["chunk_offsets_s"] == [0.0, 1.0]
    assert ("qwen-align", 1, 2, 1.0, 2.0) in progress


def test_fixed_chunking_ignores_inactive_vad_pause_preference() -> None:
    adapter = _fake_adapter()
    adapter.config.chunking.strategy = "fixed"
    adapter.config.chunking.target_s = 1
    adapter.config.chunking.preferred_pause_ms = -1
    transcript = adapter.transcribe("audio.wav")
    assert transcript.metadata["chunk_strategy"] == "fixed"


@pytest.mark.parametrize("stage", ["planning", "asr", "switch", "align", "progress"])
def test_staged_gpu_offloads_both_models_on_failure(stage) -> None:
    adapter = _fake_adapter()

    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")

    def progress(name, *_args):
        if stage == "progress" and name == "qwen-align":
            fail()

    if stage == "planning":
        adapter.split_audio_into_chunks = fail
    elif stage == "asr":
        adapter.model.transcribe = fail
    elif stage == "switch":
        adapter._activate_aligner = fail
    elif stage == "align":
        adapter.model.forced_aligner.align = fail

    with pytest.raises(RuntimeError, match="injected failure"):
        adapter.transcribe("audio.wav", progress)

    assert adapter.model.model.moves[-1] == "cpu"
    assert adapter.model.forced_aligner.model.moves[-1] == "cpu"
    if stage in {"planning", "asr", "switch"}:
        assert adapter.model.forced_aligner.calls == 0


@pytest.mark.parametrize("stage, label", [("asr", "transcription"), ("switch", "model switch"), ("align", "alignment")])
def test_qwen_oom_keeps_actionable_error_and_releases_models(stage, label) -> None:
    adapter = _fake_adapter()

    def fail(*args, **kwargs):
        raise _FakeOOM("out of memory")

    if stage == "asr":
        adapter.model.transcribe = fail
    elif stage == "switch":
        adapter._activate_aligner = fail
    else:
        adapter.model.forced_aligner.align = fail
    with pytest.raises(RuntimeError, match=f"Qwen {label}") as exc:
        adapter.transcribe("audio.wav")
    assert isinstance(exc.value.__cause__, _FakeOOM)
    assert adapter.model.model.moves[-1] == "cpu"
    assert adapter.model.forced_aligner.model.moves[-1] == "cpu"


def test_qwen_preserves_media_identity_and_rejects_mismatched_samples(tmp_path) -> None:
    from simpleasr.media import AudioSource
    from simpleasr.timeline import AudioTimeline

    adapter = _fake_adapter()
    path = tmp_path / "audio.wav"
    audio = AudioSource("media", "normalized-audio", path, AudioTimeline(16000, 16000))
    plan = adapter._plan(path, audio)
    assert plan.audio_id == audio.audio_id
    assert plan.chunks[0].window.audio_id == audio.audio_id
    assert adapter.transcribe_audio(audio).metadata["chunk_count"] == 1
    wrong = AudioSource("media", "wrong", path, AudioTimeline(16000, 16001))
    calls = adapter.model.calls
    with pytest.raises(ValueError, match="media audio timeline"):
        adapter.transcribe_audio(wrong)
    assert adapter.model.calls == calls


def test_qwen_keeps_empty_recognition_but_skips_its_alignment() -> None:
    adapter = _fake_adapter()
    wave = np.zeros(16000, dtype=np.float32)
    adapter.normalize_audios = lambda _: [np.zeros(32000, dtype=np.float32)]
    adapter.split_audio_into_chunks = lambda **_: [(wave, 0.0), (wave, 1.0)]
    values = iter([SimpleNamespace(text=" ", language="Japanese"), SimpleNamespace(text="word", language="Japanese")])
    adapter.model.transcribe = lambda **_: [next(values)]
    transcript = adapter.transcribe("audio.wav")
    assert transcript.text == " word"
    assert adapter.model.forced_aligner.calls == 1
    assert [(u.start_ms, u.end_ms) for u in transcript.units] == [(1100, 1900)]


def test_qwen_nonstaged_mode_does_not_move_models() -> None:
    adapter = _fake_adapter()
    adapter.config.qwen.staged_gpu = False
    adapter.transcribe("audio.wav")
    assert adapter.model.model.moves == []
    assert adapter.model.forced_aligner.model.moves == []


def test_qwen_cleanup_failure_does_not_hide_primary_exception() -> None:
    adapter = _fake_adapter()

    def fail_recognition(**_kwargs):
        raise ValueError("primary failure")

    def fail_offload(device):
        if device == "cpu":
            raise RuntimeError("failed to offload")

    adapter.model.transcribe = fail_recognition
    adapter.model.model.to = fail_offload
    with pytest.raises(ValueError, match="primary failure"):
        adapter.transcribe("audio.wav")
    assert adapter.model.forced_aligner.model.moves[-1] == "cpu"


def test_qwen_legacy_padding_is_excluded_from_progress_but_preserved_in_model_input() -> None:
    adapter = _fake_adapter()
    waveform = np.ones(16100, dtype=np.float32)
    waves = [waveform[:16000], np.pad(waveform[16000:], (0, 7900))]
    adapter.normalize_audios = lambda _: [waveform]
    adapter.split_audio_into_chunks = lambda **_: [(waves[0], 0.0), (waves[1], 1.0)]
    model_inputs = []

    def recognize(**kwargs):
        model_inputs.append(kwargs["audio"][0])
        return [SimpleNamespace(text=f"word{len(model_inputs)}", language="Japanese")]

    def align(audio, text, language):
        model_inputs.append(audio[0])
        return [SimpleNamespace(items=[_item(text, 0.0, 0.1)])]

    adapter.model.transcribe = recognize
    adapter.model.forced_aligner.align = align
    progress = []
    transcript = adapter.transcribe("audio.wav", lambda *event: progress.append(event))
    assert all(actual is expected for actual, expected in zip(model_inputs, waves * 2, strict=True))
    assert [(u.start_ms, u.end_ms) for u in transcript.units] == [(0, 100), (1000, 1100)]
    assert transcript.metadata["chunk_offsets_s"] == [0.0, 1.0]
    for stage in ("qwen-transcribe", "qwen-align"):
        assert (stage, 2, 2, 16100 / 16000, 16100 / 16000) in progress
