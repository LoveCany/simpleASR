from __future__ import annotations

import sys
from types import SimpleNamespace

from simpleasr.adapters.whisper import FasterWhisperAdapter
from simpleasr.config import AppConfig


class FakeWhisper:
    init = None
    call = None

    def __init__(self, *args, **kwargs):
        type(self).init = (args, kwargs)

    def transcribe(self, *args, **kwargs):
        type(self).call = (args, kwargs)
        word = SimpleNamespace(word=" 日本語。", start=0.2, end=1.0, probability=0.9)
        segment = SimpleNamespace(text="日本語。", words=[word])
        return iter([segment]), SimpleNamespace(language="ja", duration=1.2, duration_after_vad=1.0)


def test_whisper_versions_share_common_options(tmp_path, monkeypatch) -> None:
    for name in ("faster-whisper-large-v2", "faster-whisper-large-v3"):
        path = tmp_path / "models" / name
        path.mkdir(parents=True)
        (path / "model.bin").write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeWhisper))
    config = AppConfig()
    config.inference.device = "cpu"
    config.inference.context = "固有名詞"
    adapter = FasterWhisperAdapter("v2", config, tmp_path)
    transcript = adapter.transcribe(tmp_path / "audio.wav")
    assert transcript.engine == "faster-whisper-v2"
    assert FakeWhisper.call[1]["language"] == "ja"
    assert FakeWhisper.call[1]["initial_prompt"] == "固有名詞"
    assert FakeWhisper.call[1]["vad_parameters"]["max_speech_duration_s"] == 30.0
