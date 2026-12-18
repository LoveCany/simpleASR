from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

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


@pytest.mark.parametrize("version", ["v2", "v3"])
def test_whisper_versions_share_common_options(tmp_path, monkeypatch, version) -> None:
    for name in ("faster-whisper-large-v2", "faster-whisper-large-v3"):
        path = tmp_path / "models" / name
        path.mkdir(parents=True)
        (path / "model.bin").write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeWhisper))
    config = AppConfig()
    config.inference.device = "cpu"
    config.inference.context = "固有名詞"
    adapter = FasterWhisperAdapter(version, config, tmp_path)
    transcript = adapter.transcribe(tmp_path / "audio.wav")
    assert transcript.engine == f"faster-whisper-{version}"
    assert FakeWhisper.init[0] == (str(tmp_path / "models" / f"faster-whisper-large-{version}"),)
    assert FakeWhisper.init[1] == {
        "device": "cpu",
        "device_index": 0,
        "compute_type": "int8",
        "local_files_only": True,
    }
    assert FakeWhisper.call[1]["word_timestamps"] is True
    assert FakeWhisper.call[1]["condition_on_previous_text"] is False
    assert FakeWhisper.call[1]["vad_filter"] is True
    assert FakeWhisper.call[1]["beam_size"] == 5
    assert FakeWhisper.call[1]["language"] == "ja"
    assert FakeWhisper.call[1]["initial_prompt"] == "固有名詞"
    assert FakeWhisper.call[1]["vad_parameters"]["max_speech_duration_s"] == 30.0
