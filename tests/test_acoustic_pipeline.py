import json
import sys
from pathlib import Path
from types import SimpleNamespace
from wave import open as open_wave

import numpy as np
import pytest

from simpleasr import media, pipeline
from simpleasr.artifacts import load_artifact
from simpleasr.config import AppConfig
from simpleasr.review import load_review


def _decode_fixture(monkeypatch):
    paths = []

    def decode(command, **kwargs):
        path = command[-1]
        with open_wave(path, "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(b"\0\0" * 32000)
        paths.append(path)
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(media, "require_ffmpeg", lambda: "fake-ffmpeg")
    monkeypatch.setattr(media.subprocess, "run", decode)
    return paths


def _prepare_models(tmp_path, config):
    for name in (config.models.faster_whisper_v3, config.models.qwen3_asr, config.models.qwen3_aligner):
        path = tmp_path / name
        path.mkdir(parents=True)
        (path / "fake").write_bytes(b"x")


@pytest.mark.parametrize("engine", ["faster-whisper-v3", "qwen3-asr"])
def test_registered_engines_export_deterministic_acoustic_artifact_and_legacy_review(engine, tmp_path, monkeypatch):
    paths = _decode_fixture(monkeypatch)
    config = AppConfig(engine=engine)
    config.inference.device = "cpu"
    _prepare_models(tmp_path, config)
    calls = []

    class Whisper:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, *_args, **_kwargs):
            calls.append("native")
            words = [
                SimpleNamespace(word="hello", start=0.123, end=0.8, probability=0.9),
                SimpleNamespace(word="lost", start=None, end=None, probability=None),
                SimpleNamespace(word="!", start=0.8, end=0.8, probability=0.1),
            ]
            return iter([SimpleNamespace(text=" hello! ", start=0.1, end=0.9, words=words)]), SimpleNamespace(
                language="ja", duration=2.0, duration_after_vad=1.0
            )

    class Aligner:
        def align(self, audio, text, language):
            calls.append("align")
            assert audio[0] is waves[0]
            assert text == "hello!"
            return [
                SimpleNamespace(
                    items=[
                        SimpleNamespace(text="hello", start_time=0.123, end_time=0.8),
                        SimpleNamespace(text="lost", start_time=None, end_time=None),
                        SimpleNamespace(text="!", start_time=0.8, end_time=0.8),
                    ]
                )
            ]

    class Qwen:
        forced_aligner = Aligner()

        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return cls()

        def transcribe(self, audio, **_kwargs):
            calls.append("recognize")
            assert audio[0] is waves[0]
            return [SimpleNamespace(text="hello!", language="Japanese")]

    wave = np.zeros(32000, dtype=np.float32)
    waves = [wave]
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=Whisper))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float32="float32"))
    monkeypatch.setitem(sys.modules, "qwen_asr", SimpleNamespace(Qwen3ASRModel=Qwen))
    monkeypatch.setitem(
        sys.modules,
        "qwen_asr.inference.utils",
        SimpleNamespace(
            MAX_FORCE_ALIGN_INPUT_SECONDS=180,
            SAMPLE_RATE=16000,
            normalize_audios=lambda _: [wave],
            split_audio_into_chunks=lambda **_: [(wave, 0.0)],
        ),
    )
    source = tmp_path / "episode.mkv"
    source.write_bytes(b"fake source")
    ass, review, acoustic = (tmp_path / p for p in ("episode.ass", "episode.review.json", "episode.acoustic.json"))

    for _ in range(2):
        assert pipeline.transcribe_to_ass(source, ass, config, tmp_path, review, acoustic_json=acoustic) == (1, "cpu")
        artifact = load_artifact(acoustic)
        assert artifact.raw_spans[0].text == (" hello! " if engine.startswith("faster") else "hello!")
        assert artifact.raw_spans[0].units[1].start_s is None
        assert artifact.raw_spans[0].units[2].start_s == artifact.raw_spans[0].units[2].end_s
        assert artifact.effective_units[0].timing.start_ms == 123
        assert artifact.effective_units[0].raw_ids == ("span-0/timing-0",)
        assert artifact.effective_units[0].granularity == "word"
        assert artifact.raw_spans[0].coordinates == (
            "normalized-audio" if engine.startswith("faster") else "model-input"
        )
        assert json.loads(review.read_text(encoding="utf-8"))["transcript"] == artifact.to_transcript().to_dict()
        cues, title = load_review(review)
        assert title == "episode"
        assert cues[0].unit_ids == (0,)
        assert ass.read_bytes().startswith(b"\xef\xbb\xbf")
        if _ == 0:
            previous = (ass.read_bytes(), review.read_bytes(), acoustic.read_bytes())
        else:
            assert previous == (ass.read_bytes(), review.read_bytes(), acoustic.read_bytes())

    assert all(not Path(path).exists() for path in paths)
    assert calls == (["native"] * 2 if engine.startswith("faster") else ["recognize", "align"] * 2)


def test_acoustic_export_path_collision_rejected_before_loading(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("collision must fail before model loading")

    monkeypatch.setattr(pipeline, "create_adapter_for_plan", unexpected)
    source = tmp_path / "source.wav"
    source.write_bytes(b"original")
    with pytest.raises(ValueError, match="separate path"):
        pipeline.transcribe_to_ass(source, tmp_path / "out.ass", AppConfig(), tmp_path, acoustic_json=source)
    assert source.read_bytes() == b"original"


def test_unresolved_qwen_artifact_is_exported_before_render_failure(tmp_path, monkeypatch):
    from simpleasr.adapters.qwen import Qwen3ASRAdapter

    _decode_fixture(monkeypatch)
    config = AppConfig(engine="qwen3-asr")
    config.inference.device = "cpu"
    adapter = Qwen3ASRAdapter.__new__(Qwen3ASRAdapter)
    adapter.device = "cpu"
    adapter.config = config
    adapter.sample_rate = 16000
    adapter.hard_limit_s = 180
    adapter.language = "Japanese"
    adapter.torch = SimpleNamespace(cuda=SimpleNamespace())
    wave = np.zeros(32000, dtype=np.float32)
    adapter.normalize_audios = lambda _: [wave]
    adapter.split_audio_into_chunks = lambda **_: [(wave, 0.0)]
    adapter.model = SimpleNamespace(
        transcribe=lambda **_: [SimpleNamespace(text="unresolved", language="Japanese")],
        forced_aligner=SimpleNamespace(align=lambda **_: [SimpleNamespace(items=[])]),
    )
    monkeypatch.setattr(pipeline, "create_adapter_for_plan", lambda *_: adapter)
    source = tmp_path / "source.wav"
    source.write_bytes(b"fake audio")
    acoustic = tmp_path / "out.acoustic.json"
    output = tmp_path / "out.ass"
    review = tmp_path / "out.review.json"

    with pytest.raises(RuntimeError, match="no timestamps"):
        pipeline.transcribe_to_ass(source, output, config, tmp_path, review, acoustic_json=acoustic)
    artifact = load_artifact(acoustic)
    assert artifact.render_error == "Qwen3 ForcedAligner returned no timestamps"
    assert artifact.raw_spans[0].text == "unresolved"
    assert not artifact.effective_units
    assert not output.exists() and not review.exists()
    assert {issue.code for issue in artifact.issues} == {"missing-timing", "render-blocked"}
    with pytest.raises(RuntimeError, match="no timestamps"):
        adapter.transcribe(source)


def test_pipeline_rejects_cross_asset_artifact_before_export(tmp_path, monkeypatch):
    from dataclasses import replace

    from simpleasr.adapters.base import ASRAdapter
    from simpleasr.artifacts import AcousticArtifact
    from simpleasr.types import Transcript

    _decode_fixture(monkeypatch)

    class Fake(ASRAdapter):
        device = "cpu"

        def transcribe(self, audio, progress=None):
            return Transcript("fake", "ja", "", [])

        def transcribe_artifact(self, audio, progress=None):
            wrong = replace(audio, audio_id="other")
            return AcousticArtifact.from_result(wrong, self.transcribe(audio.path))

    monkeypatch.setattr(pipeline, "create_adapter_for_plan", lambda *_: Fake())
    source = tmp_path / "source.wav"
    source.write_bytes(b"fake audio")
    output = tmp_path / "out.ass"
    acoustic = tmp_path / "out.acoustic.json"
    with pytest.raises(ValueError, match="current audio asset"):
        pipeline.transcribe_to_ass(source, output, AppConfig(), tmp_path, acoustic_json=acoustic)
    assert not acoustic.exists() and not output.exists()
