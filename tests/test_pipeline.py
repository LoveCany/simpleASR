from pathlib import Path
from types import SimpleNamespace
from wave import open as open_wave

from simpleasr import cli, media, pipeline
from simpleasr.adapters.base import ASRAdapter
from simpleasr.config import AppConfig
from simpleasr.execution import resolve_execution_plan
from simpleasr.review import load_review
from simpleasr.types import Cue, TimedUnit, Transcript


def test_transcribe_pipeline_preserves_legacy_ass_and_review(tmp_path, monkeypatch) -> None:
    source = tmp_path / "episode.mkv"
    source.write_bytes(b"fake media")
    output = tmp_path / "out" / "episode.ass"
    review = tmp_path / "out" / "episode.review.json"
    decoded_paths = []

    def fake_decode(command, **kwargs):
        assert command[command.index("-i") + 1] == str(source.resolve())
        assert command[command.index("-af") + 1] == "aresample=16000:async=1:first_pts=0"
        assert command[command.index("-ac") + 1] == "1"
        assert command[command.index("-ar") + 1] == "16000"
        target = Path(command[-1])
        with open_wave(str(target), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\0\0" * 32000)
        decoded_paths.append(target)
        return SimpleNamespace(returncode=0, stderr="")

    class FakeAdapter(ASRAdapter):
        device = "cpu"

        def transcribe(self, audio, progress):
            assert audio == decoded_paths[0]
            assert audio.is_file()
            assert progress is callback
            return Transcript("fake", "ja", "hello!", [TimedUnit("hello!", 123, 800, 0.9)])

    def callback(*_event):
        pass

    monkeypatch.setattr(media, "require_ffmpeg", lambda: "fake-ffmpeg")
    monkeypatch.setattr(media.subprocess, "run", fake_decode)
    monkeypatch.setattr(pipeline, "create_adapter_for_plan", lambda *_args: FakeAdapter())
    config = AppConfig()

    assert pipeline.transcribe_to_ass(source, output, config, tmp_path, review, callback) == (1, "cpu")
    assert not decoded_paths[0].exists()
    assert output.read_bytes().startswith(b"\xef\xbb\xbf")
    ass = output.read_text(encoding="utf-8-sig")
    assert "Title: episode\n" in ass
    assert ass.splitlines()[-1] == "Dialogue: 0,0:00:00.12,0:00:00.82,Default,,0,0,0,,hello!"
    assert load_review(review) == ([Cue(123, 823, "hello!", (0,))], "episode")


def test_cli_preserves_config_overrides_and_default_output(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        '{"engine":"qwen3-asr","inference":{"language":"ja","context":"old","device":"cuda:0"}}',
        encoding="utf-8",
    )
    source = tmp_path / "audio.wav"

    def fake_transcribe(input_path, output_path, config, base, review, progress):
        assert input_path == source
        assert output_path == source.with_suffix(".ass")
        assert config.engine == "faster-whisper-v3"
        assert config.inference.device == "cpu"
        assert config.inference.language == "en"
        assert config.inference.context == ""
        plan = resolve_execution_plan(config, base)
        assert plan.capability.name == "faster-whisper-v3"
        assert plan.requested_device == "cpu"
        assert plan.language == "en"
        assert base == tmp_path
        assert review is None
        assert progress is cli.print_progress
        return 2, "cpu"

    monkeypatch.setattr(cli, "transcribe_to_ass", fake_transcribe)
    args = cli.build_parser().parse_args(
        [
            "transcribe",
            str(source),
            "-c",
            str(config_path),
            "--engine",
            "faster-whisper-v3",
            "--device",
            "cpu",
            "--language",
            "en",
            "--context",
            "",
        ]
    )
    assert cli.run(args) == 0


def test_cli_passes_acoustic_export_option_without_changing_review(tmp_path, monkeypatch) -> None:
    source = tmp_path / "audio.wav"
    config_path = tmp_path / "config.json"
    config_path.write_text("{}", encoding="utf-8")
    acoustic = tmp_path / "out.acoustic.json"
    review = tmp_path / "out.review.json"
    calls = []

    def fake_transcribe(*args, **kwargs):
        calls.append((args, kwargs))
        return 1, "cpu"

    monkeypatch.setattr(cli, "transcribe_to_ass", fake_transcribe)
    args = cli.build_parser().parse_args(
        [
            "transcribe",
            str(source),
            "-c",
            str(config_path),
            "--acoustic-json",
            str(acoustic),
            "--review-json",
            str(review),
        ]
    )
    assert cli.run(args) == 0
    assert calls[0][0][4] == review
    assert calls[0][1] == {"acoustic_json": acoustic}
    args.acoustic_json = config_path
    import pytest

    with pytest.raises(ValueError, match="configuration file"):
        cli.run(args)
    assert len(calls) == 1
