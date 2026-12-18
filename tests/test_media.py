import shutil
import subprocess
import wave
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from simpleasr import media


def _write_wav(path: Path, samples: int = 16001, rate: int = 16000, channels: int = 1) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * samples * channels)


def test_media_context_is_lazy_reuses_decode_and_tracks_true_samples(tmp_path, monkeypatch) -> None:
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"fake media")
    calls = []

    def decode(command, **_kwargs):
        calls.append(command)
        _write_wav(Path(command[-1]))
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(media.subprocess, "run", decode)
    monkeypatch.setattr(media, "require_ffmpeg", lambda: "ffmpeg")
    with media.open_media(source) as asset:
        assert asset.source.path == source.resolve()
        assert asset.source.size_bytes == len(b"fake media")
        assert not calls
        audio = asset.decode_audio()
        assert asset.decode_audio() is audio
        assert audio.source_id == asset.source.source_id
        assert audio.stream_index is None
        assert audio.timeline.sample_count == 16001
        assert audio.timeline.duration_s == Fraction(16001, 16000)
        assert audio.timeline.media_origin_s is None
        assert audio.path.is_file()
    assert len(calls) == 1
    assert not audio.path.exists()
    with pytest.raises(RuntimeError, match="closed"):
        asset.decode_audio()
    with media.open_media(source) as again:
        assert again.source.source_id == audio.source_id
        assert again.decode_audio().audio_id == audio.audio_id
    source.write_bytes(b"changed media content")
    assert media.MediaSource.from_path(source).source_id != audio.source_id


def test_decode_failure_cleans_workspace_and_reports_ffmpeg_error(tmp_path, monkeypatch) -> None:
    source = tmp_path / "clip.wav"
    source.write_bytes(b"x")
    targets = []

    def fail(command, **_kwargs):
        target = Path(command[-1])
        targets.append(target)
        target.write_bytes(b"partial")
        return SimpleNamespace(returncode=1, stderr="invalid audio")

    monkeypatch.setattr(media.subprocess, "run", fail)
    monkeypatch.setattr(media, "require_ffmpeg", lambda: "ffmpeg")
    with pytest.raises(RuntimeError, match="invalid audio"), media.open_media(source) as asset:
        asset.decode_audio()
    assert not targets[0].parent.exists()


def test_normalized_audio_wrapper_cleans_up_on_consumer_failure(tmp_path, monkeypatch) -> None:
    source = tmp_path / "clip.wav"
    source.write_bytes(b"x")

    def decode(command, **_kwargs):
        _write_wav(Path(command[-1]))
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(media.subprocess, "run", decode)
    monkeypatch.setattr(media, "require_ffmpeg", lambda: "ffmpeg")
    with pytest.raises(RuntimeError, match="consumer"), media.normalized_audio(source) as path:
        assert path.exists()
        raise RuntimeError("consumer")
    assert not path.parent.exists()


def test_missing_source_does_not_decode(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="input audio not found"), media.open_media(tmp_path / "missing"):
        pytest.fail("must not open missing source")


def test_source_change_between_open_and_decode_is_rejected(tmp_path, monkeypatch) -> None:
    source = tmp_path / "input.wav"
    source.write_bytes(b"x")
    monkeypatch.setattr(media, "_decode_normalized_audio", lambda *_: pytest.fail("must not decode changed input"))
    with media.open_media(source) as asset:
        source.write_bytes(b"changed")
        with pytest.raises(RuntimeError, match="changed after opening"):
            asset.decode_audio()


def test_cached_audio_is_not_reused_after_source_changes(tmp_path, monkeypatch) -> None:
    source = tmp_path / "input.wav"
    source.write_bytes(b"x")
    monkeypatch.setattr(media, "_decode_normalized_audio", lambda _source, target: _write_wav(target))
    with media.open_media(source) as asset:
        audio = asset.decode_audio()
        assert audio.path.is_file()
        source.write_bytes(b"changed")
        with pytest.raises(RuntimeError, match="changed after opening"):
            asset.decode_audio()


def test_invalid_normalized_format_is_rejected(tmp_path) -> None:
    path = tmp_path / "wrong.wav"
    _write_wav(path, rate=8000)
    with pytest.raises(RuntimeError, match="16 kHz"):
        media._read_audio_timeline(path)
    path.write_bytes(b"invalid")
    with pytest.raises(RuntimeError, match="WAV metadata"):
        media._read_audio_timeline(path)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="optional local FFmpeg integration")
def test_real_ffmpeg_normalized_audio_keeps_exact_sample_count(tmp_path) -> None:
    source = tmp_path / "input.wav"
    _write_wav(source)
    with media.open_media(source) as asset:
        audio = asset.decode_audio()
        assert audio.timeline.sample_count == 16001
        assert audio.timeline.sample_rate == 16000
        assert audio.timeline.media_origin_s is None


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="optional local FFmpeg integration")
def test_real_video_with_delayed_audio_preserves_legacy_normalized_clock(tmp_path) -> None:
    source = tmp_path / "delayed.mkv"
    subprocess.run(
        [
            media.require_ffmpeg(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=32x32:r=10:d=1",
            "-itsoffset",
            "0.25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=0.5",
            # Omit a video frame so the fixture also has unequal frame intervals.
            "-vf",
            r"select=not(eq(n\,2))",
            "-fps_mode",
            "vfr",
            "-c:v",
            "ffv1",
            "-c:a",
            "pcm_s16le",
            str(source),
        ],
        capture_output=True,
        check=True,
    )
    with media.open_media(source) as asset:
        audio = asset.decode_audio()
        assert audio.timeline.sample_count == 12000
        with wave.open(str(audio.path), "rb") as wav:
            assert wav.readframes(4000) == b"\0\0" * 4000
            assert any(wav.readframes(8000))
        # The normalized clock is measurable; a general source PTS map is not.
        assert audio.timeline.normalized_time_s(4000) == Fraction(1, 4)
        assert audio.timeline.media_origin_s is None
