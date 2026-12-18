from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from json import dumps
from pathlib import Path
from typing import Iterator

from .timeline import AudioTimeline

_SAMPLE_RATE = 16000
_NORMALIZATION_RECIPE = "ffmpeg/auto-audio/mono/16000/pcm_s16le/async=1/first_pts=0"


def _identity(*parts: str | int) -> str:
    return sha256(dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class MediaSource:
    """Resolved input identity, not a cryptographic fingerprint of its contents."""

    path: Path
    size_bytes: int
    mtime_ns: int

    @property
    def source_id(self) -> str:
        return _identity(str(self.path), self.size_bytes, self.mtime_ns)

    @classmethod
    def from_path(cls, path: Path) -> MediaSource:
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"input audio not found: {resolved}")
        stat = resolved.stat()
        return cls(resolved, stat.st_size, stat.st_mtime_ns)


@dataclass(frozen=True, slots=True)
class AudioSource:
    """Normalized audio available only for the lifetime of its media asset."""

    source_id: str
    audio_id: str
    path: Path
    timeline: AudioTimeline
    # None records automatic FFmpeg stream selection, not a known stream number.
    stream_index: int | None = None


@dataclass(slots=True)
class MediaAsset:
    """Context-scoped original media and its lazily decoded audio asset."""

    source: MediaSource
    _workspace: Path
    _audio: AudioSource | None = field(default=None, init=False)
    _closed: bool = field(default=False, init=False)

    def decode_audio(self) -> AudioSource:
        if self._closed:
            raise RuntimeError("media asset is closed")
        self._validate_source()
        if self._audio is None:
            target = self._workspace / "audio.wav"
            _decode_normalized_audio(self.source.path, target)
            self._validate_source()
            timeline = _read_audio_timeline(target)
            self._audio = AudioSource(
                source_id=self.source.source_id,
                audio_id=_identity(self.source.source_id, _NORMALIZATION_RECIPE),
                path=target,
                timeline=timeline,
            )
        return self._audio

    def _validate_source(self) -> None:
        if MediaSource.from_path(self.source.path) != self.source:
            raise RuntimeError("input media changed after opening; reopen it before decoding")


def require_ffmpeg() -> str:
    executable = shutil.which("ffmpeg")
    if not executable:
        raise RuntimeError("ffmpeg was not found in PATH; install FFmpeg before transcribing")
    return executable


def _decode_normalized_audio(source: Path, target: Path) -> None:
    ffmpeg = require_ffmpeg()
    process = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(_SAMPLE_RATE),
            "-af",
            f"aresample={_SAMPLE_RATE}:async=1:first_pts=0",
            "-c:a",
            "pcm_s16le",
            str(target),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if process.returncode:
        detail = process.stderr.strip() or "unknown ffmpeg error"
        raise RuntimeError(f"could not decode input audio: {detail}")


def _read_audio_timeline(path: Path) -> AudioTimeline:
    try:
        with wave.open(str(path), "rb") as audio:
            if audio.getframerate() != _SAMPLE_RATE or audio.getnchannels() != 1 or audio.getsampwidth() != 2:
                raise RuntimeError("normalized audio must be 16 kHz mono 16-bit PCM")
            # Audio sample time is known; the original media/PTS origin is not.
            return AudioTimeline(audio.getframerate(), audio.getnframes())
    except (wave.Error, EOFError, OSError) as exc:
        raise RuntimeError(f"could not read normalized WAV metadata: {exc}") from exc


@contextmanager
def open_media(source: Path) -> Iterator[MediaAsset]:
    """Keep original media identity and temporary derived audio in one scope."""
    original = MediaSource.from_path(source)
    with tempfile.TemporaryDirectory(prefix="simpleasr-") as temp_dir:
        asset = MediaAsset(original, Path(temp_dir))
        try:
            yield asset
        finally:
            asset._closed = True


@contextmanager
def normalized_audio(source: Path) -> Iterator[Path]:
    """Compatibility wrapper for consumers expecting a normalized WAV path."""
    with open_media(source) as media:
        yield media.decode_audio().path
