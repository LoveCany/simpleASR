from __future__ import annotations

import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


def require_ffmpeg() -> str:
    executable = shutil.which("ffmpeg")
    if not executable:
        raise RuntimeError("ffmpeg was not found in PATH; install FFmpeg before transcribing")
    return executable


@contextmanager
def normalized_audio(source: Path) -> Iterator[Path]:
    if not source.is_file():
        raise FileNotFoundError(f"input audio not found: {source}")
    ffmpeg = require_ffmpeg()
    with tempfile.TemporaryDirectory(prefix="simpleasr-") as temp_dir:
        target = Path(temp_dir) / "audio.wav"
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
                "16000",
                "-af",
                "aresample=16000:async=1:first_pts=0",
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
        yield target
