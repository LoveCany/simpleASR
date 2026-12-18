from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from ..media import AudioSource
from ..types import ProgressCallback as ProgressCallback
from ..types import Transcript


class ASRAdapter(ABC):
    name: str
    device: str

    def transcribe_audio(self, audio: AudioSource, progress: ProgressCallback | None = None) -> Transcript:
        return self.transcribe(audio.path, progress)

    @abstractmethod
    def transcribe(self, audio: Path, progress: ProgressCallback | None = None) -> Transcript: ...


def require_local_model(path: Path, label: str) -> None:
    if not path.is_dir() or not any(path.iterdir()):
        raise FileNotFoundError(f"local {label} model is missing: {path}\nRun download-models first.")
