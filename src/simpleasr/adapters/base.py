from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from ..artifacts import AcousticArtifact
from ..media import AudioSource
from ..types import ProgressCallback as ProgressCallback
from ..types import Transcript


class ASRAdapter(ABC):
    name: str
    device: str

    def transcribe_audio(self, audio: AudioSource, progress: ProgressCallback | None = None) -> Transcript:
        return self.transcribe(audio.path, progress)

    def transcribe_artifact(self, audio: AudioSource, progress: ProgressCallback | None = None) -> AcousticArtifact:
        # Compatibility for external adapters that only supply effective units.
        return AcousticArtifact.from_result(audio, self.transcribe_audio(audio, progress), device=self.device)

    @abstractmethod
    def transcribe(self, audio: Path, progress: ProgressCallback | None = None) -> Transcript: ...


def require_local_model(path: Path, label: str) -> None:
    if not path.is_dir() or not any(path.iterdir()):
        raise FileNotFoundError(f"local {label} model is missing: {path}\nRun download-models first.")
