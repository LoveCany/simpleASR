from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable

from ..types import Transcript

ProgressCallback = Callable[[str, int, int, float | None, float | None], None]


class ASRAdapter(ABC):
    name: str
    device: str

    @abstractmethod
    def transcribe(self, audio: Path, progress: ProgressCallback | None = None) -> Transcript: ...


def require_local_model(path: Path, label: str) -> None:
    if not path.is_dir() or not any(path.iterdir()):
        raise FileNotFoundError(f"local {label} model is missing: {path}\nRun download-models first.")
