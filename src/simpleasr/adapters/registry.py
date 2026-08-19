from pathlib import Path

from ..config import AppConfig
from .base import ASRAdapter, ProgressCallback
from .qwen import Qwen3ASRAdapter
from .whisper import FasterWhisperAdapter


def create_adapter(config: AppConfig, base: Path, progress: ProgressCallback | None = None) -> ASRAdapter:
    if config.engine == "faster-whisper-v2":
        return FasterWhisperAdapter("v2", config, base)
    if config.engine == "faster-whisper-v3":
        return FasterWhisperAdapter("v3", config, base)
    if config.engine == "qwen3-asr":
        return Qwen3ASRAdapter(config, base, progress)
    raise ValueError(f"unsupported engine: {config.engine}")
