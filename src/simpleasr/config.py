from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from .engines import ENGINE_NAMES as ENGINE_NAMES
from .engines import MODEL_SPECS


@dataclass(slots=True)
class ModelConfig:
    faster_whisper_v2: str = f"models/{MODEL_SPECS['faster-whisper-v2'].directory}"
    faster_whisper_v3: str = f"models/{MODEL_SPECS['faster-whisper-v3'].directory}"
    qwen3_asr: str = f"models/{MODEL_SPECS['qwen3-asr'].directory}"
    qwen3_aligner: str = f"models/{MODEL_SPECS['qwen3-aligner'].directory}"


@dataclass(slots=True)
class InferenceConfig:
    language: str | None = "ja"
    device: str = "auto"
    precision: str = "auto"
    context: str = ""
    beam_size: int = 5
    max_segment_s: float = 30.0
    condition_on_previous_text: bool = False


@dataclass(slots=True)
class VadConfig:
    enabled: bool = True
    threshold: float = 0.5
    min_speech_ms: int = 250
    min_silence_ms: int = 500
    speech_pad_ms: int = 300


@dataclass(slots=True)
class AlignmentConfig:
    enabled: bool = True
    # The current Qwen3 ForcedAligner runtime rejects inputs over 180 seconds.
    # Staged inference keeps a 170s window within a 16 GB consumer GPU budget.
    max_window_s: float = 170.0
    boundary_search_s: float = 5.0
    energy_window_ms: float = 100.0


@dataclass(slots=True)
class ChunkingConfig:
    strategy: str = "legacy-low-energy"
    target_s: float = 30.0
    search_s: float = 5.0
    vad_threshold: float = 0.35
    vad_min_silence_ms: int = 100
    vad_speech_pad_ms: int = 40
    preferred_pause_ms: int = 0


@dataclass(slots=True)
class WhisperConfig:
    hallucination_silence_s: float | None = 2.0
    repetition_penalty: float = 1.05
    no_repeat_ngram_size: int = 0


@dataclass(slots=True)
class QwenConfig:
    max_new_tokens: int = 1024
    max_inference_batch_size: int = 1
    staged_gpu: bool = True


@dataclass(slots=True)
class SubtitleConfig:
    font_name: str = "Source Han Sans"
    font_size: int = 60
    primary_color: str = "&H00FFFFFF"
    outline_color: str = "&H00101010"
    outline: int = 3
    shadow: int = 1
    margin_v: int = 45
    max_chars_per_line: int = 22
    max_lines: int = 2
    target_chars_per_cue: int = 28
    max_chars_per_cue: int = 44
    pause_break_ms: int = 550
    soft_pause_ms: int = 280
    min_cue_ms: int = 700
    max_cue_ms: int = 7000
    min_chars_per_cue: int = 6
    short_cue_merge_ms: int = 0

    def __post_init__(self) -> None:
        if type(self.short_cue_merge_ms) is not int or self.short_cue_merge_ms < 0:
            raise ValueError("subtitle.short_cue_merge_ms must be an integer at least 0")


@dataclass(slots=True)
class AppConfig:
    engine: str = "faster-whisper-v3"
    models: ModelConfig = field(default_factory=ModelConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    qwen: QwenConfig = field(default_factory=QwenConfig)
    subtitle: SubtitleConfig = field(default_factory=SubtitleConfig)


def _construct(cls: type, value: Any, name: str):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    known = {item.name for item in fields(cls)}
    unknown = set(value) - known
    if unknown:
        raise ValueError(f"unknown {name} keys: {', '.join(sorted(unknown))}")
    return cls(**value)


def load_config(path: Path | None) -> tuple[AppConfig, Path]:
    config_path = (path or Path("config.json")).resolve()
    if config_path.exists():
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    elif path is not None:
        raise FileNotFoundError(f"configuration file not found: {config_path}")
    else:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("configuration root must be a JSON object")
    allowed = {item.name for item in fields(AppConfig)}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError("retired configuration schema; migrate these keys: " + ", ".join(sorted(unknown)))
    config = AppConfig(
        engine=raw.get("engine", "faster-whisper-v3"),
        models=_construct(ModelConfig, raw.get("models", {}), "models"),
        inference=_construct(InferenceConfig, raw.get("inference", {}), "inference"),
        vad=_construct(VadConfig, raw.get("vad", {}), "vad"),
        alignment=_construct(AlignmentConfig, raw.get("alignment", {}), "alignment"),
        chunking=_construct(ChunkingConfig, raw.get("chunking", {}), "chunking"),
        whisper=_construct(WhisperConfig, raw.get("whisper", {}), "whisper"),
        qwen=_construct(QwenConfig, raw.get("qwen", {}), "qwen"),
        subtitle=_construct(SubtitleConfig, raw.get("subtitle", {}), "subtitle"),
    )
    if config.engine not in ENGINE_NAMES:
        raise ValueError(f"engine must be one of: {', '.join(ENGINE_NAMES)}")
    if type(config.qwen.max_inference_batch_size) is not int or config.qwen.max_inference_batch_size < 1:
        raise ValueError("qwen.max_inference_batch_size must be at least 1")
    if type(config.qwen.max_new_tokens) is not int or config.qwen.max_new_tokens < 1:
        raise ValueError("qwen.max_new_tokens must be at least 1")
    if not isinstance(config.qwen.staged_gpu, bool):
        raise ValueError("qwen.staged_gpu must be true or false")
    return config, config_path.parent


def resolve_path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()
