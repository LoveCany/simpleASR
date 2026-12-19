"""Resolve and validate the existing ASR routes without importing model runtimes."""

from __future__ import annotations

import logging
import re
from copy import deepcopy
from dataclasses import dataclass, field, fields
from math import isfinite
from pathlib import Path
from typing import Literal

from .chunking import validate_chunk_policy
from .config import AppConfig, resolve_path
from .engines import ENGINE_REGISTRY, MODEL_SPECS, QWEN_LANGUAGE_ALIASES, EngineCapability
from .speech import VadPolicy


@dataclass(frozen=True, slots=True)
class RequiredModel:
    name: str
    path: Path
    label: str


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    capability: EngineCapability
    models: tuple[RequiredModel, ...]
    requested_device: str
    cpu_precision: str
    cuda_precision: str
    language: str | None
    stages: tuple[str, ...]
    chunking: Literal["native", "legacy-low-energy", "fixed", "vad-guided"]
    native_vad_enabled: bool
    staged_gpu: bool
    inactive_options: tuple[str, ...]
    ignored_options: tuple[str, ...]
    _config: AppConfig = field(repr=False)

    @property
    def config(self) -> AppConfig:
        """Return an independent copy so post-resolution edits cannot change the plan."""
        return deepcopy(self._config)

    def model(self, name: str) -> RequiredModel:
        for model in self.models:
            if model.name == name:
                return model
        raise ValueError(f"model {name!r} is not in the {self.capability.name} plan")

    def precision_for(self, device: str) -> str:
        if device == "cpu":
            return self.cpu_precision
        if re.fullmatch(r"cuda(?::[0-9]+)?", device):
            return self.cuda_precision
        raise ValueError(f"unresolved or unsupported device: {device}")


def _number(value: object, name: str, *, minimum: float = 0, strict: bool = False, integer: bool = False) -> None:
    valid_type = type(value) is int if integer else type(value) in (float, int)
    if (
        not valid_type
        or (type(value) is float and not isfinite(value))
        or value < minimum
        or (strict and value == minimum)
    ):
        bound = "greater than" if strict else "at least"
        kind = "an integer" if integer else "a finite number"
        raise ValueError(f"{name} must be {kind} {bound} {minimum:g}")


def _boolean(value: object, name: str) -> None:
    if type(value) is not bool:
        raise ValueError(f"{name} must be true or false")


def validate_alignment_window(target_s: float, search_s: float, hard_limit_s: float, energy_window_ms: float) -> None:
    _number(target_s, "alignment.max_window_s", strict=True)
    _number(search_s, "alignment.boundary_search_s")
    _number(energy_window_ms, "alignment.energy_window_ms", strict=True)
    if target_s > hard_limit_s or search_s > hard_limit_s or target_s + search_s > hard_limit_s:
        raise ValueError(
            "alignment.max_window_s + alignment.boundary_search_s "
            f"must not exceed the ForcedAligner limit ({hard_limit_s:g}s)"
        )


def _changed_fields(config: object, default: object, section: str) -> list[str]:
    return [
        f"{section}.{item.name}"
        for item in fields(default)
        if getattr(config, item.name) != getattr(default, item.name)
    ]


def resolve_execution_plan(config: AppConfig, base: Path) -> ExecutionPlan:
    """Validate active options, preserve legacy defaults and report inactive overrides."""
    if not isinstance(config.engine, str) or config.engine not in ENGINE_REGISTRY:
        raise ValueError(f"unsupported engine: {config.engine}")
    capability = ENGINE_REGISTRY[config.engine]
    config = deepcopy(config)
    default = AppConfig()
    common = config.inference
    if not isinstance(common.device, str) or not re.fullmatch(r"auto|cpu|cuda(?::[0-9]+)?", common.device):
        raise ValueError("inference.device must be auto, cpu, cuda, or cuda:N")
    if not isinstance(common.precision, str) or common.precision not in capability.precisions:
        raise ValueError(f"inference.precision is unsupported for {capability.name}")
    if common.language is not None and (not isinstance(common.language, str) or not common.language.strip()):
        raise ValueError("inference.language must be a non-empty language code or supported name")
    if not isinstance(common.context, str):
        raise ValueError("inference.context must be a string")
    language = common.language
    ignored: list[str] = []
    inactive: list[str] = []
    cpu_precision = capability.cpu_default_precision if common.precision == "auto" else common.precision
    cuda_precision = capability.cuda_default_precision if common.precision == "auto" else common.precision
    if capability.adapter_family == "qwen":
        if language is None:
            raise ValueError("inference.language must be explicit for Qwen ForcedAligner")
        language = QWEN_LANGUAGE_ALIASES.get(language, language.strip().capitalize())
        if language not in capability.languages:
            raise ValueError(
                f"inference.language {common.language!r} is unsupported by the Qwen ASR + ForcedAligner route"
            )
        if common.precision not in ("auto", "float32") and common.device == "cpu":
            ignored.append("inference.precision (Qwen CPU uses float32)")
        elif common.precision not in ("auto", "float32") and common.device == "auto":
            ignored.append("inference.precision if auto selects CPU (Qwen CPU uses float32)")
        cpu_precision = "float32"
        _boolean(config.alignment.enabled, "alignment.enabled")
        if not config.alignment.enabled:
            raise ValueError("Qwen3-ASR requires alignment.enabled=true for ASS timestamps")
        assert capability.max_window_s is not None
        strategy = config.chunking.strategy
        if strategy == "legacy-low-energy":
            validate_alignment_window(
                config.alignment.max_window_s,
                config.alignment.boundary_search_s,
                capability.max_window_s,
                config.alignment.energy_window_ms,
            )
            ignored.extend(
                field
                for field in _changed_fields(config.chunking, default.chunking, "chunking")
                if field != "chunking.strategy"
            )
        elif strategy in ("fixed", "vad-guided"):
            validate_chunk_policy(
                config.chunking.target_s,
                config.chunking.search_s if strategy == "vad-guided" else 0,
                capability.max_window_s,
            )
            ignored.extend(
                field
                for field in _changed_fields(config.alignment, default.alignment, "alignment")
                if field != "alignment.enabled"
            )
            if strategy == "vad-guided":
                _number(config.chunking.preferred_pause_ms, "chunking.preferred_pause_ms", integer=True)
                VadPolicy(
                    config.chunking.vad_threshold,
                    0,
                    config.chunking.vad_min_silence_ms,
                    config.chunking.vad_speech_pad_ms,
                )
            else:
                ignored.extend(
                    field
                    for field in _changed_fields(config.chunking, default.chunking, "chunking")
                    if field not in ("chunking.strategy", "chunking.target_s")
                )
        else:
            raise ValueError("chunking.strategy must be legacy-low-energy, fixed or vad-guided")
        _number(config.qwen.max_new_tokens, "qwen.max_new_tokens", minimum=1, integer=True)
        _number(config.qwen.max_inference_batch_size, "qwen.max_inference_batch_size", minimum=1, integer=True)
        _boolean(config.qwen.staged_gpu, "qwen.staged_gpu")
        inactive.extend(
            ("vad", "whisper", "inference.beam_size", "inference.max_segment_s", "inference.condition_on_previous_text")
        )
        ignored.extend(_changed_fields(config.vad, default.vad, "vad"))
        ignored.extend(_changed_fields(config.whisper, default.whisper, "whisper"))
        for name in ("beam_size", "max_segment_s", "condition_on_previous_text"):
            if getattr(common, name) != getattr(default.inference, name):
                ignored.append(f"inference.{name}")
        stages = ("chunk-plan", "recognition", "alignment", "assembly")
        chunking, native_vad_enabled, staged_gpu = strategy, False, config.qwen.staged_gpu
    elif capability.adapter_family == "whisper":
        if language is not None and language not in capability.languages:
            raise ValueError(f"inference.language {language!r} is unsupported by {capability.name}")
        _number(common.beam_size, "inference.beam_size", minimum=1, integer=True)
        _boolean(common.condition_on_previous_text, "inference.condition_on_previous_text")
        _boolean(config.vad.enabled, "vad.enabled")
        if config.vad.enabled:
            _number(common.max_segment_s, "inference.max_segment_s", strict=True)
            _number(config.vad.threshold, "vad.threshold")
            if config.vad.threshold > 1:
                raise ValueError("vad.threshold must not exceed 1")
            for name in ("min_speech_ms", "min_silence_ms", "speech_pad_ms"):
                _number(getattr(config.vad, name), f"vad.{name}", integer=True)
        else:
            inactive.extend(
                (
                    "vad.threshold",
                    "vad.min_speech_ms",
                    "vad.min_silence_ms",
                    "vad.speech_pad_ms",
                    "inference.max_segment_s",
                )
            )
            ignored.extend(
                option for option in _changed_fields(config.vad, default.vad, "vad") if option != "vad.enabled"
            )
            if common.max_segment_s != default.inference.max_segment_s:
                ignored.append("inference.max_segment_s")
        if config.whisper.hallucination_silence_s is not None:
            _number(config.whisper.hallucination_silence_s, "whisper.hallucination_silence_s")
        _number(config.whisper.repetition_penalty, "whisper.repetition_penalty", strict=True)
        _number(config.whisper.no_repeat_ngram_size, "whisper.no_repeat_ngram_size", integer=True)
        inactive.extend(("alignment", "qwen", "chunking"))
        ignored.extend(_changed_fields(config.chunking, default.chunking, "chunking"))
        ignored.extend(_changed_fields(config.alignment, default.alignment, "alignment"))
        ignored.extend(_changed_fields(config.qwen, default.qwen, "qwen"))
        stages = ("native-recognition-timing", "assembly")
        chunking, native_vad_enabled, staged_gpu = "native", config.vad.enabled, False
    else:
        raise ValueError(f"unsupported adapter family: {capability.adapter_family}")

    models = []
    for name in capability.models:
        spec = MODEL_SPECS[name]
        value = getattr(config.models, spec.config_field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"models.{spec.config_field} must be a non-empty local path")
        models.append(RequiredModel(name, resolve_path(value, base), spec.label))
    return ExecutionPlan(
        capability=capability,
        models=tuple(models),
        requested_device=common.device,
        cpu_precision=cpu_precision,
        cuda_precision=cuda_precision,
        language=language,
        stages=stages,
        chunking=chunking,
        native_vad_enabled=native_vad_enabled,
        staged_gpu=staged_gpu,
        inactive_options=tuple(inactive),
        ignored_options=tuple(ignored),
        _config=config,
    )


def report_ignored_options(plan: ExecutionPlan) -> None:
    for option in plan.ignored_options:
        logging.getLogger(__name__).warning("Not used by %s: %s", plan.capability.name, option)
