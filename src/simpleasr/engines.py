"""Lightweight catalog of supported engines and their official model inventory."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal


@dataclass(frozen=True, slots=True)
class ModelSpec:
    config_field: str
    repository: str
    directory: str
    label: str


MODEL_SPECS = MappingProxyType(
    {
        "faster-whisper-v2": ModelSpec(
            "faster_whisper_v2", "Systran/faster-whisper-large-v2", "faster-whisper-large-v2", "Whisper Large v2"
        ),
        "faster-whisper-v3": ModelSpec(
            "faster_whisper_v3", "Systran/faster-whisper-large-v3", "faster-whisper-large-v3", "Whisper Large v3"
        ),
        "qwen3-asr": ModelSpec("qwen3_asr", "Qwen/Qwen3-ASR-1.7B", "Qwen3-ASR-1.7B", "Qwen3-ASR-1.7B"),
        "qwen3-aligner": ModelSpec(
            "qwen3_aligner", "Qwen/Qwen3-ForcedAligner-0.6B", "Qwen3-ForcedAligner-0.6B", "Qwen3-ForcedAligner-0.6B"
        ),
    }
)


# Accepted tokenizer codes in the locked faster-whisper version. Model-specific
# availability still depends on the actual model snapshot.
_WHISPER_LANGUAGES = frozenset(
    "af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo fr gl gu ha haw he hi hr ht "
    "hu hy id is it ja jw ka kk km kn ko la lb ln lo lt lv mg mi mk ml mn mr ms mt my ne nl nn no oc pa pl "
    "ps pt ro ru sa sd si sk sl sn so sq sr su sv sw ta te tg th tk tl tr tt uk ur uz vi yi yo zh yue".split()
)
# Intersection of the ASR language list and the bundled ForcedAligner model
# snapshot's advertised support_languages, not the ASR-only language list.
QWEN_ALIGNMENT_LANGUAGES = frozenset(
    "Chinese Cantonese English German Spanish French Italian Portuguese Russian Korean Japanese".split()
)
QWEN_LANGUAGE_ALIASES = MappingProxyType({"ja": "Japanese", "en": "English", "zh": "Chinese", "ko": "Korean"})
QWEN_ALIGNMENT_LIMIT_S = 180.0
_WHISPER_PRECISIONS = frozenset(
    {
        "auto",
        "default",
        "int8",
        "int8_float32",
        "int8_float16",
        "int8_bfloat16",
        "int16",
        "float16",
        "float32",
        "bfloat16",
    }
)


@dataclass(frozen=True, slots=True)
class EngineCapability:
    name: str
    adapter_family: Literal["whisper", "qwen"]
    route: Literal["native", "staged"]
    models: tuple[str, ...]
    native_timing: Literal["word", "segment", "none"]
    timing_coordinates: Literal["normalized-audio", "model-input"]
    native_vad: bool
    external_chunking: bool
    external_alignment: bool
    speaker_turns: bool
    max_window_s: float | None
    languages: frozenset[str]
    precisions: frozenset[str]
    cpu_default_precision: str
    cuda_default_precision: str
    backend_variant: str | None = None


ENGINE_REGISTRY = MappingProxyType(
    {
        name: EngineCapability(
            name=name,
            adapter_family="whisper",
            route="native",
            models=(name,),
            native_timing="word",
            timing_coordinates="normalized-audio",
            native_vad=True,
            external_chunking=False,
            external_alignment=False,
            speaker_turns=False,
            max_window_s=None,
            languages=_WHISPER_LANGUAGES if version == "v3" else _WHISPER_LANGUAGES - {"yue"},
            precisions=_WHISPER_PRECISIONS,
            cpu_default_precision="int8",
            cuda_default_precision="float16",
            backend_variant=version,
        )
        for name, version in (("faster-whisper-v2", "v2"), ("faster-whisper-v3", "v3"))
    }
    | {
        "qwen3-asr": EngineCapability(
            name="qwen3-asr",
            adapter_family="qwen",
            route="staged",
            models=("qwen3-asr", "qwen3-aligner"),
            native_timing="none",
            timing_coordinates="model-input",
            native_vad=False,
            external_chunking=True,
            external_alignment=True,
            speaker_turns=False,
            max_window_s=QWEN_ALIGNMENT_LIMIT_S,
            languages=QWEN_ALIGNMENT_LANGUAGES,
            precisions=frozenset({"auto", "float16", "float32", "bfloat16"}),
            cpu_default_precision="float32",
            cuda_default_precision="bfloat16",
        ),
    }
)
ENGINE_NAMES = tuple(ENGINE_REGISTRY)
