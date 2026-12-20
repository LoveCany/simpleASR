"""Opt-in targeted ForcedAligner recovery for zero-duration omitted raw timing units."""

from __future__ import annotations

import logging
import re
import unicodedata
import wave
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator, Literal

from .adapters.base import require_local_model
from .artifacts import AcousticArtifact, AudioReference, EffectiveUnit
from .config import AppConfig, resolve_path
from .cuda import select_device
from .engines import (
    ENGINE_REGISTRY,
    MODEL_SPECS,
    QWEN_ALIGNMENT_LANGUAGES,
    QWEN_ALIGNMENT_LIMIT_S,
    QWEN_LANGUAGE_ALIASES,
)
from .evidence import RawSpan, RawTiming, raw_number
from .media import AudioSource
from .refinement import lexical_chars
from .staged import LocalTimedUnit
from .types import TimedUnit

if TYPE_CHECKING:
    from numpy import ndarray

ALGORITHM = "qwen3-forced-aligner-zero-duration-recovery-v1"
AlignerFn = Callable[["ndarray", int, str, str], tuple[LocalTimedUnit, ...]]
_JAPANESE_RETRY_SEPARATORS = (" ", "、", ",")
MAX_CONTEXT_TOKENS = 3
MAX_ANCHOR_SHIFT_MS = 480


@dataclass(frozen=True, slots=True)
class RecoveryPolicy:
    min_token_ms: int = 80
    min_window_ms: int = 500
    max_window_ms: int = 10000
    anchor_tolerance_ms: int = 240
    require_speech_when_available: bool = True
    context_tokens: int = 0
    max_anchor_shift_ms: int = 0
    edge_anchor_revision: bool = False

    def __post_init__(self) -> None:
        for name in (
            "min_token_ms",
            "min_window_ms",
            "max_window_ms",
            "anchor_tolerance_ms",
            "context_tokens",
            "max_anchor_shift_ms",
        ):
            value = getattr(self, name)
            if type(value) is not int:
                raise ValueError(f"recovery policy {name} must be an integer")
        if self.min_token_ms < 1:
            raise ValueError("recovery policy min_token_ms must be at least 1")
        if self.min_window_ms < 1 or self.max_window_ms < self.min_window_ms:
            raise ValueError("recovery policy window bounds are invalid")
        if self.max_window_ms > int(QWEN_ALIGNMENT_LIMIT_S * 1000):
            raise ValueError("recovery policy max_window_ms exceeds ForcedAligner limit")
        if self.anchor_tolerance_ms < 0:
            raise ValueError("recovery policy anchor_tolerance_ms must be non-negative")
        if type(self.require_speech_when_available) is not bool:
            raise ValueError("recovery policy require_speech_when_available must be true or false")
        if type(self.edge_anchor_revision) is not bool:
            raise ValueError("recovery policy edge_anchor_revision must be true or false")
        if not (0 <= self.context_tokens <= MAX_CONTEXT_TOKENS):
            raise ValueError(f"recovery policy context_tokens must be between 0 and {MAX_CONTEXT_TOKENS}")
        if not (0 <= self.max_anchor_shift_ms <= MAX_ANCHOR_SHIFT_MS):
            raise ValueError(f"recovery policy max_anchor_shift_ms must be between 0 and {MAX_ANCHOR_SHIFT_MS}")
        if self.max_anchor_shift_ms > 0 and self.context_tokens < 1:
            raise ValueError("recovery policy max_anchor_shift_ms > 0 requires context_tokens >= 1")
        if self.edge_anchor_revision and (self.max_anchor_shift_ms == 0 or self.context_tokens < 1):
            raise ValueError(
                "recovery policy edge_anchor_revision requires max_anchor_shift_ms > 0 and context_tokens >= 1"
            )


@dataclass(frozen=True, slots=True)
class RecoveryRuntime:
    model_name: str
    expected_repository: str
    model_path: Path
    device: str
    requested_device: str
    precision: str
    requested_precision: str
    language: str
    backend_package: str
    backend_version: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "expected_repository": self.expected_repository,
            "local_path": str(self.model_path),
            "device": self.device,
            "requested_device": self.requested_device,
            "precision": self.precision,
            "requested_precision": self.requested_precision,
            "language": self.language,
            "backend_package": self.backend_package,
            "backend_version": self.backend_version,
            "local_files_only": True,
        }


def _require_local_aligner_dir(path: Path) -> None:
    spec = MODEL_SPECS["qwen3-aligner"]
    require_local_model(path, spec.label)
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"local {spec.label} model directory is incomplete (missing config.json): {path}")


def resolve_recovery_runtime(artifact: AcousticArtifact, config: AppConfig, config_base: Path) -> RecoveryRuntime:
    """Validate local-only Qwen aligner settings and require exact agreement with artifact manifest."""
    if artifact.raw_spans is None:
        raise ValueError("recovery requires raw timing evidence")
    if artifact.to_transcript().metadata.get("recovery") is not None:
        raise ValueError("already recovered; replay from an unrecovered acoustic artifact")
    manifest = artifact.to_dict()["manifest"]
    if manifest.get("engine") != "qwen3-asr" or not artifact.engine.startswith("qwen3-asr"):
        raise ValueError("targeted ForcedAligner recovery supports only Qwen3-ASR artifacts")
    backend_package = manifest.get("backend_package")
    if backend_package is not None and backend_package != "qwen-asr":
        raise ValueError(f"unsupported recovery backend package in manifest: {backend_package!r}")

    models = manifest.get("models")
    manifest_aligner = None
    if isinstance(models, list):
        for entry in models:
            if isinstance(entry, dict) and entry.get("name") == "qwen3-aligner":
                manifest_aligner = entry
                break
    if (
        manifest_aligner is None
        or not isinstance(manifest_aligner.get("local_path"), str)
        or not manifest_aligner["local_path"]
    ):
        raise ValueError("artifact manifest does not record a local qwen3-aligner model")
    expected_repo = MODEL_SPECS["qwen3-aligner"].repository
    if manifest_aligner.get("expected_repository") not in (None, expected_repo):
        raise ValueError("artifact manifest aligner repository does not match Qwen3-ForcedAligner-0.6B")

    raw_model_path = config.models.qwen3_aligner
    if not isinstance(raw_model_path, str) or not raw_model_path.strip():
        raise ValueError("models.qwen3_aligner must be a non-empty local path")
    aligner_path = resolve_path(raw_model_path, config_base)
    _require_local_aligner_dir(aligner_path)
    manifest_path = Path(manifest_aligner["local_path"]).expanduser().resolve()
    if aligner_path.resolve() != manifest_path:
        raise ValueError(f"recovery aligner model path {aligner_path} does not match artifact manifest {manifest_path}")

    capability = ENGINE_REGISTRY["qwen3-asr"]
    requested_device = config.inference.device
    if not isinstance(requested_device, str) or not re.fullmatch(r"auto|cpu|cuda(?::[0-9]+)?", requested_device):
        raise ValueError("inference.device must be auto, cpu, cuda, or cuda:N")
    device = select_device(requested_device)
    if manifest.get("device") != device:
        raise ValueError(f"recovery device {device!r} does not match artifact manifest {manifest.get('device')!r}")

    requested_precision = config.inference.precision
    if not isinstance(requested_precision, str) or requested_precision not in capability.precisions:
        raise ValueError("inference.precision is unsupported for Qwen3 ForcedAligner")
    precision = (
        capability.cpu_default_precision
        if device == "cpu"
        else (capability.cuda_default_precision if requested_precision == "auto" else requested_precision)
    )
    if manifest.get("precision") != precision:
        raise ValueError(
            f"recovery precision {precision!r} does not match artifact manifest {manifest.get('precision')!r}"
        )

    raw_language = config.inference.language
    if not isinstance(raw_language, str) or not raw_language.strip():
        raise ValueError("inference.language must be explicit for Qwen ForcedAligner recovery")
    language = QWEN_LANGUAGE_ALIASES.get(raw_language, raw_language.strip().capitalize())
    if language not in QWEN_ALIGNMENT_LANGUAGES:
        raise ValueError(f"inference.language {raw_language!r} is unsupported by Qwen ForcedAligner")
    if manifest.get("language") != language or artifact.language != language:
        raise ValueError(
            f"recovery language {language!r} does not match artifact manifest/language "
            f"({manifest.get('language')!r} / {artifact.language!r})"
        )

    try:
        installed_version = version("qwen-asr")
    except PackageNotFoundError:
        installed_version = None
    if manifest.get("backend_version") != installed_version or installed_version is None:
        raise ValueError("recovery requires the qwen-asr version recorded in the artifact manifest")

    return RecoveryRuntime(
        model_name="qwen3-aligner",
        expected_repository=expected_repo,
        model_path=aligner_path,
        device=device,
        requested_device=requested_device,
        precision=precision,
        requested_precision=requested_precision,
        language=language,
        backend_package="qwen-asr",
        backend_version=installed_version,
    )


@contextmanager
def open_qwen_aligner(runtime: RecoveryRuntime) -> Iterator[AlignerFn]:
    """Load only local Qwen3-ForcedAligner-0.6B and always release GPU resources on exit/failure."""
    _require_local_aligner_dir(runtime.model_path)
    try:
        import torch
        from qwen_asr import Qwen3ForcedAligner
    except ImportError as exc:
        raise RuntimeError("qwen-asr and torch are required for ForcedAligner recovery") from exc

    dtype = getattr(torch, runtime.precision)
    device_map = runtime.device if runtime.device.startswith("cuda") else "cpu"
    aligner = None
    try:
        aligner = Qwen3ForcedAligner.from_pretrained(
            str(runtime.model_path),
            dtype=dtype,
            device_map=device_map,
            local_files_only=True,
        )

        def _align(waveform: ndarray, sample_rate: int, text: str, language: str) -> tuple[LocalTimedUnit, ...]:
            try:
                result = aligner.align(audio=(waveform, sample_rate), text=text, language=language)[0]
            except torch.cuda.OutOfMemoryError as exc:
                if runtime.device.startswith("cuda"):
                    torch.cuda.empty_cache()
                raise RuntimeError("CUDA ran out of memory during targeted Qwen ForcedAligner recovery") from exc
            items = getattr(result, "items", result) if result else ()
            return tuple(
                LocalTimedUnit(
                    str(item.text),
                    None if item.start_time is None else float(item.start_time),
                    None if item.end_time is None else float(item.end_time),
                )
                for item in items
            )

        yield _align
    finally:
        if runtime.device.startswith("cuda"):
            if aligner is not None and hasattr(aligner, "model"):
                try:
                    aligner.model.to("cpu")
                except Exception:
                    logging.getLogger(__name__).exception("Could not offload Qwen ForcedAligner after recovery")
            aligner = None
            try:
                torch.cuda.empty_cache()
            except Exception:
                logging.getLogger(__name__).exception("Could not clear CUDA cache after recovery")


def _normalize_speech_intervals(raw: Any) -> tuple[tuple[int, int], ...] | None:
    if not isinstance(raw, (list, tuple)):
        return None
    intervals: list[tuple[int, int]] = []
    for item in raw:
        if (
            isinstance(item, (list, tuple))
            and len(item) == 2
            and type(item[0]) is int
            and type(item[1]) is int
            and 0 <= item[0] < item[1]
        ):
            intervals.append((item[0], item[1]))
        else:
            return None
    return tuple(intervals)


def _extract_speech_intervals(artifact: AcousticArtifact) -> tuple[tuple[int, int], ...] | None:
    refinement = artifact.to_transcript().metadata.get("refinement")
    if not isinstance(refinement, dict) or refinement.get("abstained"):
        return None
    raw = refinement.get("speech_intervals_ms")
    if not isinstance(raw, list):
        return None
    return _normalize_speech_intervals(raw)


def _speech_overlap_ms(start_ms: int, end_ms: int, speech: tuple[tuple[int, int], ...]) -> int:
    total = 0
    for s, e in speech:
        if e <= start_ms:
            continue
        if s >= end_ms:
            continue
        total += min(end_ms, e) - max(start_ms, s)
    return total


def _is_zero_duration_raw(unit: RawTiming) -> bool:
    return (
        type(unit.start_s) in (int, float)
        and type(unit.end_s) in (int, float)
        and isfinite(unit.start_s)
        and isfinite(unit.end_s)
        and unit.start_s >= 0
        and unit.start_s == unit.end_s
    )


def _is_valid_positive_raw(unit: RawTiming) -> bool:
    return (
        type(unit.start_s) in (int, float)
        and type(unit.end_s) in (int, float)
        and isfinite(unit.start_s)
        and isfinite(unit.end_s)
        and unit.start_s >= 0
        and unit.end_s > unit.start_s
    )


def _retry_text(tokens: tuple[str, ...], language: str) -> str:
    if language.lower() in ("japanese", "chinese", "cantonese"):
        parts: list[str] = []
        for token in tokens:
            if (
                parts
                and parts[-1]
                and token
                and parts[-1][-1].isascii()
                and parts[-1][-1].isalnum()
                and token[0].isascii()
                and token[0].isalnum()
            ):
                parts.append(" ")
            parts.append(token)
        return "".join(parts)
    return " ".join(tokens)


def _is_qwen_kept_char(ch: str) -> bool:
    """Match qwen-asr 0.0.6 Qwen3ForceAlignProcessor.is_kept_char."""
    if ch == "'":
        return True
    cat = unicodedata.category(ch)
    return cat.startswith("L") or cat.startswith("N")


def _qwen_clean_token(token: str) -> str:
    return "".join(ch for ch in token if _is_qwen_kept_char(ch))


def _tokenize_japanese_for_aligner(text: str) -> tuple[str, ...] | None:
    """Mirror qwen-asr 0.0.6 Qwen3ForceAlignProcessor.tokenize_japanese."""
    try:
        import nagisa
    except ImportError:
        return None
    words = nagisa.tagging(text).words
    tokens: list[str] = []
    for word in words:
        cleaned = _qwen_clean_token(word)
        if cleaned:
            tokens.append(cleaned)
    return tuple(tokens)


def _same_lexical_retokenization(expected_tokens: tuple[str, ...], returned: tuple[LocalTimedUnit, ...]) -> bool:
    """Return True only when returned tokens preserve the exact lexical stream without empty/punctuation tokens."""
    if not returned:
        return False
    returned_lexical = tuple(lexical_chars(item.text) for item in returned)
    if any(not tok for tok in returned_lexical):
        return False
    expected_lexical = tuple(lexical_chars(tok) for tok in expected_tokens)
    return "".join(returned_lexical) == "".join(expected_lexical)


def _select_japanese_separator_retry_text(
    expected_tokens: tuple[str, ...],
    initial_retry_text: str,
) -> tuple[str, str] | None:
    """Choose a non-lexical separator that makes Nagisa reproduce exact expected_tokens."""
    if any(not tok or _qwen_clean_token(tok) != tok for tok in expected_tokens):
        return None
    initial_tokens = _tokenize_japanese_for_aligner(initial_retry_text)
    if initial_tokens is None or initial_tokens == expected_tokens:
        return None
    for sep in _JAPANESE_RETRY_SEPARATORS:
        if any(_is_qwen_kept_char(ch) for ch in sep) or lexical_chars(sep):
            continue
        candidate = sep.join(expected_tokens)
        if candidate == initial_retry_text:
            continue
        if _tokenize_japanese_for_aligner(candidate) == expected_tokens:
            return candidate, sep
    return None


@dataclass(frozen=True, slots=True)
class _ContextWindow:
    context_step: int
    left_ctx_raw: tuple[RawTiming, ...]
    right_ctx_raw: tuple[RawTiming, ...]
    left_ctx_eff: tuple[EffectiveUnit, ...]
    right_ctx_eff: tuple[EffectiveUnit, ...]
    slice_start_sample: int
    slice_end_sample: int
    window_start_ms: int
    window_end_ms: int
    expected_tokens: tuple[str, ...]
    retry_text: str
    left_anchor_pos: int
    right_anchor_pos: int


@dataclass(frozen=True, slots=True)
class _CandidateGroup:
    span: RawSpan
    left_raw: RawTiming
    right_raw: RawTiming
    omitted: tuple[RawTiming, ...]
    left_eff_index: int
    right_eff_index: int
    left_eff: EffectiveUnit
    right_eff: EffectiveUnit
    slice_start_sample: int
    slice_end_sample: int
    expected_tokens: tuple[str, ...]
    retry_text: str
    run_base_attempt: bool = True
    context_windows: tuple[_ContextWindow, ...] = ()
    anchor_gap: bool = False


def _build_context_windows(
    span: RawSpan,
    left_raw_index: int,
    right_raw_index: int,
    left_eff_index: int,
    right_eff_index: int,
    omitted: tuple[RawTiming, ...],
    effective: tuple[EffectiveUnit, ...],
    raw_to_eff: dict[str, list[int]],
    rate: int,
    sample_count: int,
    policy: RecoveryPolicy,
) -> tuple[_ContextWindow, ...]:
    """Build bounded, deduplicated progressive same-span context windows around [L, omitted..., R]."""
    if policy.context_tokens <= 0 or span.window is None:
        return ()
    window = span.window
    units = span.units
    left_eff = effective[left_eff_index]
    right_eff = effective[right_eff_index]

    def _valid_neighbor(ri: int, expected_ei: int) -> tuple[RawTiming, EffectiveUnit] | None:
        if not (0 <= ri < len(units)) or not (0 <= expected_ei < len(effective)):
            return None
        ru = units[ri]
        if not _is_valid_positive_raw(ru):
            return None
        try:
            window.source_sample(round(ru.start_s * rate))
            window.source_sample(round(ru.end_s * rate))
        except ValueError:
            return None
        if raw_to_eff.get(ru.id) != [expected_ei]:
            return None
        eu = effective[expected_ei]
        if eu.raw_ids != (ru.id,):
            return None
        if not lexical_chars(ru.text) or lexical_chars(ru.text) != lexical_chars(eu.timing.text):
            return None
        if eu.timing.start_ms >= eu.timing.end_ms:
            return None
        return ru, eu

    left_ctx: list[tuple[RawTiming, EffectiveUnit]] = []
    right_ctx: list[tuple[RawTiming, EffectiveUnit]] = []
    cur_start_ms = left_eff.timing.start_ms
    cur_end_ms = right_eff.timing.end_ms
    l_done = False
    r_done = False
    windows: list[_ContextWindow] = []

    for step in range(1, policy.context_tokens + 1):
        grew = False
        if not l_done:
            cand_ri = left_raw_index - step
            cand_ei = left_eff_index - step
            pair = _valid_neighbor(cand_ri, cand_ei)
            if pair is None:
                l_done = True
            else:
                _ru, eu = pair
                new_start_ms = eu.timing.start_ms
                s_start = round(new_start_ms * rate / 1000)
                prev_ok = cand_ei == 0 or effective[cand_ei - 1].timing.start_ms <= new_start_ms
                if (
                    eu.timing.end_ms <= cur_start_ms
                    and prev_ok
                    and cur_end_ms - new_start_ms <= policy.max_window_ms
                    and 0 <= s_start
                    and window.input_range.start <= s_start
                ):
                    left_ctx.append(pair)
                    cur_start_ms = new_start_ms
                    grew = True
                else:
                    l_done = True

        if not r_done:
            cand_ri = right_raw_index + step
            cand_ei = right_eff_index + step
            pair = _valid_neighbor(cand_ri, cand_ei)
            if pair is None:
                r_done = True
            else:
                _ru, eu = pair
                new_end_ms = eu.timing.end_ms
                s_end = round(new_end_ms * rate / 1000)
                next_ok = cand_ei + 1 == len(effective) or eu.timing.start_ms <= effective[cand_ei + 1].timing.start_ms
                if (
                    eu.timing.start_ms >= cur_end_ms
                    and next_ok
                    and new_end_ms - cur_start_ms <= policy.max_window_ms
                    and s_end <= sample_count
                    and s_end <= window.input_range.end
                ):
                    right_ctx.append(pair)
                    cur_end_ms = new_end_ms
                    grew = True
                else:
                    r_done = True

        if not grew:
            break

        win_ms = cur_end_ms - cur_start_ms
        slice_start = round(cur_start_ms * rate / 1000)
        slice_end = round(cur_end_ms * rate / 1000)
        if not (
            policy.min_window_ms <= win_ms <= policy.max_window_ms
            and 0 <= slice_start < slice_end <= sample_count
            and window.input_range.start <= slice_start
            and slice_end <= window.input_range.end
        ):
            continue

        ordered_left = tuple(reversed(left_ctx))
        left_raws = tuple(ru for ru, _ in ordered_left)
        left_effs = tuple(eu for _, eu in ordered_left)
        right_raws = tuple(ru for ru, _ in right_ctx)
        right_effs = tuple(eu for _, eu in right_ctx)
        expected_tokens = (
            *(ru.text for ru in left_raws),
            units[left_raw_index].text,
            *(u.text for u in omitted),
            units[right_raw_index].text,
            *(ru.text for ru in right_raws),
        )
        windows.append(
            _ContextWindow(
                context_step=step,
                left_ctx_raw=left_raws,
                right_ctx_raw=right_raws,
                left_ctx_eff=left_effs,
                right_ctx_eff=right_effs,
                slice_start_sample=slice_start,
                slice_end_sample=slice_end,
                window_start_ms=cur_start_ms,
                window_end_ms=cur_end_ms,
                expected_tokens=expected_tokens,
                retry_text=_retry_text(expected_tokens, span.language),
                left_anchor_pos=len(left_raws),
                right_anchor_pos=len(left_raws) + 1 + len(omitted),
            )
        )

    return tuple(windows)


def _screen_groups(
    artifact: AcousticArtifact,
    policy: RecoveryPolicy,
    speech: tuple[tuple[int, int], ...] | None,
) -> tuple[list[_CandidateGroup], list[dict[str, Any]], int, int]:
    """Identify eligible contiguous zero-duration runs bracketed by same-span valid anchors."""
    rate = artifact.audio.timeline.sample_rate
    sample_count = artifact.audio.timeline.sample_count
    effective = artifact.effective_units

    raw_to_eff: dict[str, list[int]] = {}
    for idx, eu in enumerate(effective):
        for rid in eu.raw_ids:
            raw_to_eff.setdefault(rid, []).append(idx)

    eligible: list[_CandidateGroup] = []
    rejected_records: list[dict[str, Any]] = []
    total_zero_raw = 0
    total_groups = 0

    for span in artifact.raw_spans or ():
        units = span.units
        lexical_match = lexical_chars(span.text) == lexical_chars("".join(u.text for u in units))
        i = 0
        while i < len(units):
            unit = units[i]
            if unit.id in raw_to_eff or not _is_zero_duration_raw(unit):
                i += 1
                continue
            j = i
            while j < len(units) and units[j].id not in raw_to_eff and _is_zero_duration_raw(units[j]):
                j += 1
            omitted = units[i:j]
            total_zero_raw += len(omitted)
            total_groups += 1
            base_record: dict[str, Any] = {
                "span_id": span.id,
                "omitted_raw_ids": [u.id for u in omitted],
                "omitted_tokens": [u.text for u in omitted],
                "status": "rejected",
                "stage": "screening",
            }
            if span.coordinates != "model-input" or span.granularity != "word" or span.window is None:
                rejected_records.append({**base_record, "reason": "ineligible-span"})
                i = j
                continue
            window = span.window
            if i == 0 or j >= len(units):
                if not policy.edge_anchor_revision:
                    rejected_records.append({**base_record, "reason": "edge-no-bracket-anchors"})
                i = j
                continue

            left_raw = units[i - 1]
            right_raw = units[j]
            base_record["left_anchor_raw_id"] = left_raw.id
            base_record["right_anchor_raw_id"] = right_raw.id

            if not _is_valid_positive_raw(left_raw) or not _is_valid_positive_raw(right_raw):
                rejected_records.append({**base_record, "reason": "invalid-anchor-raw-timing"})
                i = j
                continue
            try:
                window.source_sample(round(left_raw.start_s * rate))
                window.source_sample(round(left_raw.end_s * rate))
                window.source_sample(round(right_raw.start_s * rate))
                window.source_sample(round(right_raw.end_s * rate))
            except ValueError:
                rejected_records.append({**base_record, "reason": "invalid-anchor-raw-timing"})
                i = j
                continue

            left_eff_indices = raw_to_eff.get(left_raw.id, [])
            right_eff_indices = raw_to_eff.get(right_raw.id, [])
            if len(left_eff_indices) != 1 or len(right_eff_indices) != 1:
                rejected_records.append({**base_record, "reason": "anchor-link-not-adjacent-one-to-one"})
                i = j
                continue
            left_idx, right_idx = left_eff_indices[0], right_eff_indices[0]
            left_eff, right_eff = effective[left_idx], effective[right_idx]
            base_record["left_anchor_effective_id"] = left_eff.id
            base_record["right_anchor_effective_id"] = right_eff.id
            if left_eff.raw_ids != (left_raw.id,) or right_eff.raw_ids != (right_raw.id,) or right_idx != left_idx + 1:
                rejected_records.append({**base_record, "reason": "anchor-link-not-adjacent-one-to-one"})
                i = j
                continue
            if not lexical_match or any(
                lexical_chars(raw.text) != lexical_chars(eff.timing.text)
                for raw, eff in ((left_raw, left_eff), (right_raw, right_eff))
            ):
                rejected_records.append({**base_record, "reason": "source-text-mismatch"})
                i = j
                continue

            left_start_ms, left_end_ms = left_eff.timing.start_ms, left_eff.timing.end_ms
            right_start_ms, right_end_ms = right_eff.timing.start_ms, right_eff.timing.end_ms
            base_record["window_ms"] = [left_start_ms, right_end_ms]
            base_record["free_gap_ms"] = [left_end_ms, right_start_ms]

            if (left_idx > 0 and effective[left_idx - 1].timing.start_ms > left_start_ms) or (
                right_idx + 1 < len(effective) and right_start_ms > effective[right_idx + 1].timing.start_ms
            ):
                rejected_records.append({**base_record, "reason": "preexisting-order-conflict"})
                i = j
                continue

            gap_ms = right_start_ms - left_end_ms
            if gap_ms < policy.min_token_ms * len(omitted):
                if policy.max_anchor_shift_ms == 0:
                    rejected_records.append({**base_record, "reason": "insufficient-gap"})
                    i = j
                    continue
                if gap_ms < 0:
                    rejected_records.append({**base_record, "reason": "preexisting-anchor-overlap"})
                    i = j
                    continue
                max_l_shrink = min(
                    policy.max_anchor_shift_ms, max(0, (left_end_ms - left_start_ms) - policy.min_token_ms)
                )
                max_r_shrink = min(
                    policy.max_anchor_shift_ms, max(0, (right_end_ms - right_start_ms) - policy.min_token_ms)
                )
                if gap_ms + max_l_shrink + max_r_shrink < policy.min_token_ms * len(omitted):
                    rejected_records.append({**base_record, "reason": "insufficient-gap"})
                    i = j
                    continue
                if any(
                    u.timing.end_ms > left_start_ms and u.timing.start_ms < right_end_ms
                    for idx, u in enumerate(effective)
                    if idx not in (left_idx, right_idx)
                ):
                    rejected_records.append({**base_record, "reason": "gap-overlaps-existing-effective-unit"})
                    i = j
                    continue
                if right_end_ms - left_start_ms > policy.max_window_ms:
                    rejected_records.append({**base_record, "reason": "window-out-of-bounds"})
                    i = j
                    continue
                try:
                    omitted_pts_ms = [
                        round(window.source_sample(round(u.start_s * rate)) * 1000 / rate) for u in omitted
                    ]
                except ValueError:
                    rejected_records.append({**base_record, "reason": "raw-timing-outside-model-input"})
                    i = j
                    continue
                if any(not (left_start_ms <= pt <= right_end_ms) for pt in omitted_pts_ms):
                    rejected_records.append({**base_record, "reason": "raw-point-outside-anchor-gap"})
                    i = j
                    continue
                slice_start = round(left_start_ms * rate / 1000)
                slice_end = round(right_end_ms * rate / 1000)
                if not (
                    0 <= slice_start < slice_end <= sample_count
                    and window.input_range.start <= slice_start
                    and slice_end <= window.input_range.end
                ):
                    rejected_records.append({**base_record, "reason": "window-outside-span-samples"})
                    i = j
                    continue
                expected_tokens = (left_raw.text, *(u.text for u in omitted), right_raw.text)
                if any(not lexical_chars(u.text) for u in omitted) or any(
                    not lexical_chars(tok) for tok in expected_tokens
                ):
                    rejected_records.append({**base_record, "reason": "no-lexical-gain"})
                    i = j
                    continue
                if not span.language or span.language not in QWEN_ALIGNMENT_LANGUAGES:
                    rejected_records.append({**base_record, "reason": "unsupported-span-language"})
                    i = j
                    continue
                if speech is None:
                    rejected_records.append({**base_record, "reason": "speech-evidence-unavailable"})
                    i = j
                    continue
                if _speech_overlap_ms(left_start_ms, right_end_ms, speech) <= 0:
                    rejected_records.append({**base_record, "reason": "speech-absent-in-window"})
                    i = j
                    continue
                context_windows = _build_context_windows(
                    span,
                    i - 1,
                    j,
                    left_idx,
                    right_idx,
                    omitted,
                    effective,
                    raw_to_eff,
                    rate,
                    sample_count,
                    policy,
                )
                usable_windows = tuple(
                    cw
                    for cw in context_windows
                    if gap_ms + (max_l_shrink if cw.left_ctx_eff else 0) + (max_r_shrink if cw.right_ctx_eff else 0)
                    >= policy.min_token_ms * len(omitted)
                )
                if not usable_windows:
                    rejected_records.append({**base_record, "reason": "no-external-context-anchors"})
                    i = j
                    continue
                eligible.append(
                    _CandidateGroup(
                        span=span,
                        left_raw=left_raw,
                        right_raw=right_raw,
                        omitted=omitted,
                        left_eff_index=left_idx,
                        right_eff_index=right_idx,
                        left_eff=left_eff,
                        right_eff=right_eff,
                        slice_start_sample=slice_start,
                        slice_end_sample=slice_end,
                        expected_tokens=expected_tokens,
                        retry_text=_retry_text(expected_tokens, span.language),
                        run_base_attempt=False,
                        context_windows=usable_windows,
                        anchor_gap=True,
                    )
                )
                i = j
                continue

            if any(
                u.timing.end_ms > left_end_ms and u.timing.start_ms < right_start_ms
                for idx, u in enumerate(effective)
                if idx not in (left_idx, right_idx)
            ):
                rejected_records.append({**base_record, "reason": "gap-overlaps-existing-effective-unit"})
                i = j
                continue

            window_ms = right_end_ms - left_start_ms
            base_window_ok = policy.min_window_ms <= window_ms <= policy.max_window_ms
            if not base_window_ok and (policy.context_tokens == 0 or window_ms > policy.max_window_ms):
                rejected_records.append({**base_record, "reason": "window-out-of-bounds"})
                i = j
                continue

            try:
                omitted_pts_ms = [round(window.source_sample(round(u.start_s * rate)) * 1000 / rate) for u in omitted]
            except ValueError:
                rejected_records.append({**base_record, "reason": "raw-timing-outside-model-input"})
                i = j
                continue

            if any(not (left_end_ms <= pt <= right_start_ms) for pt in omitted_pts_ms):
                rejected_records.append({**base_record, "reason": "raw-point-outside-anchor-gap"})
                i = j
                continue

            slice_start = round(left_start_ms * rate / 1000)
            slice_end = round(right_end_ms * rate / 1000)
            if not (
                0 <= slice_start < slice_end <= sample_count
                and window.input_range.start <= slice_start
                and slice_end <= window.input_range.end
            ):
                rejected_records.append({**base_record, "reason": "window-outside-span-samples"})
                i = j
                continue

            expected_tokens = (left_raw.text, *(u.text for u in omitted), right_raw.text)
            if any(not lexical_chars(u.text) for u in omitted) or any(
                not lexical_chars(tok) for tok in expected_tokens
            ):
                rejected_records.append({**base_record, "reason": "no-lexical-gain"})
                i = j
                continue

            if not span.language or span.language not in QWEN_ALIGNMENT_LANGUAGES:
                rejected_records.append({**base_record, "reason": "unsupported-span-language"})
                i = j
                continue

            if speech is not None and policy.require_speech_when_available:
                if _speech_overlap_ms(left_end_ms, right_start_ms, speech) <= 0:
                    rejected_records.append({**base_record, "reason": "speech-absent-in-gap"})
                    i = j
                    continue

            context_windows = _build_context_windows(
                span,
                i - 1,
                j,
                left_idx,
                right_idx,
                omitted,
                effective,
                raw_to_eff,
                rate,
                sample_count,
                policy,
            )
            if not base_window_ok and not context_windows:
                rejected_records.append({**base_record, "reason": "window-out-of-bounds"})
                i = j
                continue

            eligible.append(
                _CandidateGroup(
                    span=span,
                    left_raw=left_raw,
                    right_raw=right_raw,
                    omitted=omitted,
                    left_eff_index=left_idx,
                    right_eff_index=right_idx,
                    left_eff=left_eff,
                    right_eff=right_eff,
                    slice_start_sample=slice_start,
                    slice_end_sample=slice_end,
                    expected_tokens=expected_tokens,
                    retry_text=_retry_text(expected_tokens, span.language),
                    run_base_attempt=base_window_ok,
                    context_windows=context_windows,
                )
            )
            i = j

    return eligible, rejected_records, total_zero_raw, total_groups


@dataclass(frozen=True, slots=True)
class _EdgeContextWindow:
    context_step: int
    side: Literal["head", "tail"]
    cross_ctx_raw: tuple[RawTiming, ...]
    cross_ctx_eff: tuple[EffectiveUnit, ...]
    owning_extra_raw: tuple[RawTiming, ...]
    owning_extra_eff: tuple[EffectiveUnit, ...]
    slice_start_sample: int
    slice_end_sample: int
    window_start_ms: int
    window_end_ms: int
    expected_tokens: tuple[str, ...]
    retry_text: str
    omitted_start_pos: int
    omitted_end_pos: int
    owning_imm_pos: int
    cross_imm_pos: int
    immutable_anchors: tuple[tuple[int, EffectiveUnit, str], ...]


@dataclass(frozen=True, slots=True)
class _EdgeCandidateGroup:
    span: RawSpan
    adjoining_span: RawSpan
    side: Literal["head", "tail"]
    omitted: tuple[RawTiming, ...]
    owning_imm_raw: RawTiming
    owning_imm_eff_index: int
    owning_imm_eff: EffectiveUnit
    cross_imm_raw: RawTiming
    cross_imm_eff_index: int
    cross_imm_eff: EffectiveUnit
    insert_after_eff_index: int
    core_start_ms: int
    core_end_ms: int
    free_edge_ms: tuple[int, int]
    revised_envelope_ms: tuple[int, int]
    context_windows: tuple[_EdgeContextWindow, ...]


@dataclass(slots=True)
class _PendingEdgeAnchor:
    cand: _EdgeCandidateGroup
    cw: _EdgeContextWindow
    retry_text: str
    revision: _AnchorRevisionSpec
    revised_eff_ids: frozenset[str]
    referenced_eff_ids: frozenset[str]
    new_units: list[EffectiveUnit]
    recovered_audit: list[dict[str, Any]]
    revised_anchor_audit: dict[str, Any]
    record: dict[str, Any]


def _valid_span_anchor(
    span: RawSpan,
    raw_index: int,
    expected_eff_index: int | None,
    effective: tuple[EffectiveUnit, ...],
    raw_to_eff: dict[str, list[int]],
    rate: int,
) -> tuple[RawTiming, int, EffectiveUnit] | None:
    if span.window is None or not (0 <= raw_index < len(span.units)):
        return None
    ru = span.units[raw_index]
    if not _is_valid_positive_raw(ru):
        return None
    try:
        span.window.source_sample(round(ru.start_s * rate))
        span.window.source_sample(round(ru.end_s * rate))
    except ValueError:
        return None
    eff_indices = raw_to_eff.get(ru.id, [])
    if len(eff_indices) != 1:
        return None
    ei = eff_indices[0]
    if expected_eff_index is not None and ei != expected_eff_index:
        return None
    eu = effective[ei]
    if eu.raw_ids != (ru.id,):
        return None
    if not lexical_chars(ru.text) or lexical_chars(ru.text) != lexical_chars(eu.timing.text):
        return None
    if eu.timing.start_ms >= eu.timing.end_ms:
        return None
    return ru, ei, eu


def _build_edge_context_windows(
    span: RawSpan,
    adj_span: RawSpan,
    side: Literal["head", "tail"],
    omitted: tuple[RawTiming, ...],
    owning_imm_ri: int,
    owning_imm_ei: int,
    cross_imm_ri: int,
    cross_imm_ei: int,
    effective: tuple[EffectiveUnit, ...],
    raw_to_eff: dict[str, list[int]],
    rate: int,
    sample_count: int,
    policy: RecoveryPolicy,
) -> tuple[tuple[_EdgeContextWindow, ...], bool]:
    """Build progressive cross-core edge windows requiring >=1 extra inward owning anchor."""
    assert span.window is not None and adj_span.window is not None
    own_imm_ru = span.units[owning_imm_ri]
    own_imm_eu = effective[owning_imm_ei]
    cross_imm_ru = adj_span.units[cross_imm_ri]
    cross_imm_eu = effective[cross_imm_ei]

    # Collect contiguous extra inward owning anchors and extra cross-span anchors up to policy.context_tokens.
    owning_extra: list[tuple[RawTiming, int, EffectiveUnit]] = []
    cross_extra: list[tuple[RawTiming, int, EffectiveUnit]] = []
    own_done = False
    cross_done = False

    if side == "head":
        cur_start_ms = cross_imm_eu.timing.start_ms
        cur_end_ms = own_imm_eu.timing.end_ms
        left_window_min_sample = adj_span.window.input_range.start
        right_window_max_sample = span.window.input_range.end
    else:
        cur_start_ms = own_imm_eu.timing.start_ms
        cur_end_ms = cross_imm_eu.timing.end_ms
        left_window_min_sample = span.window.input_range.start
        right_window_max_sample = adj_span.window.input_range.end

    windows: list[_EdgeContextWindow] = []
    has_any_inward = False

    for step in range(1, policy.context_tokens + 1):
        grew = False
        if not own_done:
            if side == "head":
                cand_ri = owning_imm_ri + step
                cand_ei = owning_imm_ei + step
                triple = _valid_span_anchor(span, cand_ri, cand_ei, effective, raw_to_eff, rate)
                if triple is None:
                    own_done = True
                else:
                    _ru, ei, eu = triple
                    new_end_ms = eu.timing.end_ms
                    s_end = round(new_end_ms * rate / 1000)
                    next_ok = ei + 1 == len(effective) or eu.timing.start_ms <= effective[ei + 1].timing.start_ms
                    if (
                        eu.timing.start_ms >= cur_end_ms
                        and next_ok
                        and new_end_ms - cur_start_ms <= policy.max_window_ms
                        and s_end <= sample_count
                        and s_end <= right_window_max_sample
                    ):
                        owning_extra.append(triple)
                        cur_end_ms = new_end_ms
                        has_any_inward = True
                        grew = True
                    else:
                        own_done = True
            else:
                cand_ri = owning_imm_ri - step
                cand_ei = owning_imm_ei - step
                triple = _valid_span_anchor(span, cand_ri, cand_ei, effective, raw_to_eff, rate)
                if triple is None:
                    own_done = True
                else:
                    _ru, ei, eu = triple
                    new_start_ms = eu.timing.start_ms
                    s_start = round(new_start_ms * rate / 1000)
                    prev_ok = ei == 0 or effective[ei - 1].timing.start_ms <= new_start_ms
                    if (
                        eu.timing.end_ms <= cur_start_ms
                        and prev_ok
                        and cur_end_ms - new_start_ms <= policy.max_window_ms
                        and 0 <= s_start
                        and left_window_min_sample <= s_start
                    ):
                        owning_extra.append(triple)
                        cur_start_ms = new_start_ms
                        has_any_inward = True
                        grew = True
                    else:
                        own_done = True

        if not cross_done:
            if side == "head":
                cand_ri = cross_imm_ri - step
                cand_ei = cross_imm_ei - step
                triple = _valid_span_anchor(adj_span, cand_ri, cand_ei, effective, raw_to_eff, rate)
                if triple is None:
                    cross_done = True
                else:
                    _ru, ei, eu = triple
                    new_start_ms = eu.timing.start_ms
                    s_start = round(new_start_ms * rate / 1000)
                    prev_ok = ei == 0 or effective[ei - 1].timing.start_ms <= new_start_ms
                    if (
                        eu.timing.end_ms <= cur_start_ms
                        and prev_ok
                        and cur_end_ms - new_start_ms <= policy.max_window_ms
                        and 0 <= s_start
                        and left_window_min_sample <= s_start
                    ):
                        cross_extra.append(triple)
                        cur_start_ms = new_start_ms
                        grew = True
                    else:
                        cross_done = True
            else:
                cand_ri = cross_imm_ri + step
                cand_ei = cross_imm_ei + step
                triple = _valid_span_anchor(adj_span, cand_ri, cand_ei, effective, raw_to_eff, rate)
                if triple is None:
                    cross_done = True
                else:
                    _ru, ei, eu = triple
                    new_end_ms = eu.timing.end_ms
                    s_end = round(new_end_ms * rate / 1000)
                    next_ok = ei + 1 == len(effective) or eu.timing.start_ms <= effective[ei + 1].timing.start_ms
                    if (
                        eu.timing.start_ms >= cur_end_ms
                        and next_ok
                        and new_end_ms - cur_start_ms <= policy.max_window_ms
                        and s_end <= sample_count
                        and s_end <= right_window_max_sample
                    ):
                        cross_extra.append(triple)
                        cur_end_ms = new_end_ms
                        grew = True
                    else:
                        cross_done = True

        if not grew:
            break
        if not owning_extra:
            continue

        win_ms = cur_end_ms - cur_start_ms
        slice_start = round(cur_start_ms * rate / 1000)
        slice_end = round(cur_end_ms * rate / 1000)
        if not (
            policy.min_window_ms <= win_ms <= policy.max_window_ms
            and 0 <= slice_start < slice_end <= sample_count
            and left_window_min_sample <= slice_start
            and slice_end <= right_window_max_sample
        ):
            continue

        if side == "head":
            ordered_cross = tuple(reversed(cross_extra)) + ((cross_imm_ru, cross_imm_ei, cross_imm_eu),)
            ordered_own_extra = tuple(owning_extra)
            cross_raws = tuple(ru for ru, _, _ in ordered_cross)
            cross_effs = tuple(eu for _, _, eu in ordered_cross)
            own_extra_raws = tuple(ru for ru, _, _ in ordered_own_extra)
            own_extra_effs = tuple(eu for _, _, eu in ordered_own_extra)
            expected_tokens = (
                *(ru.text for ru in cross_raws),
                *(u.text for u in omitted),
                own_imm_ru.text,
                *(ru.text for ru in own_extra_raws),
            )
            cross_imm_pos = len(cross_raws) - 1
            omitted_start_pos = len(cross_raws)
            omitted_end_pos = omitted_start_pos + len(omitted)
            owning_imm_pos = omitted_end_pos
            immutable_anchors = tuple((idx, eu, "cross-span") for idx, eu in enumerate(cross_effs)) + tuple(
                (owning_imm_pos + 1 + idx, eu, "owning-extra") for idx, eu in enumerate(own_extra_effs)
            )
        else:
            ordered_own_extra = tuple(reversed(owning_extra))
            ordered_cross = ((cross_imm_ru, cross_imm_ei, cross_imm_eu),) + tuple(cross_extra)
            own_extra_raws = tuple(ru for ru, _, _ in ordered_own_extra)
            own_extra_effs = tuple(eu for _, _, eu in ordered_own_extra)
            cross_raws = tuple(ru for ru, _, _ in ordered_cross)
            cross_effs = tuple(eu for _, _, eu in ordered_cross)
            expected_tokens = (
                *(ru.text for ru in own_extra_raws),
                own_imm_ru.text,
                *(u.text for u in omitted),
                *(ru.text for ru in cross_raws),
            )
            owning_imm_pos = len(own_extra_raws)
            omitted_start_pos = owning_imm_pos + 1
            omitted_end_pos = omitted_start_pos + len(omitted)
            cross_imm_pos = omitted_end_pos
            immutable_anchors = tuple((idx, eu, "owning-extra") for idx, eu in enumerate(own_extra_effs)) + tuple(
                (cross_imm_pos + idx, eu, "cross-span") for idx, eu in enumerate(cross_effs)
            )

        windows.append(
            _EdgeContextWindow(
                context_step=step,
                side=side,
                cross_ctx_raw=cross_raws,
                cross_ctx_eff=cross_effs,
                owning_extra_raw=own_extra_raws,
                owning_extra_eff=own_extra_effs,
                slice_start_sample=slice_start,
                slice_end_sample=slice_end,
                window_start_ms=cur_start_ms,
                window_end_ms=cur_end_ms,
                expected_tokens=expected_tokens,
                retry_text=_retry_text(expected_tokens, span.language),
                omitted_start_pos=omitted_start_pos,
                omitted_end_pos=omitted_end_pos,
                owning_imm_pos=owning_imm_pos,
                cross_imm_pos=cross_imm_pos,
                immutable_anchors=immutable_anchors,
            )
        )

    return tuple(windows), has_any_inward


def _screen_edge_groups(
    artifact: AcousticArtifact,
    policy: RecoveryPolicy,
    speech: tuple[tuple[int, int], ...] | None,
) -> tuple[list[_EdgeCandidateGroup], list[dict[str, Any]]]:
    """Identify eligible span-edge zero-duration runs for opt-in owning-span anchor revision."""
    if not policy.edge_anchor_revision:
        return [], []
    rate = artifact.audio.timeline.sample_rate
    sample_count = artifact.audio.timeline.sample_count
    effective = artifact.effective_units
    spans = artifact.raw_spans or ()

    raw_to_eff: dict[str, list[int]] = {}
    for idx, eu in enumerate(effective):
        for rid in eu.raw_ids:
            raw_to_eff.setdefault(rid, []).append(idx)

    eligible: list[_EdgeCandidateGroup] = []
    rejected_records: list[dict[str, Any]] = []

    for s_idx, span in enumerate(spans):
        if span.coordinates != "model-input" or span.granularity != "word" or span.window is None:
            continue
        units = span.units
        window = span.window
        owning_lexical_match = lexical_chars(span.text) == lexical_chars("".join(u.text for u in units))
        core_start_ms = round(window.core.start * 1000 / rate)
        core_end_ms = round(window.core.end * 1000 / rate)

        i = 0
        while i < len(units):
            unit = units[i]
            if unit.id in raw_to_eff or not _is_zero_duration_raw(unit):
                i += 1
                continue
            j = i
            while j < len(units) and units[j].id not in raw_to_eff and _is_zero_duration_raw(units[j]):
                j += 1
            if i > 0 and j < len(units):
                i = j
                continue

            omitted = units[i:j]
            side: Literal["head", "tail"] = "head" if i == 0 else "tail"
            base_record: dict[str, Any] = {
                "span_id": span.id,
                "edge_side": side,
                "attempt_mode": "edge-anchor",
                "omitted_raw_ids": [u.id for u in omitted],
                "omitted_tokens": [u.text for u in omitted],
                "owning_core_ms": [core_start_ms, core_end_ms],
                "status": "rejected",
                "stage": "screening",
            }
            if i == 0 and j == len(units):
                rejected_records.append({**base_record, "reason": "no-immediate-owning-anchor"})
                i = j
                continue

            adj_idx = s_idx - 1 if side == "head" else s_idx + 1
            if not (0 <= adj_idx < len(spans)):
                rejected_records.append({**base_record, "reason": "media-edge-no-adjoining-span"})
                i = j
                continue
            adj_span = spans[adj_idx]
            base_record["adjoining_span_id"] = adj_span.id
            if (
                adj_span.coordinates != "model-input"
                or adj_span.granularity != "word"
                or adj_span.window is None
                or not adj_span.units
            ):
                rejected_records.append({**base_record, "reason": "ineligible-adjoining-span"})
                i = j
                continue
            cores_contiguous = (
                adj_span.window.core.end == window.core.start
                if side == "head"
                else window.core.end == adj_span.window.core.start
            )
            if not cores_contiguous:
                rejected_records.append({**base_record, "reason": "non-contiguous-adjoining-span"})
                i = j
                continue
            if not span.language or span.language not in QWEN_ALIGNMENT_LANGUAGES or adj_span.language != span.language:
                rejected_records.append({**base_record, "reason": "unsupported-span-language"})
                i = j
                continue
            adj_lexical_match = lexical_chars(adj_span.text) == lexical_chars("".join(u.text for u in adj_span.units))
            if not owning_lexical_match or not adj_lexical_match:
                rejected_records.append({**base_record, "reason": "source-text-mismatch"})
                i = j
                continue
            if any(not lexical_chars(u.text) for u in omitted):
                rejected_records.append({**base_record, "reason": "no-lexical-gain"})
                i = j
                continue

            own_imm_ri = j if side == "head" else i - 1
            cross_imm_ri = len(adj_span.units) - 1 if side == "head" else 0
            own_triple = _valid_span_anchor(span, own_imm_ri, None, effective, raw_to_eff, rate)
            if own_triple is None:
                rejected_records.append({**base_record, "reason": "invalid-owning-anchor"})
                i = j
                continue
            own_imm_ru, own_imm_ei, own_imm_eu = own_triple
            base_record["owning_anchor_raw_id"] = own_imm_ru.id
            base_record["owning_anchor_effective_id"] = own_imm_eu.id

            expected_cross_ei = own_imm_ei - 1 if side == "head" else own_imm_ei + 1
            cross_triple = _valid_span_anchor(adj_span, cross_imm_ri, expected_cross_ei, effective, raw_to_eff, rate)
            if cross_triple is None:
                rejected_records.append({**base_record, "reason": "no-contiguous-cross-span-anchor"})
                i = j
                continue
            cross_imm_ru, cross_imm_ei, cross_imm_eu = cross_triple
            base_record["cross_anchor_raw_id"] = cross_imm_ru.id
            base_record["cross_anchor_effective_id"] = cross_imm_eu.id

            left_idx = cross_imm_ei if side == "head" else own_imm_ei
            right_idx = own_imm_ei if side == "head" else cross_imm_ei
            left_eu, right_eu = effective[left_idx], effective[right_idx]
            if (
                left_eu.timing.end_ms > right_eu.timing.start_ms
                or (left_idx > 0 and effective[left_idx - 1].timing.start_ms > left_eu.timing.start_ms)
                or (
                    right_idx + 1 < len(effective)
                    and right_eu.timing.start_ms > effective[right_idx + 1].timing.start_ms
                )
            ):
                rejected_records.append({**base_record, "reason": "preexisting-order-conflict"})
                i = j
                continue

            own_s, own_e = own_imm_eu.timing.start_ms, own_imm_eu.timing.end_ms
            max_shrink = min(policy.max_anchor_shift_ms, max(0, (own_e - own_s) - policy.min_token_ms))
            if side == "head":
                free_edge = (core_start_ms, own_s)
                rev_env = (core_start_ms, own_s + max_shrink)
                env_full = (core_start_ms, own_e)
            else:
                free_edge = (own_e, core_end_ms)
                rev_env = (own_e - max_shrink, core_end_ms)
                env_full = (own_s, core_end_ms)
            base_record["free_edge_ms"] = [free_edge[0], free_edge[1]]
            base_record["revised_envelope_ms"] = [rev_env[0], rev_env[1]]

            if max_shrink <= 0 or rev_env[1] - rev_env[0] < policy.min_token_ms * len(omitted):
                rejected_records.append({**base_record, "reason": "insufficient-edge-gap"})
                i = j
                continue

            try:
                omitted_pts_ms = [round(window.source_sample(round(u.start_s * rate)) * 1000 / rate) for u in omitted]
            except ValueError:
                rejected_records.append({**base_record, "reason": "raw-timing-outside-model-input"})
                i = j
                continue
            if any(not (env_full[0] <= pt <= env_full[1]) for pt in omitted_pts_ms):
                rejected_records.append({**base_record, "reason": "raw-point-outside-edge-envelope"})
                i = j
                continue

            if any(
                u.timing.end_ms > env_full[0] and u.timing.start_ms < env_full[1]
                for idx, u in enumerate(effective)
                if idx != own_imm_ei
            ):
                rejected_records.append({**base_record, "reason": "edge-overlaps-existing-effective-unit"})
                i = j
                continue

            if speech is None:
                rejected_records.append({**base_record, "reason": "speech-evidence-unavailable"})
                i = j
                continue
            if _speech_overlap_ms(own_s, own_e, speech) <= 0:
                rejected_records.append({**base_record, "reason": "speech-absent-in-edge-envelope"})
                i = j
                continue
            if side == "head":
                req_end = rev_env[1] - (len(omitted) - 1) * policy.min_token_ms
                speech_feasible = req_end > rev_env[0] and _speech_overlap_ms(rev_env[0], req_end, speech) > 0
            else:
                req_start = rev_env[0] + (len(omitted) - 1) * policy.min_token_ms
                speech_feasible = req_start < rev_env[1] and _speech_overlap_ms(req_start, rev_env[1], speech) > 0
            if not speech_feasible:
                rejected_records.append({**base_record, "reason": "speech-absent-in-edge-envelope"})
                i = j
                continue

            context_windows, has_any_inward = _build_edge_context_windows(
                span,
                adj_span,
                side,
                omitted,
                own_imm_ri,
                own_imm_ei,
                cross_imm_ri,
                cross_imm_ei,
                effective,
                raw_to_eff,
                rate,
                sample_count,
                policy,
            )
            if not has_any_inward:
                rejected_records.append({**base_record, "reason": "no-extra-inward-owning-anchor"})
                i = j
                continue
            if not context_windows:
                rejected_records.append({**base_record, "reason": "window-out-of-bounds"})
                i = j
                continue

            eligible.append(
                _EdgeCandidateGroup(
                    span=span,
                    adjoining_span=adj_span,
                    side=side,
                    omitted=omitted,
                    owning_imm_raw=own_imm_ru,
                    owning_imm_eff_index=own_imm_ei,
                    owning_imm_eff=own_imm_eu,
                    cross_imm_raw=cross_imm_ru,
                    cross_imm_eff_index=cross_imm_ei,
                    cross_imm_eff=cross_imm_eu,
                    insert_after_eff_index=left_idx,
                    core_start_ms=core_start_ms,
                    core_end_ms=core_end_ms,
                    free_edge_ms=free_edge,
                    revised_envelope_ms=rev_env,
                    context_windows=context_windows,
                )
            )
            i = j

    return eligible, rejected_records


def _evaluate_edge_anchor_window(
    cand: _EdgeCandidateGroup,
    cw: _EdgeContextWindow,
    returned: tuple[LocalTimedUnit, ...],
    offset_s: float,
    policy: RecoveryPolicy,
    speech: tuple[tuple[int, int], ...] | None,
    effective: tuple[EffectiveUnit, ...],
    prior_inserted: tuple[EffectiveUnit, ...],
) -> tuple[str | None, _AnchorRevisionSpec | None]:
    expected_tokens = cw.expected_tokens
    if len(returned) != len(expected_tokens):
        return "token-sequence-mismatch", None
    if tuple(item.text for item in returned) != expected_tokens:
        return "token-sequence-mismatch", None
    if tuple(lexical_chars(item.text) for item in returned) != tuple(lexical_chars(t) for t in expected_tokens):
        return "token-sequence-mismatch", None

    intervals: list[tuple[int, int]] = []
    for item in returned:
        if (
            item.start_s is None
            or item.end_s is None
            or not isfinite(item.start_s)
            or not isfinite(item.end_s)
            or item.start_s < 0.0
            or item.end_s <= item.start_s
        ):
            return "invalid-or-out-of-window-interval", None
        start_ms = round((offset_s + item.start_s) * 1000)
        end_ms = round((offset_s + item.end_s) * 1000)
        if not (cw.window_start_ms <= start_ms < end_ms <= cw.window_end_ms):
            return "invalid-or-out-of-window-interval", None
        intervals.append((start_ms, end_ms))

    for prev, curr in zip(intervals, intervals[1:]):
        if prev[1] > curr[0]:
            return "non-monotonic-or-overlapping-returned-intervals", None

    tol = policy.anchor_tolerance_ms
    for pos, eff, role in cw.immutable_anchors:
        pred = intervals[pos]
        if abs(pred[0] - eff.timing.start_ms) > tol or abs(pred[1] - eff.timing.end_ms) > tol:
            if role == "cross-span":
                return "cross-anchor-drift-over-tolerance", None
            return "context-anchor-drift-over-tolerance", None

    if speech is None:
        return "speech-evidence-unavailable", None

    own_orig_s, own_orig_e = cand.owning_imm_eff.timing.start_ms, cand.owning_imm_eff.timing.end_ms
    cross_orig_s, cross_orig_e = cand.cross_imm_eff.timing.start_ms, cand.cross_imm_eff.timing.end_ms
    omitted_intervals = intervals[cw.omitted_start_pos : cw.omitted_end_pos]
    for start_ms, end_ms in omitted_intervals:
        if end_ms - start_ms < policy.min_token_ms:
            return "recovered-token-too-short", None
        if not (cand.core_start_ms <= start_ms < end_ms <= cand.core_end_ms):
            return "recovered-token-outside-owning-core", None
        if cand.side == "head" and start_ms < cross_orig_e:
            return "recovered-token-overlaps-cross-anchor", None
        if cand.side == "tail" and end_ms > cross_orig_s:
            return "recovered-token-overlaps-cross-anchor", None
        if any(
            idx != cand.owning_imm_eff_index and eu.timing.start_ms < end_ms and start_ms < eu.timing.end_ms
            for idx, eu in enumerate(effective)
        ) or any(eu.timing.start_ms < end_ms and start_ms < eu.timing.end_ms for eu in prior_inserted):
            return "recovered-token-overlaps-existing-unit", None
        if _speech_overlap_ms(start_ms, end_ms, speech) <= 0:
            return "recovered-token-speech-absent", None

    pred_own = intervals[cw.owning_imm_pos]
    if cand.side == "head":
        if omitted_intervals[-1][1] <= own_orig_s:
            return "anchor-revision-not-implicated", None
        if not cw.owning_extra_eff:
            return "revised-anchor-lacks-external-context", None
        if not (own_orig_s < pred_own[0] < pred_own[1] <= own_orig_e):
            return "anchor-revision-out-of-bounds", None
        if abs(pred_own[1] - own_orig_e) > tol:
            return "anchor-outer-boundary-drift-over-tolerance", None
        role = "right"
    else:
        if omitted_intervals[0][0] >= own_orig_e:
            return "anchor-revision-not-implicated", None
        if not cw.owning_extra_eff:
            return "revised-anchor-lacks-external-context", None
        if not (own_orig_s <= pred_own[0] < pred_own[1] < own_orig_e):
            return "anchor-revision-out-of-bounds", None
        if abs(pred_own[0] - own_orig_s) > tol:
            return "anchor-outer-boundary-drift-over-tolerance", None
        role = "left"

    if (
        abs(pred_own[0] - own_orig_s) > policy.max_anchor_shift_ms
        or abs(pred_own[1] - own_orig_e) > policy.max_anchor_shift_ms
    ):
        return "anchor-shift-over-limit", None
    if pred_own[1] - pred_own[0] < policy.min_token_ms:
        return "revised-anchor-too-short", None
    if _speech_overlap_ms(pred_own[0], pred_own[1], speech) <= 0:
        return "revised-anchor-speech-absent", None

    item_own = returned[cw.owning_imm_pos]
    assert item_own.start_s is not None and item_own.end_s is not None
    return None, _AnchorRevisionSpec(
        role=role,
        eff_index=cand.owning_imm_eff_index,
        eff_unit=cand.owning_imm_eff,
        raw_unit=cand.owning_imm_raw,
        new_start_ms=pred_own[0],
        new_end_ms=pred_own[1],
        local_start_s=item_own.start_s,
        local_end_s=item_own.end_s,
    )


def _audit_returned_timestamps(returned: tuple[LocalTimedUnit, ...]) -> list[dict[str, Any]]:
    return [
        {"text": item.text, "start_s": raw_number(item.start_s), "end_s": raw_number(item.end_s)} for item in returned
    ]


def _align_with_separator_retry(
    local_wave: ndarray,
    rate: int,
    language: str,
    expected_tokens: tuple[str, ...],
    initial_retry_text: str,
    aligner: AlignerFn,
    verify_fn: Callable[[tuple[LocalTimedUnit, ...]], str | None],
) -> tuple[str, tuple[LocalTimedUnit, ...], str | None, dict[str, Any] | None]:
    retry_text = initial_retry_text
    returned = aligner(local_wave, rate, retry_text, language)
    reason = verify_fn(returned)
    tokenization_retry: dict[str, Any] | None = None

    if (
        reason == "token-sequence-mismatch"
        and language.lower() == "japanese"
        and _same_lexical_retokenization(expected_tokens, returned)
    ):
        selected = _select_japanese_separator_retry_text(expected_tokens, retry_text)
        if selected is not None:
            alt_text, separator = selected
            initial_returned_audit = _audit_returned_timestamps(returned)
            retry_text = alt_text
            returned = aligner(local_wave, rate, retry_text, language)
            reason = verify_fn(returned)
            tokenization_retry = {
                "initial_retry_text": initial_retry_text,
                "initial_returned_local_timestamps": initial_returned_audit,
                "separator": separator,
            }
    return retry_text, returned, reason, tokenization_retry


@dataclass(slots=True)
class _AnchorRevisionSpec:
    role: str
    eff_index: int
    eff_unit: EffectiveUnit
    raw_unit: RawTiming
    new_start_ms: int
    new_end_ms: int
    local_start_s: float
    local_end_s: float


@dataclass(slots=True)
class _PendingAnchorGap:
    cand: _CandidateGroup
    cw: _ContextWindow
    retry_text: str
    revisions: tuple[_AnchorRevisionSpec, ...]
    revised_eff_ids: frozenset[str]
    referenced_eff_ids: frozenset[str]
    new_units: list[EffectiveUnit]
    recovered_audit: list[dict[str, Any]]
    revised_anchors_audit: list[dict[str, Any]]
    record: dict[str, Any]


def recover_artifact(
    artifact: AcousticArtifact,
    waveform: ndarray,
    aligner: AlignerFn,
    *,
    policy: RecoveryPolicy = RecoveryPolicy(),
    runtime_metadata: dict[str, Any] | None = None,
    speech_intervals_ms: tuple[tuple[int, int], ...] | None = None,
) -> AcousticArtifact:
    """Run targeted ForcedAligner recovery on eligible bracketed zero-duration raw units."""
    if artifact.raw_spans is None:
        raise ValueError("recovery requires raw timing evidence")
    if artifact.to_transcript().metadata.get("recovery") is not None:
        raise ValueError("already recovered; replay from an unrecovered acoustic artifact")
    manifest = artifact.to_dict()["manifest"]
    if (manifest.get("engine") is not None and manifest.get("engine") != "qwen3-asr") or not artifact.engine.startswith(
        "qwen3-asr"
    ):
        raise ValueError("targeted ForcedAligner recovery supports only Qwen3-ASR artifacts")

    timeline = artifact.audio.timeline
    rate = timeline.sample_rate
    if getattr(waveform, "ndim", None) != 1 or len(waveform) != timeline.sample_count:
        raise ValueError("recovery waveform does not match acoustic artifact sample count")

    if speech_intervals_ms is not None:
        speech = _normalize_speech_intervals(speech_intervals_ms)
        speech_source = "explicit" if speech is not None else None
    else:
        speech = _extract_speech_intervals(artifact)
        speech_source = "artifact.metadata.refinement.speech_intervals_ms" if speech is not None else None

    eligible, rejected_records, total_zero_raw, total_groups = _screen_groups(artifact, policy, speech)
    edge_eligible, edge_rejected = _screen_edge_groups(artifact, policy, speech)
    standard_eligible = [cand for cand in eligible if not cand.anchor_gap]
    anchor_gap_eligible = [cand for cand in eligible if cand.anchor_gap]

    insertions: dict[int, list[EffectiveUnit]] = {}
    anchor_revisions: dict[int, tuple[int, int]] = {}
    revised_anchor_eff_ids: set[str] = set()
    top_level_revised_anchors: list[tuple[int, dict[str, Any]]] = []
    audit_groups: list[dict[str, Any]] = list(rejected_records) + list(edge_rejected)
    accepted_raw_ids: list[str] = []
    r5_referenced_eff_ids: set[str] = set()
    r6_referenced_eff_ids: set[str] = set()

    attempted_raw_units = 0
    accepted_groups = 0
    rejected_after_align = 0
    rejected_after_align_raw = 0
    tokenization_retry_groups = 0
    context_retry_groups = 0
    context_retry_attempts = 0
    context_accepted_groups = 0
    context_accepted_raw_units = 0
    anchor_gap_attempted_groups = 0
    anchor_gap_accepted_groups = 0
    anchor_gap_accepted_raw_units = 0
    anchor_gap_rejected_groups = 0
    anchor_gap_conflict_rejected_groups = 0
    edge_anchor_attempted_groups = 0
    edge_anchor_accepted_groups = 0
    edge_anchor_accepted_raw_units = 0
    edge_anchor_rejected_groups = 0
    edge_anchor_conflict_rejected_groups = 0

    # Phase 1: Standard Round 5 recovery path (unchanged; runs first and protects its anchors).
    for cand in standard_eligible:
        attempted_raw_units += len(cand.omitted)
        left_start_ms, left_end_ms = cand.left_eff.timing.start_ms, cand.left_eff.timing.end_ms
        right_start_ms, right_end_ms = cand.right_eff.timing.start_ms, cand.right_eff.timing.end_ms
        group_had_tok_retry = False

        base_attempt_audit: dict[str, Any] | None = None
        winning_slice_start = cand.slice_start_sample
        winning_slice_end = cand.slice_end_sample
        winning_window_ms = [left_start_ms, right_end_ms]
        winning_retry_text = cand.retry_text
        winning_expected_tokens = cand.expected_tokens
        winning_returned: tuple[LocalTimedUnit, ...] = ()
        winning_tok_retry: dict[str, Any] | None = None
        winning_omitted_slice: tuple[LocalTimedUnit, ...] = ()
        winning_ctx_window: _ContextWindow | None = None
        final_reason: str | None = None
        accepted_via_context = False

        if cand.run_base_attempt:
            local_wave = waveform[cand.slice_start_sample : cand.slice_end_sample]
            offset_s = cand.slice_start_sample / rate
            retry_text, returned, reason, tokenization_retry = _align_with_separator_retry(
                local_wave,
                rate,
                cand.span.language,
                cand.expected_tokens,
                cand.retry_text,
                aligner,
                lambda ret, _off=offset_s: _verify_candidate_alignment(cand, ret, _off, policy, speech),
            )
            if tokenization_retry is not None:
                group_had_tok_retry = True
            winning_retry_text = retry_text
            winning_returned = returned
            winning_tok_retry = tokenization_retry
            final_reason = reason
            if reason is None:
                winning_omitted_slice = returned[1:-1]
            else:
                base_attempt_audit = {
                    "input_sample_range": [cand.slice_start_sample, cand.slice_end_sample],
                    "window_ms": [left_start_ms, right_end_ms],
                    "retry_text": retry_text,
                    "expected_tokens": list(cand.expected_tokens),
                    "returned_local_timestamps": _audit_returned_timestamps(returned),
                    "reason": reason,
                }
                if tokenization_retry is not None:
                    base_attempt_audit["tokenization_retry"] = tokenization_retry

        context_retries_audit: list[dict[str, Any]] = []
        if (not cand.run_base_attempt or final_reason is not None) and cand.context_windows:
            context_retry_groups += 1
            last_ctx: (
                tuple[_ContextWindow, str, tuple[LocalTimedUnit, ...], str | None, dict[str, Any] | None] | None
            ) = None
            for cw in cand.context_windows:
                context_retry_attempts += 1
                ctx_wave = waveform[cw.slice_start_sample : cw.slice_end_sample]
                ctx_offset_s = cw.slice_start_sample / rate
                outer_anchors = tuple((idx, eu) for idx, eu in enumerate(cw.left_ctx_eff)) + tuple(
                    (cw.right_anchor_pos + 1 + idx, eu) for idx, eu in enumerate(cw.right_ctx_eff)
                )
                ctx_retry_text, ctx_returned, ctx_reason, ctx_tok_retry = _align_with_separator_retry(
                    ctx_wave,
                    rate,
                    cand.span.language,
                    cw.expected_tokens,
                    cw.retry_text,
                    aligner,
                    lambda ret, _cw=cw, _off=ctx_offset_s, _outer=outer_anchors: _verify_alignment_window(
                        _cw.expected_tokens,
                        ret,
                        _off,
                        _cw.window_start_ms,
                        _cw.window_end_ms,
                        cand.left_eff,
                        cand.right_eff,
                        _cw.left_anchor_pos,
                        _cw.right_anchor_pos,
                        _outer,
                        policy,
                        speech,
                    ),
                )
                if ctx_tok_retry is not None:
                    group_had_tok_retry = True
                ctx_entry: dict[str, Any] = {
                    "context_step": cw.context_step,
                    "left_context_raw_ids": [u.id for u in cw.left_ctx_raw],
                    "right_context_raw_ids": [u.id for u in cw.right_ctx_raw],
                    "left_context_effective_ids": [u.id for u in cw.left_ctx_eff],
                    "right_context_effective_ids": [u.id for u in cw.right_ctx_eff],
                    "input_sample_range": [cw.slice_start_sample, cw.slice_end_sample],
                    "window_ms": [cw.window_start_ms, cw.window_end_ms],
                    "retry_text": ctx_retry_text,
                    "expected_tokens": list(cw.expected_tokens),
                    "returned_local_timestamps": _audit_returned_timestamps(ctx_returned),
                    "status": "accepted" if ctx_reason is None else "rejected",
                    "reason": ctx_reason,
                }
                if ctx_tok_retry is not None:
                    ctx_entry["tokenization_retry"] = ctx_tok_retry
                context_retries_audit.append(ctx_entry)
                last_ctx = (cw, ctx_retry_text, ctx_returned, ctx_reason, ctx_tok_retry)

                if ctx_reason is None:
                    winning_slice_start = cw.slice_start_sample
                    winning_slice_end = cw.slice_end_sample
                    winning_window_ms = [cw.window_start_ms, cw.window_end_ms]
                    winning_retry_text = ctx_retry_text
                    winning_expected_tokens = cw.expected_tokens
                    winning_returned = ctx_returned
                    winning_tok_retry = ctx_tok_retry
                    winning_omitted_slice = ctx_returned[cw.left_anchor_pos + 1 : cw.right_anchor_pos]
                    winning_ctx_window = cw
                    final_reason = None
                    accepted_via_context = True
                    break

            if not accepted_via_context and not cand.run_base_attempt and last_ctx is not None:
                cw, ctx_retry_text, ctx_returned, ctx_reason, ctx_tok_retry = last_ctx
                winning_slice_start = cw.slice_start_sample
                winning_slice_end = cw.slice_end_sample
                winning_window_ms = [cw.window_start_ms, cw.window_end_ms]
                winning_retry_text = ctx_retry_text
                winning_expected_tokens = cw.expected_tokens
                winning_returned = ctx_returned
                winning_tok_retry = ctx_tok_retry
                final_reason = ctx_reason

        if group_had_tok_retry:
            tokenization_retry_groups += 1

        record: dict[str, Any] = {
            "span_id": cand.span.id,
            "left_anchor_raw_id": cand.left_raw.id,
            "right_anchor_raw_id": cand.right_raw.id,
            "left_anchor_effective_id": cand.left_eff.id,
            "right_anchor_effective_id": cand.right_eff.id,
            "omitted_raw_ids": [u.id for u in cand.omitted],
            "omitted_tokens": [u.text for u in cand.omitted],
            "input_sample_range": [winning_slice_start, winning_slice_end],
            "sample_rate": rate,
            "window_ms": winning_window_ms,
            "free_gap_ms": [left_end_ms, right_start_ms],
            "retry_text": winning_retry_text,
            "expected_tokens": list(winning_expected_tokens),
            "returned_local_timestamps": _audit_returned_timestamps(winning_returned),
            "stage": "alignment",
        }
        if winning_tok_retry is not None:
            record["tokenization_retry"] = winning_tok_retry
        if context_retries_audit:
            if accepted_via_context and base_attempt_audit is not None:
                record["base_attempt"] = base_attempt_audit
            record["context_retries"] = context_retries_audit

        if final_reason is not None:
            record["status"] = "rejected"
            record["reason"] = final_reason
            audit_groups.append(record)
            rejected_after_align += 1
            rejected_after_align_raw += len(cand.omitted)
            continue

        winning_offset_s = winning_slice_start / rate
        new_units: list[EffectiveUnit] = []
        recovered_audit: list[dict[str, Any]] = []
        for raw_unit, item in zip(cand.omitted, winning_omitted_slice, strict=True):
            assert item.start_s is not None and item.end_s is not None
            start_ms = round((winning_offset_s + item.start_s) * 1000)
            end_ms = round((winning_offset_s + item.end_s) * 1000)
            unit_id = f"recovered:{raw_unit.id}"
            new_units.append(
                EffectiveUnit(unit_id, TimedUnit(raw_unit.text, start_ms, end_ms, None), (raw_unit.id,), "word")
            )
            recovered_audit.append(
                {"id": unit_id, "raw_id": raw_unit.id, "text": raw_unit.text, "start_ms": start_ms, "end_ms": end_ms}
            )
            accepted_raw_ids.append(raw_unit.id)

        insertions[cand.left_eff_index] = new_units
        r5_referenced_eff_ids.add(cand.left_eff.id)
        r5_referenced_eff_ids.add(cand.right_eff.id)
        if winning_ctx_window is not None:
            for eu in winning_ctx_window.left_ctx_eff:
                r5_referenced_eff_ids.add(eu.id)
            for eu in winning_ctx_window.right_ctx_eff:
                r5_referenced_eff_ids.add(eu.id)
        record["status"] = "accepted"
        record["reason"] = None
        if accepted_via_context:
            record["accepted_attempt"] = "context"
            context_accepted_groups += 1
            context_accepted_raw_units += len(new_units)
        record["recovered_units"] = recovered_audit
        audit_groups.append(record)
        accepted_groups += 1

    # Phase 2: Opt-in bounded anchor-gap joint re-alignment (only when max_anchor_shift_ms > 0).
    pending_anchor_gap: list[_PendingAnchorGap] = []
    for cand in anchor_gap_eligible:
        attempted_raw_units += len(cand.omitted)
        anchor_gap_attempted_groups += 1
        context_retry_groups += 1
        left_start_ms, left_end_ms = cand.left_eff.timing.start_ms, cand.left_eff.timing.end_ms
        right_start_ms, right_end_ms = cand.right_eff.timing.start_ms, cand.right_eff.timing.end_ms
        group_had_tok_retry = False

        context_retries_audit = []
        last_ctx_ag: (
            tuple[
                _ContextWindow,
                str,
                tuple[LocalTimedUnit, ...],
                str | None,
                dict[str, Any] | None,
                tuple[_AnchorRevisionSpec, ...],
            ]
            | None
        ) = None
        winning_ag: (
            tuple[
                _ContextWindow,
                str,
                tuple[LocalTimedUnit, ...],
                dict[str, Any] | None,
                tuple[_AnchorRevisionSpec, ...],
            ]
            | None
        ) = None

        for cw in cand.context_windows:
            context_retry_attempts += 1
            ctx_wave = waveform[cw.slice_start_sample : cw.slice_end_sample]
            ctx_offset_s = cw.slice_start_sample / rate
            outer_anchors = tuple((idx, eu) for idx, eu in enumerate(cw.left_ctx_eff)) + tuple(
                (cw.right_anchor_pos + 1 + idx, eu) for idx, eu in enumerate(cw.right_ctx_eff)
            )

            def _verify_ag(
                ret: tuple[LocalTimedUnit, ...],
                _cw: _ContextWindow = cw,
                _off: float = ctx_offset_s,
                _outer: tuple[tuple[int, EffectiveUnit], ...] = outer_anchors,
            ) -> str | None:
                err, _ = _evaluate_anchor_gap_window(cand, _cw, ret, _off, _outer, policy, speech)
                return err

            ctx_retry_text, ctx_returned, ctx_reason, ctx_tok_retry = _align_with_separator_retry(
                ctx_wave,
                rate,
                cand.span.language,
                cw.expected_tokens,
                cw.retry_text,
                aligner,
                _verify_ag,
            )
            if ctx_tok_retry is not None:
                group_had_tok_retry = True

            revisions: tuple[_AnchorRevisionSpec, ...] = ()
            if ctx_reason is None:
                err_check, revisions = _evaluate_anchor_gap_window(
                    cand, cw, ctx_returned, ctx_offset_s, outer_anchors, policy, speech
                )
                assert err_check is None

            ctx_entry = {
                "context_step": cw.context_step,
                "left_context_raw_ids": [u.id for u in cw.left_ctx_raw],
                "right_context_raw_ids": [u.id for u in cw.right_ctx_raw],
                "left_context_effective_ids": [u.id for u in cw.left_ctx_eff],
                "right_context_effective_ids": [u.id for u in cw.right_ctx_eff],
                "input_sample_range": [cw.slice_start_sample, cw.slice_end_sample],
                "window_ms": [cw.window_start_ms, cw.window_end_ms],
                "retry_text": ctx_retry_text,
                "expected_tokens": list(cw.expected_tokens),
                "returned_local_timestamps": _audit_returned_timestamps(ctx_returned),
                "status": "accepted" if ctx_reason is None else "rejected",
                "reason": ctx_reason,
            }
            if ctx_tok_retry is not None:
                ctx_entry["tokenization_retry"] = ctx_tok_retry
            context_retries_audit.append(ctx_entry)
            last_ctx_ag = (cw, ctx_retry_text, ctx_returned, ctx_reason, ctx_tok_retry, revisions)

            if ctx_reason is None:
                winning_ag = (cw, ctx_retry_text, ctx_returned, ctx_tok_retry, revisions)
                break

        if group_had_tok_retry:
            tokenization_retry_groups += 1

        if winning_ag is not None:
            cw, w_retry_text, w_returned, w_tok_retry, w_revisions = winning_ag
            w_reason: str | None = None
        else:
            assert last_ctx_ag is not None
            cw, w_retry_text, w_returned, w_reason, w_tok_retry, w_revisions = last_ctx_ag

        record = {
            "span_id": cand.span.id,
            "attempt_mode": "anchor-gap",
            "left_anchor_raw_id": cand.left_raw.id,
            "right_anchor_raw_id": cand.right_raw.id,
            "left_anchor_effective_id": cand.left_eff.id,
            "right_anchor_effective_id": cand.right_eff.id,
            "original_anchors": {
                "left": {
                    "effective_id": cand.left_eff.id,
                    "raw_id": cand.left_raw.id,
                    "text": cand.left_eff.timing.text,
                    "interval_ms": [left_start_ms, left_end_ms],
                },
                "right": {
                    "effective_id": cand.right_eff.id,
                    "raw_id": cand.right_raw.id,
                    "text": cand.right_eff.timing.text,
                    "interval_ms": [right_start_ms, right_end_ms],
                },
            },
            "omitted_raw_ids": [u.id for u in cand.omitted],
            "omitted_tokens": [u.text for u in cand.omitted],
            "input_sample_range": [cw.slice_start_sample, cw.slice_end_sample],
            "sample_rate": rate,
            "window_ms": [cw.window_start_ms, cw.window_end_ms],
            "free_gap_ms": [left_end_ms, right_start_ms],
            "retry_text": w_retry_text,
            "expected_tokens": list(cw.expected_tokens),
            "returned_local_timestamps": _audit_returned_timestamps(w_returned),
            "stage": "alignment",
            "context_retries": context_retries_audit,
        }
        if w_tok_retry is not None:
            record["tokenization_retry"] = w_tok_retry

        if w_reason is not None:
            record["status"] = "rejected"
            record["reason"] = w_reason
            audit_groups.append(record)
            rejected_after_align += 1
            rejected_after_align_raw += len(cand.omitted)
            anchor_gap_rejected_groups += 1
            continue

        winning_offset_s = cw.slice_start_sample / rate
        omitted_slice = w_returned[cw.left_anchor_pos + 1 : cw.right_anchor_pos]
        new_units = []
        recovered_audit = []
        for raw_unit, item in zip(cand.omitted, omitted_slice, strict=True):
            assert item.start_s is not None and item.end_s is not None
            start_ms = round((winning_offset_s + item.start_s) * 1000)
            end_ms = round((winning_offset_s + item.end_s) * 1000)
            unit_id = f"recovered:{raw_unit.id}"
            new_units.append(
                EffectiveUnit(unit_id, TimedUnit(raw_unit.text, start_ms, end_ms, None), (raw_unit.id,), "word")
            )
            recovered_audit.append(
                {
                    "id": unit_id,
                    "raw_id": raw_unit.id,
                    "text": raw_unit.text,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "model_returned_local_interval_s": [raw_number(item.start_s), raw_number(item.end_s)],
                }
            )

        revised_anchors_audit = [
            {
                "effective_id": rev.eff_unit.id,
                "raw_id": rev.raw_unit.id,
                "span_id": cand.span.id,
                "role": rev.role,
                "text": rev.eff_unit.timing.text,
                "before_ms": [rev.eff_unit.timing.start_ms, rev.eff_unit.timing.end_ms],
                "after_ms": [rev.new_start_ms, rev.new_end_ms],
                "delta_ms": [
                    rev.new_start_ms - rev.eff_unit.timing.start_ms,
                    rev.new_end_ms - rev.eff_unit.timing.end_ms,
                ],
                "group_omitted_raw_ids": [u.id for u in cand.omitted],
                "input_sample_range": [cw.slice_start_sample, cw.slice_end_sample],
                "retry_text": w_retry_text,
                "context_step": cw.context_step,
                "model_returned_local_interval_s": [raw_number(rev.local_start_s), raw_number(rev.local_end_s)],
            }
            for rev in w_revisions
        ]
        revised_ids = frozenset(rev.eff_unit.id for rev in w_revisions)
        referenced_ids = frozenset(
            (
                cand.left_eff.id,
                cand.right_eff.id,
                *(eu.id for eu in cw.left_ctx_eff),
                *(eu.id for eu in cw.right_ctx_eff),
            )
        )
        pending_anchor_gap.append(
            _PendingAnchorGap(
                cand=cand,
                cw=cw,
                retry_text=w_retry_text,
                revisions=w_revisions,
                revised_eff_ids=revised_ids,
                referenced_eff_ids=referenced_ids,
                new_units=new_units,
                recovered_audit=recovered_audit,
                revised_anchors_audit=revised_anchors_audit,
                record=record,
            )
        )

    # Deterministic, order-independent conflict resolution for Phase 2 candidates:
    # 1. Never revise an anchor referenced by an accepted standard (Round 5) recovery group.
    surviving_anchor_gap: list[_PendingAnchorGap] = []
    for item in pending_anchor_gap:
        r5_conflicts = sorted(item.revised_eff_ids & r5_referenced_eff_ids)
        if r5_conflicts:
            item.record["status"] = "rejected"
            item.record["reason"] = "anchor-conflict-with-standard-recovery"
            item.record["conflict_anchor_effective_ids"] = r5_conflicts
            item.record["proposed_revised_anchors"] = item.revised_anchors_audit
            item.record["context_retries"][-1]["status"] = "rejected"
            item.record["context_retries"][-1]["reason"] = "anchor-conflict-with-standard-recovery"
            audit_groups.append(item.record)
            rejected_after_align += 1
            rejected_after_align_raw += len(item.cand.omitted)
            anchor_gap_rejected_groups += 1
            anchor_gap_conflict_rejected_groups += 1
        else:
            surviving_anchor_gap.append(item)

    # 2. Symmetric abstention when two passing anchor-gap candidates touch an anchor either revises.
    for idx_a, item_a in enumerate(surviving_anchor_gap):
        conflict_anchors: set[str] = set()
        conflict_groups: list[list[str]] = []
        for idx_b, item_b in enumerate(surviving_anchor_gap):
            if idx_a == idx_b:
                continue
            shared = (item_a.revised_eff_ids & item_b.referenced_eff_ids) | (
                item_b.revised_eff_ids & item_a.referenced_eff_ids
            )
            if shared:
                conflict_anchors.update(shared)
                conflict_groups.append([u.id for u in item_b.cand.omitted])
        if conflict_anchors:
            item_a.record["status"] = "rejected"
            item_a.record["reason"] = "conflicting-anchor-revision"
            item_a.record["conflict_anchor_effective_ids"] = sorted(conflict_anchors)
            item_a.record["conflict_with_omitted_raw_ids"] = conflict_groups
            item_a.record["proposed_revised_anchors"] = item_a.revised_anchors_audit
            item_a.record["context_retries"][-1]["status"] = "rejected"
            item_a.record["context_retries"][-1]["reason"] = "conflicting-anchor-revision"
            audit_groups.append(item_a.record)
            rejected_after_align += 1
            rejected_after_align_raw += len(item_a.cand.omitted)
            anchor_gap_rejected_groups += 1
            anchor_gap_conflict_rejected_groups += 1
            continue

        for rev, rev_audit in zip(item_a.revisions, item_a.revised_anchors_audit, strict=True):
            anchor_revisions[rev.eff_index] = (rev.new_start_ms, rev.new_end_ms)
            revised_anchor_eff_ids.add(rev.eff_unit.id)
            top_level_revised_anchors.append((rev.eff_index, rev_audit))

        insertions[item_a.cand.left_eff_index] = item_a.new_units
        r6_referenced_eff_ids.update(item_a.referenced_eff_ids)
        for raw_unit in item_a.cand.omitted:
            accepted_raw_ids.append(raw_unit.id)
        item_a.record["status"] = "accepted"
        item_a.record["reason"] = None
        item_a.record["accepted_attempt"] = "anchor-gap-context"
        item_a.record["recovered_units"] = item_a.recovered_audit
        item_a.record["revised_anchors"] = item_a.revised_anchors_audit
        audit_groups.append(item_a.record)
        accepted_groups += 1
        context_accepted_groups += 1
        context_accepted_raw_units += len(item_a.new_units)
        anchor_gap_accepted_groups += 1
        anchor_gap_accepted_raw_units += len(item_a.new_units)

    # Phase 3: Opt-in bounded owning-span edge anchor revision (only when edge_anchor_revision=True).
    phase12_referenced_eff_ids = frozenset(r5_referenced_eff_ids | r6_referenced_eff_ids | revised_anchor_eff_ids)
    phase2_revised_eff_ids = frozenset(revised_anchor_eff_ids)
    phase12_inserted_units = tuple(u for group_units in insertions.values() for u in group_units)
    pending_edge: list[_PendingEdgeAnchor] = []
    for cand in edge_eligible:
        attempted_raw_units += len(cand.omitted)
        edge_anchor_attempted_groups += 1
        context_retry_groups += 1
        group_had_tok_retry = False

        edge_retries_audit: list[dict[str, Any]] = []
        last_edge: (
            tuple[
                _EdgeContextWindow,
                str,
                tuple[LocalTimedUnit, ...],
                str | None,
                dict[str, Any] | None,
                _AnchorRevisionSpec | None,
            ]
            | None
        ) = None
        winning_edge: (
            tuple[
                _EdgeContextWindow,
                str,
                tuple[LocalTimedUnit, ...],
                dict[str, Any] | None,
                _AnchorRevisionSpec,
            ]
            | None
        ) = None

        for cw in cand.context_windows:
            context_retry_attempts += 1
            ctx_wave = waveform[cw.slice_start_sample : cw.slice_end_sample]
            ctx_offset_s = cw.slice_start_sample / rate

            def _verify_edge(
                ret: tuple[LocalTimedUnit, ...],
                _cw: _EdgeContextWindow = cw,
                _off: float = ctx_offset_s,
            ) -> str | None:
                err, _ = _evaluate_edge_anchor_window(
                    cand,
                    _cw,
                    ret,
                    _off,
                    policy,
                    speech,
                    artifact.effective_units,
                    phase12_inserted_units,
                )
                return err

            ctx_retry_text, ctx_returned, ctx_reason, ctx_tok_retry = _align_with_separator_retry(
                ctx_wave,
                rate,
                cand.span.language,
                cw.expected_tokens,
                cw.retry_text,
                aligner,
                _verify_edge,
            )
            if ctx_tok_retry is not None:
                group_had_tok_retry = True

            rev_spec: _AnchorRevisionSpec | None = None
            if ctx_reason is None:
                err_check, rev_spec = _evaluate_edge_anchor_window(
                    cand,
                    cw,
                    ctx_returned,
                    ctx_offset_s,
                    policy,
                    speech,
                    artifact.effective_units,
                    phase12_inserted_units,
                )
                assert err_check is None and rev_spec is not None

            ctx_entry = {
                "context_step": cw.context_step,
                "cross_context_raw_ids": [u.id for u in cw.cross_ctx_raw],
                "cross_context_effective_ids": [u.id for u in cw.cross_ctx_eff],
                "owning_extra_context_raw_ids": [u.id for u in cw.owning_extra_raw],
                "owning_extra_context_effective_ids": [u.id for u in cw.owning_extra_eff],
                "input_sample_range": [cw.slice_start_sample, cw.slice_end_sample],
                "window_ms": [cw.window_start_ms, cw.window_end_ms],
                "retry_text": ctx_retry_text,
                "expected_tokens": list(cw.expected_tokens),
                "returned_local_timestamps": _audit_returned_timestamps(ctx_returned),
                "status": "accepted" if ctx_reason is None else "rejected",
                "reason": ctx_reason,
            }
            if ctx_tok_retry is not None:
                ctx_entry["tokenization_retry"] = ctx_tok_retry
            edge_retries_audit.append(ctx_entry)
            last_edge = (cw, ctx_retry_text, ctx_returned, ctx_reason, ctx_tok_retry, rev_spec)

            if ctx_reason is None:
                assert rev_spec is not None
                winning_edge = (cw, ctx_retry_text, ctx_returned, ctx_tok_retry, rev_spec)
                break

        if group_had_tok_retry:
            tokenization_retry_groups += 1

        if winning_edge is not None:
            cw, w_retry_text, w_returned, w_tok_retry, w_rev = winning_edge
            w_reason: str | None = None
        else:
            assert last_edge is not None
            cw, w_retry_text, w_returned, w_reason, w_tok_retry, w_rev = last_edge

        own_s, own_e = cand.owning_imm_eff.timing.start_ms, cand.owning_imm_eff.timing.end_ms
        cross_s, cross_e = cand.cross_imm_eff.timing.start_ms, cand.cross_imm_eff.timing.end_ms
        record = {
            "span_id": cand.span.id,
            "adjoining_span_id": cand.adjoining_span.id,
            "edge_side": cand.side,
            "attempt_mode": "edge-anchor",
            "owning_anchor_raw_id": cand.owning_imm_raw.id,
            "owning_anchor_effective_id": cand.owning_imm_eff.id,
            "cross_anchor_raw_id": cand.cross_imm_raw.id,
            "cross_anchor_effective_id": cand.cross_imm_eff.id,
            "original_anchors": {
                "owning": {
                    "span_id": cand.span.id,
                    "effective_id": cand.owning_imm_eff.id,
                    "raw_id": cand.owning_imm_raw.id,
                    "text": cand.owning_imm_eff.timing.text,
                    "interval_ms": [own_s, own_e],
                },
                "cross": {
                    "span_id": cand.adjoining_span.id,
                    "effective_id": cand.cross_imm_eff.id,
                    "raw_id": cand.cross_imm_raw.id,
                    "text": cand.cross_imm_eff.timing.text,
                    "interval_ms": [cross_s, cross_e],
                },
            },
            "owning_core_ms": [cand.core_start_ms, cand.core_end_ms],
            "free_edge_ms": [cand.free_edge_ms[0], cand.free_edge_ms[1]],
            "revised_envelope_ms": [cand.revised_envelope_ms[0], cand.revised_envelope_ms[1]],
            "omitted_raw_ids": [u.id for u in cand.omitted],
            "omitted_tokens": [u.text for u in cand.omitted],
            "input_sample_range": [cw.slice_start_sample, cw.slice_end_sample],
            "sample_rate": rate,
            "window_ms": [cw.window_start_ms, cw.window_end_ms],
            "retry_text": w_retry_text,
            "expected_tokens": list(cw.expected_tokens),
            "returned_local_timestamps": _audit_returned_timestamps(w_returned),
            "stage": "alignment",
            "context_retries": edge_retries_audit,
        }
        if w_tok_retry is not None:
            record["tokenization_retry"] = w_tok_retry

        if w_reason is not None or w_rev is None:
            record["status"] = "rejected"
            record["reason"] = w_reason
            audit_groups.append(record)
            rejected_after_align += 1
            rejected_after_align_raw += len(cand.omitted)
            edge_anchor_rejected_groups += 1
            continue

        winning_offset_s = cw.slice_start_sample / rate
        omitted_slice = w_returned[cw.omitted_start_pos : cw.omitted_end_pos]
        new_units = []
        recovered_audit = []
        for raw_unit, item in zip(cand.omitted, omitted_slice, strict=True):
            assert item.start_s is not None and item.end_s is not None
            start_ms = round((winning_offset_s + item.start_s) * 1000)
            end_ms = round((winning_offset_s + item.end_s) * 1000)
            unit_id = f"recovered:{raw_unit.id}"
            new_units.append(
                EffectiveUnit(unit_id, TimedUnit(raw_unit.text, start_ms, end_ms, None), (raw_unit.id,), "word")
            )
            recovered_audit.append(
                {
                    "id": unit_id,
                    "raw_id": raw_unit.id,
                    "text": raw_unit.text,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "model_returned_local_interval_s": [raw_number(item.start_s), raw_number(item.end_s)],
                }
            )

        rev_audit = {
            "effective_id": w_rev.eff_unit.id,
            "raw_id": w_rev.raw_unit.id,
            "span_id": cand.span.id,
            "role": w_rev.role,
            "text": w_rev.eff_unit.timing.text,
            "before_ms": [w_rev.eff_unit.timing.start_ms, w_rev.eff_unit.timing.end_ms],
            "after_ms": [w_rev.new_start_ms, w_rev.new_end_ms],
            "delta_ms": [
                w_rev.new_start_ms - w_rev.eff_unit.timing.start_ms,
                w_rev.new_end_ms - w_rev.eff_unit.timing.end_ms,
            ],
            "group_omitted_raw_ids": [u.id for u in cand.omitted],
            "input_sample_range": [cw.slice_start_sample, cw.slice_end_sample],
            "retry_text": w_retry_text,
            "context_step": cw.context_step,
            "model_returned_local_interval_s": [raw_number(w_rev.local_start_s), raw_number(w_rev.local_end_s)],
        }
        revised_ids = frozenset({w_rev.eff_unit.id})
        referenced_ids = frozenset(
            (
                cand.owning_imm_eff.id,
                *(eu.id for eu in cw.cross_ctx_eff),
                *(eu.id for eu in cw.owning_extra_eff),
            )
        )
        pending_edge.append(
            _PendingEdgeAnchor(
                cand=cand,
                cw=cw,
                retry_text=w_retry_text,
                revision=w_rev,
                revised_eff_ids=revised_ids,
                referenced_eff_ids=referenced_ids,
                new_units=new_units,
                recovered_audit=recovered_audit,
                revised_anchor_audit=rev_audit,
                record=record,
            )
        )

    # Deterministic, order-independent conflict resolution for Phase 3 edge candidates:
    # 1. Protect all Phase 1 (R5) and Phase 2 (R6) references, revised anchors, and insertion slots.
    surviving_edge: list[_PendingEdgeAnchor] = []
    for item in pending_edge:
        prior_conflicts = sorted(
            (item.revised_eff_ids & phase12_referenced_eff_ids) | (item.referenced_eff_ids & phase2_revised_eff_ids)
        )
        slot_conflict = item.cand.insert_after_eff_index in insertions
        if prior_conflicts or slot_conflict:
            item.record["status"] = "rejected"
            item.record["reason"] = "anchor-conflict-with-prior-recovery"
            item.record["conflict_anchor_effective_ids"] = prior_conflicts
            item.record["proposed_revised_anchors"] = [item.revised_anchor_audit]
            item.record["context_retries"][-1]["status"] = "rejected"
            item.record["context_retries"][-1]["reason"] = "anchor-conflict-with-prior-recovery"
            audit_groups.append(item.record)
            rejected_after_align += 1
            rejected_after_align_raw += len(item.cand.omitted)
            edge_anchor_rejected_groups += 1
            edge_anchor_conflict_rejected_groups += 1
        else:
            surviving_edge.append(item)

    # 2. Symmetric abstention when two Phase 3 edge candidates touch an anchor either revises or overlap.
    for idx_a, item_a in enumerate(surviving_edge):
        conflict_anchors_e: set[str] = set()
        conflict_groups_e: list[list[str]] = []
        overlap_conflict = False
        for idx_b, item_b in enumerate(surviving_edge):
            if idx_a == idx_b:
                continue
            shared = (item_a.revised_eff_ids & item_b.referenced_eff_ids) | (
                item_b.revised_eff_ids & item_a.referenced_eff_ids
            )
            intervals_overlap = any(
                ua.timing.start_ms < ub.timing.end_ms and ub.timing.start_ms < ua.timing.end_ms
                for ua in item_a.new_units
                for ub in item_b.new_units
            )
            if shared or item_a.cand.insert_after_eff_index == item_b.cand.insert_after_eff_index or intervals_overlap:
                conflict_anchors_e.update(shared)
                conflict_groups_e.append([u.id for u in item_b.cand.omitted])
                if intervals_overlap or item_a.cand.insert_after_eff_index == item_b.cand.insert_after_eff_index:
                    overlap_conflict = True
        if conflict_anchors_e or overlap_conflict:
            item_a.record["status"] = "rejected"
            item_a.record["reason"] = "conflicting-edge-anchor-revision"
            item_a.record["conflict_anchor_effective_ids"] = sorted(conflict_anchors_e)
            item_a.record["conflict_with_omitted_raw_ids"] = conflict_groups_e
            item_a.record["proposed_revised_anchors"] = [item_a.revised_anchor_audit]
            item_a.record["context_retries"][-1]["status"] = "rejected"
            item_a.record["context_retries"][-1]["reason"] = "conflicting-edge-anchor-revision"
            audit_groups.append(item_a.record)
            rejected_after_align += 1
            rejected_after_align_raw += len(item_a.cand.omitted)
            edge_anchor_rejected_groups += 1
            edge_anchor_conflict_rejected_groups += 1
            continue

        rev = item_a.revision
        anchor_revisions[rev.eff_index] = (rev.new_start_ms, rev.new_end_ms)
        revised_anchor_eff_ids.add(rev.eff_unit.id)
        top_level_revised_anchors.append((rev.eff_index, item_a.revised_anchor_audit))
        insertions[item_a.cand.insert_after_eff_index] = item_a.new_units
        for raw_unit in item_a.cand.omitted:
            accepted_raw_ids.append(raw_unit.id)
        item_a.record["status"] = "accepted"
        item_a.record["reason"] = None
        item_a.record["accepted_attempt"] = "edge-anchor-context"
        item_a.record["recovered_units"] = item_a.recovered_audit
        item_a.record["revised_anchors"] = [item_a.revised_anchor_audit]
        audit_groups.append(item_a.record)
        accepted_groups += 1
        context_accepted_groups += 1
        context_accepted_raw_units += len(item_a.new_units)
        edge_anchor_accepted_groups += 1
        edge_anchor_accepted_raw_units += len(item_a.new_units)

    new_effective: list[EffectiveUnit] = []
    ordered_accepted_raw_ids: list[str] = []
    for idx, unit in enumerate(artifact.effective_units):
        if idx in anchor_revisions:
            new_s, new_e = anchor_revisions[idx]
            new_effective.append(
                replace(unit, timing=TimedUnit(unit.timing.text, new_s, new_e, unit.timing.confidence))
            )
        else:
            new_effective.append(unit)
        if idx in insertions:
            new_effective.extend(insertions[idx])
            ordered_accepted_raw_ids.extend(u.raw_ids[0] for u in insertions[idx])

    top_level_revised_anchors.sort(key=lambda pair: pair[0])
    rejection_reasons = Counter(g["reason"] for g in audit_groups if g["status"] == "rejected" and g.get("reason"))
    recovery_metadata: dict[str, Any] = {
        "algorithm": ALGORITHM,
        "policy": asdict(policy),
        "runtime": runtime_metadata,
        "speech_evidence_source": speech_source,
        "summary": {
            "total_zero_duration_unlinked_raw_units": total_zero_raw,
            "total_zero_duration_groups": total_groups,
            "screened_out_groups": len(rejected_records) + len(edge_rejected),
            "attempted_groups": len(eligible) + len(edge_eligible),
            "accepted_groups": accepted_groups,
            "rejected_groups": rejected_after_align,
            "attempted_raw_units": attempted_raw_units,
            "accepted_raw_units": len(ordered_accepted_raw_ids),
            "rejected_raw_units": rejected_after_align_raw,
            "tokenization_retry_groups": tokenization_retry_groups,
            "context_retry_groups": context_retry_groups,
            "context_retry_attempts": context_retry_attempts,
            "context_accepted_groups": context_accepted_groups,
            "context_accepted_raw_units": context_accepted_raw_units,
            "anchor_gap_attempted_groups": anchor_gap_attempted_groups,
            "anchor_gap_accepted_groups": anchor_gap_accepted_groups,
            "anchor_gap_accepted_raw_units": anchor_gap_accepted_raw_units,
            "anchor_gap_rejected_groups": anchor_gap_rejected_groups,
            "anchor_gap_conflict_rejected_groups": anchor_gap_conflict_rejected_groups,
            "edge_anchor_attempted_groups": edge_anchor_attempted_groups,
            "edge_anchor_accepted_groups": edge_anchor_accepted_groups,
            "edge_anchor_accepted_raw_units": edge_anchor_accepted_raw_units,
            "edge_anchor_rejected_groups": edge_anchor_rejected_groups,
            "edge_anchor_conflict_rejected_groups": edge_anchor_conflict_rejected_groups,
            "revised_anchor_count": len(top_level_revised_anchors),
            "rejection_reasons": dict(rejection_reasons),
        },
        "accepted_raw_ids": ordered_accepted_raw_ids,
        "revised_anchors": [entry for _, entry in top_level_revised_anchors],
        "groups": audit_groups,
    }
    return artifact.with_recovered_units(
        tuple(new_effective),
        recovery_metadata,
        revised_anchor_ids=frozenset(revised_anchor_eff_ids),
        allow_cross_span_edge=edge_anchor_accepted_groups > 0,
    )


def _evaluate_anchor_gap_window(
    cand: _CandidateGroup,
    cw: _ContextWindow,
    returned: tuple[LocalTimedUnit, ...],
    offset_s: float,
    outer_anchors: tuple[tuple[int, EffectiveUnit], ...],
    policy: RecoveryPolicy,
    speech: tuple[tuple[int, int], ...] | None,
) -> tuple[str | None, tuple[_AnchorRevisionSpec, ...]]:
    expected_tokens = cw.expected_tokens
    if len(returned) != len(expected_tokens):
        return "token-sequence-mismatch", ()
    if tuple(item.text for item in returned) != expected_tokens:
        return "token-sequence-mismatch", ()
    if tuple(lexical_chars(item.text) for item in returned) != tuple(lexical_chars(t) for t in expected_tokens):
        return "token-sequence-mismatch", ()

    intervals: list[tuple[int, int]] = []
    for item in returned:
        if (
            item.start_s is None
            or item.end_s is None
            or not isfinite(item.start_s)
            or not isfinite(item.end_s)
            or item.start_s < 0.0
            or item.end_s <= item.start_s
        ):
            return "invalid-or-out-of-window-interval", ()
        start_ms = round((offset_s + item.start_s) * 1000)
        end_ms = round((offset_s + item.end_s) * 1000)
        if not (cw.window_start_ms <= start_ms < end_ms <= cw.window_end_ms):
            return "invalid-or-out-of-window-interval", ()
        intervals.append((start_ms, end_ms))

    for prev, curr in zip(intervals, intervals[1:]):
        if prev[1] > curr[0]:
            return "non-monotonic-or-overlapping-returned-intervals", ()

    tol = policy.anchor_tolerance_ms
    for pos, eff in outer_anchors:
        pred = intervals[pos]
        if abs(pred[0] - eff.timing.start_ms) > tol or abs(pred[1] - eff.timing.end_ms) > tol:
            return "context-anchor-drift-over-tolerance", ()

    if speech is None:
        return "speech-evidence-unavailable", ()

    left_start_ms, left_end_ms = cand.left_eff.timing.start_ms, cand.left_eff.timing.end_ms
    right_start_ms, right_end_ms = cand.right_eff.timing.start_ms, cand.right_eff.timing.end_ms
    omitted_intervals = intervals[cw.left_anchor_pos + 1 : cw.right_anchor_pos]
    for start_ms, end_ms in omitted_intervals:
        if end_ms - start_ms < policy.min_token_ms:
            return "recovered-token-too-short", ()
        if start_ms < left_start_ms or end_ms > right_end_ms:
            return "recovered-token-outside-anchor-envelope", ()
        if _speech_overlap_ms(start_ms, end_ms, speech) <= 0:
            return "recovered-token-speech-absent", ()

    left_implicated = omitted_intervals[0][0] < left_end_ms
    right_implicated = omitted_intervals[-1][1] > right_start_ms
    if not left_implicated and not right_implicated:
        return "anchor-revision-not-implicated", ()

    pred_left = intervals[cw.left_anchor_pos]
    pred_right = intervals[cw.right_anchor_pos]
    revisions: list[_AnchorRevisionSpec] = []

    if left_implicated:
        if not cw.left_ctx_eff:
            return "revised-anchor-lacks-external-context", ()
        if not (left_start_ms <= pred_left[0] < pred_left[1] < left_end_ms):
            return "anchor-revision-out-of-bounds", ()
        if abs(pred_left[0] - left_start_ms) > tol:
            return "anchor-outer-boundary-drift-over-tolerance", ()
        if (
            abs(pred_left[0] - left_start_ms) > policy.max_anchor_shift_ms
            or abs(pred_left[1] - left_end_ms) > policy.max_anchor_shift_ms
        ):
            return "anchor-shift-over-limit", ()
        if pred_left[1] - pred_left[0] < policy.min_token_ms:
            return "revised-anchor-too-short", ()
        if _speech_overlap_ms(pred_left[0], pred_left[1], speech) <= 0:
            return "revised-anchor-speech-absent", ()
        item_l = returned[cw.left_anchor_pos]
        assert item_l.start_s is not None and item_l.end_s is not None
        revisions.append(
            _AnchorRevisionSpec(
                role="left",
                eff_index=cand.left_eff_index,
                eff_unit=cand.left_eff,
                raw_unit=cand.left_raw,
                new_start_ms=pred_left[0],
                new_end_ms=pred_left[1],
                local_start_s=item_l.start_s,
                local_end_s=item_l.end_s,
            )
        )
    else:
        if abs(pred_left[0] - left_start_ms) > tol or abs(pred_left[1] - left_end_ms) > tol:
            return "anchor-drift-over-tolerance", ()

    if right_implicated:
        if not cw.right_ctx_eff:
            return "revised-anchor-lacks-external-context", ()
        if not (right_start_ms < pred_right[0] < pred_right[1] <= right_end_ms):
            return "anchor-revision-out-of-bounds", ()
        if abs(pred_right[1] - right_end_ms) > tol:
            return "anchor-outer-boundary-drift-over-tolerance", ()
        if (
            abs(pred_right[0] - right_start_ms) > policy.max_anchor_shift_ms
            or abs(pred_right[1] - right_end_ms) > policy.max_anchor_shift_ms
        ):
            return "anchor-shift-over-limit", ()
        if pred_right[1] - pred_right[0] < policy.min_token_ms:
            return "revised-anchor-too-short", ()
        if _speech_overlap_ms(pred_right[0], pred_right[1], speech) <= 0:
            return "revised-anchor-speech-absent", ()
        item_r = returned[cw.right_anchor_pos]
        assert item_r.start_s is not None and item_r.end_s is not None
        revisions.append(
            _AnchorRevisionSpec(
                role="right",
                eff_index=cand.right_eff_index,
                eff_unit=cand.right_eff,
                raw_unit=cand.right_raw,
                new_start_ms=pred_right[0],
                new_end_ms=pred_right[1],
                local_start_s=item_r.start_s,
                local_end_s=item_r.end_s,
            )
        )
    else:
        if abs(pred_right[0] - right_start_ms) > tol or abs(pred_right[1] - right_end_ms) > tol:
            return "anchor-drift-over-tolerance", ()

    return None, tuple(revisions)


def _verify_alignment_window(
    expected_tokens: tuple[str, ...],
    returned: tuple[LocalTimedUnit, ...],
    offset_s: float,
    window_start_ms: int,
    window_end_ms: int,
    left_eff: EffectiveUnit,
    right_eff: EffectiveUnit,
    left_anchor_pos: int,
    right_anchor_pos: int,
    outer_anchors: tuple[tuple[int, EffectiveUnit], ...],
    policy: RecoveryPolicy,
    speech: tuple[tuple[int, int], ...] | None,
) -> str | None:
    if len(returned) != len(expected_tokens):
        return "token-sequence-mismatch"
    if tuple(item.text for item in returned) != expected_tokens:
        return "token-sequence-mismatch"
    if tuple(lexical_chars(item.text) for item in returned) != tuple(lexical_chars(t) for t in expected_tokens):
        return "token-sequence-mismatch"

    intervals: list[tuple[int, int]] = []
    for item in returned:
        if (
            item.start_s is None
            or item.end_s is None
            or not isfinite(item.start_s)
            or not isfinite(item.end_s)
            or item.start_s < 0.0
            or item.end_s <= item.start_s
        ):
            return "invalid-or-out-of-window-interval"
        start_ms = round((offset_s + item.start_s) * 1000)
        end_ms = round((offset_s + item.end_s) * 1000)
        if not (window_start_ms <= start_ms < end_ms <= window_end_ms):
            return "invalid-or-out-of-window-interval"
        intervals.append((start_ms, end_ms))

    for prev, curr in zip(intervals, intervals[1:]):
        if prev[1] > curr[0]:
            return "non-monotonic-or-overlapping-returned-intervals"

    left_start_ms, left_end_ms = left_eff.timing.start_ms, left_eff.timing.end_ms
    right_start_ms, right_end_ms = right_eff.timing.start_ms, right_eff.timing.end_ms
    pred_left, pred_right = intervals[left_anchor_pos], intervals[right_anchor_pos]
    tol = policy.anchor_tolerance_ms
    if (
        abs(pred_left[0] - left_start_ms) > tol
        or abs(pred_left[1] - left_end_ms) > tol
        or abs(pred_right[0] - right_start_ms) > tol
        or abs(pred_right[1] - right_end_ms) > tol
    ):
        return "anchor-drift-over-tolerance"

    for pos, eff in outer_anchors:
        pred = intervals[pos]
        if abs(pred[0] - eff.timing.start_ms) > tol or abs(pred[1] - eff.timing.end_ms) > tol:
            return "context-anchor-drift-over-tolerance"

    for start_ms, end_ms in intervals[left_anchor_pos + 1 : right_anchor_pos]:
        if end_ms - start_ms < policy.min_token_ms:
            return "recovered-token-too-short"
        if start_ms < left_end_ms or end_ms > right_start_ms:
            return "recovered-token-outside-original-gap"
        if speech is not None and policy.require_speech_when_available:
            if _speech_overlap_ms(start_ms, end_ms, speech) <= 0:
                return "recovered-token-speech-absent"

    return None


def _verify_candidate_alignment(
    cand: _CandidateGroup,
    returned: tuple[LocalTimedUnit, ...],
    offset_s: float,
    policy: RecoveryPolicy,
    speech: tuple[tuple[int, int], ...] | None,
) -> str | None:
    return _verify_alignment_window(
        cand.expected_tokens,
        returned,
        offset_s,
        cand.left_eff.timing.start_ms,
        cand.right_eff.timing.end_ms,
        cand.left_eff,
        cand.right_eff,
        0,
        len(cand.expected_tokens) - 1,
        (),
        policy,
        speech,
    )


def recover_from_audio(
    artifact: AcousticArtifact,
    audio: AudioSource,
    config: AppConfig,
    config_base: Path,
    *,
    policy: RecoveryPolicy = RecoveryPolicy(),
) -> AcousticArtifact:
    """Validate audio identity and runtime manifest, then run local-only ForcedAligner recovery."""
    import numpy as np

    if AudioReference.from_audio(audio) != artifact.audio:
        raise ValueError("recovery requires the original normalized audio asset")
    runtime = resolve_recovery_runtime(artifact, config, config_base)
    with wave.open(str(audio.path), "rb") as wav:
        waveform = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768
    speech = _extract_speech_intervals(artifact)
    eligible, _, _, _ = _screen_groups(artifact, policy, speech)
    edge_eligible, _ = _screen_edge_groups(artifact, policy, speech)
    if not eligible and not edge_eligible:
        return recover_artifact(
            artifact,
            waveform,
            lambda *_args: (),
            policy=policy,
            runtime_metadata=runtime.to_dict(),
        )
    with open_qwen_aligner(runtime) as aligner:
        return recover_artifact(
            artifact,
            waveform,
            aligner,
            policy=policy,
            runtime_metadata=runtime.to_dict(),
        )
