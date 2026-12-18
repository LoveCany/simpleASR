"""Adapter construction is the boundary where heavyweight backends may load."""

from pathlib import Path

from ..config import AppConfig
from ..execution import ExecutionPlan, report_ignored_options, resolve_execution_plan
from .base import ASRAdapter, ProgressCallback


def create_adapter_for_plan(plan: ExecutionPlan, progress: ProgressCallback | None = None) -> ASRAdapter:
    report_ignored_options(plan)
    if plan.capability.adapter_family == "whisper" and plan.capability.backend_variant is not None:
        from .whisper import FasterWhisperAdapter

        return FasterWhisperAdapter(plan.capability.backend_variant, plan)
    if plan.capability.adapter_family == "qwen":
        from .qwen import Qwen3ASRAdapter

        return Qwen3ASRAdapter(plan, progress=progress)
    raise ValueError(f"unsupported engine route: {plan.capability.name}")


def create_adapter(config: AppConfig, base: Path, progress: ProgressCallback | None = None) -> ASRAdapter:
    """Compatibility entry point for callers providing an unresolved config."""
    return create_adapter_for_plan(resolve_execution_plan(config, base), progress)
