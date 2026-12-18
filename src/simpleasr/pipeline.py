from pathlib import Path

from .adapters import create_adapter_for_plan
from .adapters.base import ProgressCallback
from .config import AppConfig
from .execution import resolve_execution_plan
from .media import open_media
from .review import build_review, write_review
from .subtitles import render_ass, transcript_to_cues


def transcribe_to_ass(
    source: Path,
    output: Path,
    config: AppConfig,
    config_base: Path,
    review_json: Path | None = None,
    progress: ProgressCallback | None = None,
) -> tuple[int, str]:
    plan = resolve_execution_plan(config, config_base)
    adapter = create_adapter_for_plan(plan, progress)
    config = plan.config
    with open_media(source) as media:
        audio = media.decode_audio()
        transcript = adapter.transcribe_audio(audio, progress)
    cues = transcript_to_cues(transcript, config.subtitle)
    if review_json:
        write_review(review_json, build_review(source, transcript, cues, config.subtitle))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_ass(cues, config.subtitle, source.stem), encoding="utf-8-sig")
    return len(cues), adapter.device
