import logging
from collections import Counter
from pathlib import Path

from .adapters import create_adapter_for_plan
from .adapters.base import ProgressCallback
from .artifacts import AudioReference, write_artifact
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
    *,
    acoustic_json: Path | None = None,
) -> tuple[int, str]:
    if acoustic_json is not None and acoustic_json.resolve() in {
        path.resolve() for path in (source, output, review_json) if path is not None
    }:
        raise ValueError("acoustic JSON must have a separate path from input, ASS and review")
    plan = resolve_execution_plan(config, config_base)
    adapter = create_adapter_for_plan(plan, progress)
    config = plan.config
    with open_media(source) as media:
        audio = media.decode_audio()
        artifact = adapter.transcribe_artifact(audio, progress)
        if artifact.audio != AudioReference.from_audio(audio):
            raise ValueError("acoustic artifact does not match the current audio asset")
        if acoustic_json is not None:
            write_artifact(acoustic_json, artifact)
        artifact.require_renderable()
        issues = Counter(issue.code for issue in artifact.issues)
        if issues:
            logging.getLogger(__name__).warning("Acoustic QA: %s", dict(issues))
        transcript = artifact.to_transcript()
    cues = transcript_to_cues(transcript, config.subtitle)
    if review_json:
        write_review(review_json, build_review(source, transcript, cues, config.subtitle))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_ass(cues, config.subtitle, source.stem), encoding="utf-8-sig")
    return len(cues), adapter.device
