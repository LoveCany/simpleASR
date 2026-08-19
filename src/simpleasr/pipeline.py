from pathlib import Path

from .adapters import create_adapter
from .adapters.base import ProgressCallback
from .config import AppConfig
from .media import normalized_audio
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
    adapter = create_adapter(config, config_base, progress)
    with normalized_audio(source.resolve()) as audio:
        transcript = adapter.transcribe(audio, progress)
    cues = transcript_to_cues(transcript, config.subtitle)
    if review_json:
        write_review(review_json, build_review(source, transcript, cues, config.subtitle))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_ass(cues, config.subtitle, source.stem), encoding="utf-8-sig")
    return len(cues), adapter.device
