import logging
from collections import Counter
from pathlib import Path

from .adapters import create_adapter_for_plan
from .adapters.base import ProgressCallback
from .artifacts import AudioReference, load_artifact, write_artifact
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
    refine: bool = False,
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
        if refine:
            from .refinement import refine_from_audio

            artifact = refine_from_audio(artifact, audio)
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


def replay_refinement(
    original: Path,
    source: Path,
    output: Path,
    acoustic_json: Path,
    config: AppConfig,
    review_json: Path | None = None,
) -> int:
    """Replay the experimental refinement without loading either ASR model."""
    from .refinement import refine_from_audio

    outputs = [p.resolve() for p in (output, acoustic_json, review_json) if p is not None]
    if len(set(outputs)) != len(outputs) or set(outputs) & {original.resolve(), source.resolve()}:
        raise ValueError("refinement output paths must be distinct from input artifacts and media")
    artifact = load_artifact(original)
    with open_media(source) as media:
        refined = refine_from_audio(artifact, media.decode_audio())
    write_artifact(acoustic_json, refined)
    refined.require_renderable()
    transcript = refined.to_transcript()
    cues = transcript_to_cues(transcript, config.subtitle)
    if review_json:
        write_review(review_json, build_review(source, transcript, cues, config.subtitle))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_ass(cues, config.subtitle, source.stem), encoding="utf-8-sig")
    return len(cues)


def replay_recovery(
    original: Path,
    source: Path,
    output: Path,
    acoustic_json: Path,
    config: AppConfig,
    config_base: Path,
    review_json: Path | None = None,
    *,
    config_path: Path | None = None,
    anchor_tolerance_ms: int | None = None,
    context_tokens: int | None = None,
    max_anchor_shift_ms: int | None = None,
    edge_anchor_revision: bool = False,
) -> tuple[int, dict[str, object]]:
    """Replay opt-in targeted ForcedAligner recovery without rerunning ASR."""
    from .recovery import RecoveryPolicy, recover_from_audio

    protected = {original.resolve(), source.resolve()}
    if config_path is not None:
        protected.add(config_path.resolve())
    outputs = [p.resolve() for p in (output, acoustic_json, review_json) if p is not None]
    if len(set(outputs)) != len(outputs) or set(outputs) & protected:
        raise ValueError("recovery output paths must be distinct from input artifact, media, config, and each other")
    for path in outputs:
        if path.exists():
            raise ValueError(f"recovery output already exists: {path}")
    policy_kwargs: dict[str, int | bool] = {}
    if anchor_tolerance_ms is not None:
        policy_kwargs["anchor_tolerance_ms"] = anchor_tolerance_ms
    if context_tokens is not None:
        policy_kwargs["context_tokens"] = context_tokens
    if max_anchor_shift_ms is not None:
        policy_kwargs["max_anchor_shift_ms"] = max_anchor_shift_ms
    if edge_anchor_revision:
        policy_kwargs["edge_anchor_revision"] = True
    policy = RecoveryPolicy(**policy_kwargs)
    artifact = load_artifact(original)
    with open_media(source) as media:
        recovered = recover_from_audio(artifact, media.decode_audio(), config, config_base, policy=policy)
    write_artifact(acoustic_json, recovered)
    recovered.require_renderable()
    transcript = recovered.to_transcript()
    cues = transcript_to_cues(transcript, config.subtitle)
    if review_json:
        write_review(review_json, build_review(source, transcript, cues, config.subtitle))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_ass(cues, config.subtitle, source.stem), encoding="utf-8-sig")
    return len(cues), recovered.to_transcript().metadata["recovery"]["summary"]
