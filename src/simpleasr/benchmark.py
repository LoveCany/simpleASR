"""Local repeatable planning and artifact diagnostics (no network/model weights needed for planning)."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from unicodedata import category, normalize

from simpleasr.artifacts import AcousticArtifact, load_artifact
from simpleasr.chunking import ChunkPlan, plan_contiguous_chunks, plan_legacy_chunks
from simpleasr.media import open_media
from simpleasr.speech import VadPolicy, detect_speech
from simpleasr.timeline import SampleRange


def normalized_text(text: str) -> str:
    return "".join(c for c in normalize("NFKC", text) if not c.isspace() and not category(c).startswith("P"))


def edit_distance(reference: str, hypothesis: str) -> int:
    """Myers bit-vector Levenshtein distance, exact for long Unicode transcripts."""
    if not reference:
        return len(hypothesis)
    masks: dict[str, int] = {}
    for i, char in enumerate(reference):
        masks[char] = masks.get(char, 0) | (1 << i)
    mask = (1 << len(reference)) - 1
    last = 1 << (len(reference) - 1)
    positive, negative = mask, 0
    score = len(reference)
    for char in hypothesis:
        equal = masks.get(char, 0)
        xv = equal | negative
        xh = (((equal & positive) + positive) ^ positive) | equal
        ph = negative | ~(xh | positive)
        mh = positive & xh
        score += int(bool(ph & last)) - int(bool(mh & last))
        ph = (ph << 1) | 1
        mh <<= 1
        positive = (mh | ~(xv | ph)) & mask
        negative = (ph & xv) & mask
    return score


def summarize_artifact(artifact: AcousticArtifact, reference: str | None = None) -> dict:
    raw = artifact.raw_spans or ()
    raw_count = sum(len(span.units) for span in raw)
    issues = Counter(issue.code for issue in artifact.issues)
    unprojected = issues["unprojected-timing"]
    text = normalized_text(artifact.text)
    refinement = artifact.to_transcript().metadata.get("refinement")
    refinement_counts = None
    if isinstance(refinement, dict):
        refinement_counts = {}
        for key in ("changes", "unresolved"):
            entries = refinement.get(key)
            if isinstance(entries, list):
                refinement_counts[key] = dict(
                    Counter(c["kind"] for c in entries if isinstance(c, dict) and isinstance(c.get("kind"), str))
                )
    reference_count = None
    cer = None
    if reference is not None:
        ref = normalized_text(reference)
        if not ref:
            raise ValueError("reference is empty after normalization")
        reference_count = len(ref)
        cer = edit_distance(ref, text) / reference_count
    return {
        "source_id": artifact.audio.source_id,
        "audio_id": artifact.audio.audio_id,
        "duration_s": float(artifact.audio.timeline.duration_s),
        "engine": artifact.engine,
        "chunks": len(raw),
        "cut_reasons": dict(Counter(span.cut_reason for span in raw if span.cut_reason)),
        "raw_units": raw_count,
        "effective_units": len(artifact.effective_units),
        "unprojected_rate": unprojected / raw_count if raw_count else None,
        "recognized_normalized_chars": len(text),
        "span_diagnostics": [
            {
                "span_id": span.id,
                "source_range_samples": [span.window.core.start, span.window.core.end] if span.window else None,
                "normalized_chars": len(normalized_text(span.text)),
                "raw_units": len(span.units),
            }
            for span in raw
        ],
        "issues": dict(issues),
        "refinement": refinement_counts,
        "reference_chars": reference_count,
        "cer": cer,
    }


def summarize_plan(plan: ChunkPlan, speech: tuple[SampleRange, ...]) -> dict:
    rate = plan.timeline.sample_rate
    cuts = [chunk.window.core.end for chunk in plan.chunks[:-1]]
    # This is the cut's intersection with VAD-estimated padded speech, not
    # manually verified acoustic ground truth.
    in_speech = sum(any(span.start < cut < span.end for span in speech) for cut in cuts)
    return {
        "chunks": len(plan.chunks),
        "cut_reasons": dict(Counter(chunk.cut_reason for chunk in plan.chunks)),
        "cuts_in_vad_speech": in_speech,
        "total_internal_cuts": len(cuts),
        "min_source_s": min(chunk.window.core.count for chunk in plan.chunks) / rate,
        "max_model_input_s": max(chunk.window.model_sample_count for chunk in plan.chunks) / rate,
        "padding_samples": sum(chunk.window.padding_after for chunk in plan.chunks),
        "cut_samples": cuts,
    }


def inspect_plans(source: Path, targets: list[float], search: float, preferred_pause_ms: int = 0) -> dict:
    from qwen_asr.inference.utils import MAX_FORCE_ALIGN_INPUT_SECONDS, normalize_audios, split_audio_into_chunks

    with open_media(source) as media:
        audio = media.decode_audio()
        wave = normalize_audios(str(audio.path))[0]
        rate = audio.timeline.sample_rate
        evidence = detect_speech(audio.audio_id, audio.timeline, wave)
        speech = evidence.speech_ranges(VadPolicy())
        legacy = split_audio_into_chunks(wav=wave, sr=rate, max_chunk_sec=170, search_expand_sec=5, min_window_ms=100)
        plans = {
            "legacy-170": summarize_plan(
                plan_legacy_chunks(audio.audio_id, audio.timeline, wave, legacy, MAX_FORCE_ALIGN_INPUT_SECONDS), speech
            )
        }
        for target in targets:
            for strategy in ("fixed", "vad-guided"):
                plan = plan_contiguous_chunks(
                    audio.audio_id,
                    audio.timeline,
                    wave,
                    target_s=target,
                    search_s=search if strategy == "vad-guided" else 0,
                    hard_limit_s=MAX_FORCE_ALIGN_INPUT_SECONDS,
                    speech_ranges=speech if strategy == "vad-guided" else None,
                    preferred_pause_ms=preferred_pause_ms if strategy == "vad-guided" else 0,
                )
                plans[f"{strategy}-{target:g}"] = summarize_plan(plan, speech)
        return {
            "source": str(source),
            "audio_id": audio.audio_id,
            "duration_s": float(audio.timeline.duration_s),
            "sample_rate": rate,
            "speech_ranges": len(speech),
            "vad_estimated_speech_share": sum(span.count for span in speech) / audio.timeline.sample_count,
            "vad_policy": {"threshold": 0.35, "min_speech_ms": 0, "min_silence_ms": 100, "speech_pad_ms": 40},
            "search_s": search,
            "preferred_pause_ms": preferred_pause_ms,
            "plans": plans,
        }


def configure_parser(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="benchmark_command", required=True)
    plans = commands.add_parser("plan", help="inspect candidate cuts without loading ASR weights")
    plans.add_argument("inputs", type=Path, nargs="+")
    plans.add_argument("--targets", type=float, nargs="+", default=[30, 60])
    plans.add_argument("--search-s", type=float, default=5)
    plans.add_argument("--preferred-pause-ms", type=int, default=0)
    compare = commands.add_parser("compare", help="summarize previously exported acoustic artifacts")
    compare.add_argument("inputs", type=Path, nargs="+")
    compare.add_argument("--reference", type=Path, help="human reference text for the same source")
    compare.add_argument("--html", type=Path, help="write a static comparison report")
    compare.add_argument("--media", type=Path, help="original input; attach normalized WAV and VAD diagnostics")
    compare.add_argument("--reviews", type=Path, nargs="+", help="matching review JSONs in artifact order")
    for command in (plans, compare):
        command.add_argument("-o", "--output", type=Path)


def run(args: argparse.Namespace) -> int:
    if args.benchmark_command == "plan":
        result = []
        for source in args.inputs:
            print(f"Planning {source.name}", flush=True)
            result.append(inspect_plans(source, args.targets, args.search_s, args.preferred_pause_ms))
    else:
        artifacts = [load_artifact(path) for path in args.inputs]
        if len({a.audio.audio_id for a in artifacts}) != 1:
            raise ValueError("compare requires artifacts of the same normalized audio asset")
        reference = args.reference.read_text(encoding="utf-8-sig") if args.reference else None
        result = [
            {"artifact": str(path), **summarize_artifact(artifact, reference)}
            for path, artifact in zip(args.inputs, artifacts, strict=True)
        ]
        if args.media or args.reviews:
            if not args.html:
                raise ValueError("--media and --reviews require --html")
        if args.html:
            from .comparison import build_comparison, companion_review, load_run, prepare_audio, write_comparison_html

            if args.html.suffix.lower() != ".html":
                raise ValueError("--html must have an .html extension")
            if args.reviews and len(args.reviews) != len(artifacts):
                raise ValueError("--reviews must supply one review per artifact")
            review_paths = args.reviews or [companion_review(p) for p in args.inputs]
            protected = {p.resolve() for p in [*args.inputs, *review_paths, args.media, args.reference] if p}
            audio_output = args.html.with_suffix(".audio.wav") if args.media else None
            outputs = [p.resolve() for p in (args.html, audio_output, args.output) if p]
            if len(set(outputs)) != len(outputs) or set(outputs) & protected:
                raise ValueError("comparison output paths must be distinct from inputs and each other")
            runs = [
                load_run(p, a, r if args.reviews else None)
                for p, a, r in zip(args.inputs, artifacts, review_paths, strict=True)
            ]
            if len(runs) < 2 or any(r.artifact.audio != runs[0].artifact.audio for r in runs):
                raise ValueError("HTML compare requires at least two runs of the same normalized audio asset")
            audio_url, speech = (
                prepare_audio(args.media, artifacts[0].audio, audio_output) if args.media else (None, None)
            )
            report = build_comparison(runs, speech, reference)
            write_comparison_html(args.html, report, audio_url)
            print(f"Created {args.html} ({len(report['groups'])} groups, {len(report['anomalies'])} review candidates)")
            if not args.output:
                return 0
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    configure_parser(parser)
    try:
        raise SystemExit(run(parser.parse_args()))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
