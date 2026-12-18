from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from .config import ENGINE_NAMES, load_config
from .cuda import configure_cuda_dlls
from .download import REPOSITORIES, download_models
from .pipeline import transcribe_to_ass
from .review import load_review
from .subtitles import render_ass

_PROGRESS_LABELS = {
    "load-qwen-models": "Loading Qwen models",
    "split-audio": "Splitting audio",
    "qwen-transcribe": "Qwen transcription",
    "qwen-align": "Forced alignment",
}


def _format_duration(seconds: float) -> str:
    value = max(0, round(seconds))
    hours, remainder = divmod(value, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def print_progress(
    stage: str,
    current: int,
    total: int,
    processed_s: float | None = None,
    total_s: float | None = None,
) -> None:
    label = _PROGRESS_LABELS.get(stage, stage)
    if processed_s is not None and total_s:
        percent = round(processed_s * 100 / total_s)
        audio = f"{_format_duration(processed_s)} / {_format_duration(total_s)} | "
    else:
        percent = round(current * 100 / total) if total else 100
        audio = ""
    print(f"[{label}] {audio}{current}/{total} ({percent}%)", file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
    from .benchmark import configure_parser

    parser = argparse.ArgumentParser(
        prog="simpleasr", description="Local Japanese ASR to translation-ready ASS subtitles"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    transcribe = commands.add_parser("transcribe", help="transcribe audio/video and create ASS")
    transcribe.add_argument("input", type=Path)
    transcribe.add_argument("-o", "--output", type=Path)
    transcribe.add_argument("-c", "--config", type=Path)
    transcribe.add_argument("--engine", choices=ENGINE_NAMES)
    transcribe.add_argument("--device", help="auto, cpu, cuda:0")
    transcribe.add_argument("--language", help="shared language code, default ja")
    transcribe.add_argument("--context", help="shared vocabulary/context hint")
    transcribe.add_argument(
        "--chunk-strategy", choices=("legacy-low-energy", "fixed", "vad-guided"), help="external Qwen chunking strategy"
    )
    transcribe.add_argument("--chunk-target-s", type=float, help="target seconds for fixed or VAD chunking")
    transcribe.add_argument("--chunk-search-s", type=float, help="VAD boundary search radius in seconds")
    transcribe.add_argument("--review-json", type=Path, help="export AI-editable transcript/cue document")
    transcribe.add_argument("--acoustic-json", type=Path, help="export raw and effective acoustic evidence")
    download = commands.add_parser("download-models", help="download complete Hugging Face snapshots")
    download.add_argument("--engine", choices=(*REPOSITORIES.keys(), "all"), required=True)
    download.add_argument("--dir", type=Path, default=Path("models"))
    download.add_argument("--revision", default="main")
    render = commands.add_parser("render-review", help="render an edited review JSON to ASS")
    render.add_argument("input", type=Path)
    render.add_argument("-o", "--output", type=Path, required=True)
    render.add_argument("-c", "--config", type=Path)
    commands.add_parser("doctor", help="check runtime dependencies")
    configure_parser(commands.add_parser("benchmark", help="compare acoustic artifacts and create offline reports"))
    return parser


def doctor() -> int:
    print(f"Python: {sys.version.split()[0]}")
    print(f"FFmpeg: {shutil.which('ffmpeg') or 'NOT FOUND'}")
    for module in ("faster_whisper", "qwen_asr", "torch"):
        try:
            imported = __import__(module)
            print(f"{module}: {getattr(imported, '__version__', 'installed')}")
        except ImportError:
            print(f"{module}: NOT INSTALLED")
    if sys.platform == "win32":
        print(f"CUDA 12 DLL directories: {len(configure_cuda_dlls())}")
    return 0


def run(args: argparse.Namespace) -> int:
    if args.command == "benchmark":
        from .benchmark import run as run_benchmark

        return run_benchmark(args)
    if args.command == "doctor":
        return doctor()
    if args.command == "download-models":
        for path in download_models(args.dir.resolve(), args.engine, args.revision):
            print(f"Downloaded: {path}")
        return 0
    config, base = load_config(getattr(args, "config", None))
    if args.command == "render-review":
        cues, title = load_review(args.input.resolve())
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(render_ass(cues, config.subtitle, title), encoding="utf-8-sig")
        print(f"Created {output} ({len(cues)} cues)")
        return 0
    if args.engine:
        config.engine = args.engine
    if args.device:
        config.inference.device = args.device
    if args.language:
        config.inference.language = args.language
    if args.context is not None:
        config.inference.context = args.context
    if args.chunk_strategy is not None:
        config.chunking.strategy = args.chunk_strategy
    if args.chunk_target_s is not None:
        config.chunking.target_s = args.chunk_target_s
    if args.chunk_search_s is not None:
        config.chunking.search_s = args.chunk_search_s
    output = (args.output or args.input.with_suffix(".ass")).resolve()
    if args.acoustic_json and args.acoustic_json.resolve() == (args.config or Path("config.json")).resolve():
        raise ValueError("acoustic JSON must not overwrite the configuration file")
    artifact_options = {"acoustic_json": args.acoustic_json.resolve()} if args.acoustic_json else {}
    count, device = transcribe_to_ass(
        args.input,
        output,
        config,
        base,
        args.review_json.resolve() if args.review_json else None,
        print_progress,
        **artifact_options,
    )
    print(f"Created {output} ({count} cues, engine={config.engine}, device={device})")
    return 0


def main() -> None:
    try:
        raise SystemExit(run(build_parser().parse_args()))
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
