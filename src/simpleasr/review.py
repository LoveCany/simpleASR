from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .config import SubtitleConfig
from .types import Cue, Transcript

SCHEMA = "simpleasr.review.v1"


def build_review(source: Path, transcript: Transcript, cues: list[Cue], config: SubtitleConfig) -> dict:
    return {
        "schema": SCHEMA,
        "source": str(source.resolve()),
        "transcript": transcript.to_dict(),
        "constraints": {
            "language": transcript.language,
            "max_chars_per_line": config.max_chars_per_line,
            "max_lines": config.max_lines,
            "instruction": "Edit cues only. Preserve meaning and unit_ids; align times to referenced units.",
        },
        "cues": [{"id": i + 1, **asdict(cue), "unit_ids": list(cue.unit_ids)} for i, cue in enumerate(cues)],
    }


def write_review(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")


def load_review(path: Path) -> tuple[list[Cue], str]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != SCHEMA or not isinstance(document.get("cues"), list):
        raise ValueError(f"not a {SCHEMA} document")
    cues = [
        Cue(
            int(item["start_ms"]),
            int(item["end_ms"]),
            str(item["text"]),
            tuple(int(v) for v in item.get("unit_ids", [])),
        )
        for item in document["cues"]
    ]
    previous = -1
    for cue in cues:
        if cue.start_ms < previous:
            raise ValueError("review cues must be ordered and non-overlapping")
        previous = cue.end_ms
    return cues, Path(document.get("source", "simpleASR")).stem
