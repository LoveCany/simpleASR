"""Offline comparison data for benchmark reports; never modifies inference artifacts."""

from __future__ import annotations

import json
import shutil
import wave
from dataclasses import dataclass
from difflib import SequenceMatcher
from importlib.resources import files
from math import ceil
from pathlib import Path
from urllib.parse import quote

from .artifacts import AcousticArtifact, AudioReference
from .benchmark import normalized_text, summarize_artifact
from .config import SubtitleConfig
from .media import open_media
from .review import load_review
from .speech import VadPolicy, detect_speech
from .subtitles import transcript_to_cues
from .types import Cue, TimedUnit

Interval = tuple[int, int]


@dataclass(frozen=True)
class ComparisonRun:
    label: str
    artifact: AcousticArtifact
    cues: tuple[Cue, ...]
    cue_source: str


def companion_review(path: Path) -> Path:
    return path.with_name(path.name.removesuffix(".acoustic.json") + ".review.json")


def load_run(path: Path, artifact: AcousticArtifact, review: Path | None = None) -> ComparisonRun:
    candidate = review or companion_review(path)
    if review is not None or candidate.is_file():
        document = json.loads(candidate.read_text(encoding="utf-8-sig"))
        if document.get("transcript") != artifact.to_transcript().to_dict():
            raise ValueError(f"review transcript does not match acoustic artifact: {candidate}")
        cues, _ = load_review(candidate)
        source = "Review: " + candidate.name
    else:
        cues = [] if artifact.render_error else transcript_to_cues(artifact.to_transcript(), SubtitleConfig())
        source = "Reconstructed with default subtitle settings (no matching review)"
    return ComparisonRun(path.name.removesuffix(".acoustic.json"), artifact, tuple(cues), source)


def merge_intervals(intervals: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def coverage_bins(intervals: list[Interval], duration_ms: int, bin_ms: int) -> list[float]:
    bins = [0.0] * ceil(duration_ms / bin_ms)
    for start, end in merge_intervals([(max(0, s), min(duration_ms, e)) for s, e in intervals]):
        for i in range(start // bin_ms, (end - 1) // bin_ms + 1):
            left, right = i * bin_ms, min(duration_ms, (i + 1) * bin_ms)
            bins[i] += (min(right, end) - max(left, start)) / (right - left)
    return [round(v, 3) for v in bins]


def overlap_groups(runs: list[ComparisonRun]) -> list[list[list[Cue]]]:
    """Connected components of positive interval overlap, not ordinal cue matches."""
    items = sorted((c.start_ms, c.end_ms, i, j) for i, run in enumerate(runs) for j, c in enumerate(run.cues))
    groups: list[list[list[Cue]]] = []
    right = -1
    for start, end, run, cue in items:
        if start >= right:
            groups.append([[] for _ in runs])
            right = end
        else:
            right = max(right, end)
        groups[-1][run].append(runs[run].cues[cue])
    return groups


def diff_parts(base: str, other: str) -> list[tuple[str, str]]:
    if base == other:
        return [("equal", other)]
    if max(len(base), len(other)) > 4000:
        return [("delete", base), ("insert", other)]
    parts = []
    for tag, a, b, c, d in SequenceMatcher(None, base, other, autojunk=False).get_opcodes():
        if tag in ("delete", "replace"):
            parts.append(("delete", base[a:b]))
        if tag in ("equal", "insert", "replace"):
            parts.append(("equal" if tag == "equal" else "insert", other[c:d]))
    return parts


def percentile(values: list[int], p: float) -> int | None:
    return sorted(values)[max(0, ceil(len(values) * p) - 1)] if values else None


def _timing_summary(values: list[int]) -> dict:
    absolute = [abs(v) for v in values]
    return {
        "n": len(values),
        "p50": percentile(absolute, 0.5),
        "p90": percentile(absolute, 0.9),
        "p95": percentile(absolute, 0.95),
        "hist": [
            sum(v < -500 for v in values),
            sum(-500 <= v < -100 for v in values),
            sum(-100 <= v <= 100 for v in values),
            sum(100 < v <= 500 for v in values),
            sum(v > 500 for v in values),
        ],
    }


def _range(cues: list[Cue]) -> Interval | None:
    return (min(c.start_ms for c in cues), max(c.end_ms for c in cues)) if cues else None


def match_timed_units(anchor: AcousticArtifact, other: AcousticArtifact) -> list[tuple[TimedUnit, TimedUnit]]:
    """Conservative, order-preserving exact-text anchors, not acoustic ground truth.

    Require a matching sequence with context and reject matches farther than 2.5 s
    by unit midpoint, so repeated Japanese backchannels are less likely to match.
    """

    def entries(artifact: AcousticArtifact) -> list[tuple[str, TimedUnit, str]]:
        return [
            (normalized_text(u.timing.text), u.timing, u.granularity)
            for u in artifact.effective_units
            if normalized_text(u.timing.text)
        ]

    left, right = entries(anchor), entries(other)
    matcher = SequenceMatcher(None, [(t, g) for t, _, g in left], [(t, g) for t, _, g in right])
    pairs = []
    for a, b, size in matcher.get_matching_blocks():
        if sum(len(t) for t, _, _ in left[a : a + size]) < 4:
            continue
        for (_, x, _), (_, y, _) in zip(left[a : a + size], right[b : b + size], strict=True):
            if abs((x.start_ms + x.end_ms) - (y.start_ms + y.end_ms)) <= 5000:
                pairs.append((x, y))
    return pairs


def build_comparison(
    runs: list[ComparisonRun], speech: list[Interval] | None = None, reference: str | None = None
) -> dict:
    if len(runs) < 2 or any(run.artifact.audio != runs[0].artifact.audio for run in runs):
        raise ValueError("HTML compare requires at least two runs of the same normalized audio asset")
    duration = round(float(runs[0].artifact.audio.timeline.duration_s) * 1000)
    if duration <= 0:
        raise ValueError("Cannot compare empty audio")
    bin_ms = max(1000, ceil(duration / 1200 / 1000) * 1000)
    run_data = []
    for run in runs:
        rate = run.artifact.audio.timeline.sample_rate
        cue_intervals = [(c.start_ms, c.end_ms) for c in run.cues]
        summary = summarize_artifact(run.artifact, reference)
        covered = merge_intervals([(max(0, s), min(duration, e)) for s, e in cue_intervals])
        run_data.append(
            {
                "label": run.label,
                "cue_source": run.cue_source,
                "summary": summary,
                "cue_count": len(run.cues),
                "coverage": coverage_bins(cue_intervals, duration, bin_ms),
                "coverage_rate": sum(e - s for s, e in covered) / duration,
                "raw_text": run.artifact.text,
                "cuts": [
                    round(s.window.core.end * 1000 / rate)
                    for s in run.artifact.raw_spans or ()
                    if s.window and s.window.core.end < run.artifact.audio.timeline.sample_count
                ],
                "manifest": run.artifact.to_dict()["manifest"],
            }
        )
    groups, anomalies = [], []
    deltas = [([], []) for _ in runs]
    for index, group in enumerate(overlap_groups(runs)):
        ranges = [_range(cues) for cues in group]
        start = min(r[0] for r in ranges if r)
        end = max(r[1] for r in ranges if r)
        exact = ["\n".join(c.text for c in cues) for cues in group]
        norm = [normalized_text(text) for text in exact]
        text_diff = len(set(norm)) > 1
        subtitle_diff = len({tuple(c.text for c in cues) for cues in group}) > 1
        missing = [i for i, cues in enumerate(group) if not cues]
        offsets = [None] * len(runs)
        for i in range(1, len(runs)):
            if norm[0] and norm[0] == norm[i] and ranges[0] and ranges[i]:
                ds, de = ranges[i][0] - ranges[0][0], ranges[i][1] - ranges[0][1]
                deltas[i][0].append(ds)
                deltas[i][1].append(de)
                offsets[i] = [ds, de]
        timing_diff = any(pair and max(map(abs, pair)) > 100 for pair in offsets)
        groups.append(
            {
                "id": index,
                "start": start,
                "end": end,
                "text_diff": text_diff,
                "subtitle_diff": subtitle_diff,
                "timing_diff": timing_diff,
                "cells": [
                    {
                        "cues": [[c.start_ms, c.end_ms, c.text] for c in cues],
                        "delta": offsets[i],
                        "norm": diff_parts(norm[0], norm[i]),
                        "exact": diff_parts(exact[0], exact[i]),
                    }
                    for i, cues in enumerate(group)
                ],
            }
        )
        if missing and end - start >= 800:
            anomalies.append(
                {
                    "start": start,
                    "end": end,
                    "group": index,
                    "priority": 100 + min(90, (end - start) / 1000),
                    "label": "Missing comparable subtitle",
                    "detail": ", ".join(runs[i].label for i in missing),
                }
            )
        elif text_diff:
            anomalies.append(
                {
                    "start": start,
                    "end": end,
                    "group": index,
                    "priority": 60,
                    "label": "Text disagreement",
                    "detail": "Normalized timed text differs",
                }
            )
        elif timing_diff:
            anomalies.append(
                {
                    "start": start,
                    "end": end,
                    "group": index,
                    "priority": 40,
                    "label": "Group timing disagreement",
                    "detail": "Matched text, edge differs by >100 ms",
                }
            )
    # Long runs of differing subtitle coverage are visible even when individual cues are short.
    for i, run in enumerate(run_data):
        gaps = []
        for j, fraction in enumerate(run["coverage"]):
            if fraction < 0.05 and any(other["coverage"][j] >= 0.25 for k, other in enumerate(run_data) if k != i):
                gaps.append((j * bin_ms, min(duration, (j + 1) * bin_ms)))
        for start, end in merge_intervals(gaps):
            if end - start >= 2000:
                anomalies.append(
                    {
                        "start": start,
                        "end": end,
                        "group": None,
                        "priority": 150 + (end - start) / 1000,
                        "label": "Coverage gap against other runs",
                        "detail": run["label"],
                    }
                )
    speech_bins = coverage_bins(speech, duration, bin_ms) if speech is not None else None
    for run in runs:
        refinement = run.artifact.to_transcript().metadata.get("refinement")
        if isinstance(refinement, dict) and isinstance(refinement.get("unresolved"), list):
            for item in refinement["unresolved"]:
                if not isinstance(item, dict):
                    continue
                start, end = item.get("start_ms"), item.get("end_ms")
                if type(start) is int and type(end) is int and 0 <= start < end <= duration:
                    anomalies.append(
                        {
                            "start": start,
                            "end": end,
                            "group": None,
                            "priority": 115,
                            "label": "Refinement needs review",
                            "detail": f"{run.label}: {item.get('kind', 'unresolved')}",
                        }
                    )
        invalid = {issue.target for issue in run.artifact.issues if issue.code == "unprojected-timing"}
        rate = run.artifact.audio.timeline.sample_rate
        for span in run.artifact.raw_spans or ():
            if span.window is None:
                continue
            start = round(span.window.core.start * 1000 / rate)
            end = round(span.window.core.end * 1000 / rate)
            chars = len(normalized_text(span.text))
            count = sum(u.id in invalid for u in span.units)
            if count >= 3 and count / len(span.units) >= 0.2:
                anomalies.append(
                    {
                        "start": start,
                        "end": end,
                        "group": None,
                        "priority": 85 + min(count, 40),
                        "label": "Raw timing QA (whole chunk)",
                        "detail": f"{run.label}: {count}/{len(span.units)} unprojected units",
                    }
                )
            if speech is not None:
                speech_ms = sum(max(0, min(end, e) - max(start, s)) for s, e in speech)
                if speech_ms >= 8000 and chars / (speech_ms / 1000) < 0.3:
                    anomalies.append(
                        {
                            "start": start,
                            "end": end,
                            "group": None,
                            "priority": 240 + min(speech_ms / 1000, 180),
                            "label": "Low text density in VAD speech (whole chunk)",
                            "detail": f"{run.label}: {chars} chars / {speech_ms / 1000:.1f}s estimated speech",
                        }
                    )
    if speech is not None:
        for i, run in enumerate(run_data):
            gaps = [
                (j * bin_ms, min(duration, (j + 1) * bin_ms))
                for j, fraction in enumerate(run["coverage"])
                if fraction < 0.05 and speech_bins[j] >= 0.25
            ]
            for start, end in merge_intervals(gaps):
                if end - start >= 2000:
                    anomalies.append(
                        {
                            "start": start,
                            "end": end,
                            "group": None,
                            "priority": 130 + (end - start) / 1000,
                            "label": "VAD speech without subtitle coverage",
                            "detail": run["label"],
                        }
                    )
    unit_timing = []
    for i, run in enumerate(runs):
        pairs = match_timed_units(runs[0].artifact, run.artifact) if i else []
        unit_timing.append(
            {
                "start": _timing_summary([y.start_ms - x.start_ms for x, y in pairs]),
                "end": _timing_summary([y.end_ms - x.end_ms for x, y in pairs]),
            }
        )
        large = sorted(
            pairs, key=lambda xy: -max(abs(xy[1].start_ms - xy[0].start_ms), abs(xy[1].end_ms - xy[0].end_ms))
        )
        for x, y in large[:20]:
            shift = max(abs(y.start_ms - x.start_ms), abs(y.end_ms - x.end_ms))
            if shift <= 500:
                break
            anomalies.append(
                {
                    "start": min(x.start_ms, y.start_ms),
                    "end": max(x.end_ms, y.end_ms),
                    "group": None,
                    "priority": 50 + min(shift / 1000, 10),
                    "label": "Matched timed-unit disagreement",
                    "detail": f"{run.label}: {x.text} / Δ {y.start_ms - x.start_ms:+}–{y.end_ms - x.end_ms:+} ms",
                }
            )
    return {
        "duration": duration,
        "bin_ms": bin_ms,
        "runs": run_data,
        "speech": speech_bins,
        "groups": groups,
        "timing": [{"start": _timing_summary(s), "end": _timing_summary(e)} for s, e in deltas],
        "unit_timing": unit_timing,
        "anomalies": sorted(anomalies, key=lambda a: (-a["priority"], a["start"])),
    }


def prepare_audio(source: Path, expected: AudioReference, output: Path) -> tuple[str, list[Interval]]:
    """Re-decode the exact original asset, then optionally use Silero (no ASR weights)."""
    import numpy as np

    with open_media(source) as media:
        audio = media.decode_audio()
        if AudioReference.from_audio(audio) != expected:
            raise ValueError("--media must be the original input of the compared artifacts")
        with wave.open(str(audio.path), "rb") as wav:
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768
        evidence = detect_speech(audio.audio_id, audio.timeline, samples)
        ranges = evidence.speech_ranges(VadPolicy())
        speech = [
            (round(s.start * 1000 / audio.timeline.sample_rate), round(s.end * 1000 / audio.timeline.sample_rate))
            for s in ranges
        ]
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(audio.path, output)
    return quote(output.name), speech


def write_comparison_html(path: Path, report: dict, audio_url: str | None = None) -> None:
    assets = files("simpleasr").joinpath("report_assets")
    template = assets.joinpath("comparison.html").read_text(encoding="utf-8")
    css = assets.joinpath("comparison.css").read_text(encoding="utf-8")
    js = assets.joinpath("comparison.js").read_text(encoding="utf-8")
    # Escape HTML parser terminators, including model-generated </script> text.
    payload = json.dumps({**report, "audio_url": audio_url}, ensure_ascii=False).replace("<", "\\u003c")
    path.parent.mkdir(parents=True, exist_ok=True)
    html = template.replace("__REPORT_STYLES__", css, 1).replace("__REPORT_SCRIPT__", js, 1)
    path.write_text(html.replace("__REPORT_DATA__", payload, 1), encoding="utf-8")
