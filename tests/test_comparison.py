import json
from pathlib import Path

import pytest

from simpleasr.artifacts import AcousticArtifact, write_artifact
from simpleasr.cli import build_parser, run
from simpleasr.comparison import (
    ComparisonRun,
    build_comparison,
    coverage_bins,
    diff_parts,
    load_run,
    match_timed_units,
    write_comparison_html,
)
from simpleasr.config import SubtitleConfig
from simpleasr.evidence import EvidenceBundle
from simpleasr.media import AudioSource
from simpleasr.review import build_review, write_review
from simpleasr.timeline import AudioTimeline
from simpleasr.types import Cue, TimedUnit, Transcript


def _run(label: str, cues: list[Cue], tmp_path: Path, audio_id: str = "audio") -> ComparisonRun:
    audio = AudioSource("source", audio_id, tmp_path / "tmp.wav", AudioTimeline(16000, 160000))
    units = [TimedUnit(c.text, c.start_ms, c.end_ms) for c in cues]
    transcript = Transcript("test", "Japanese", "".join(c.text for c in cues), units)
    artifact = AcousticArtifact.from_result(audio, transcript, EvidenceBundle(None, tuple(() for _ in units)))
    return ComparisonRun(label, artifact, tuple(cues), "test")


def test_coverage_is_union_and_clipped_to_source() -> None:
    assert coverage_bins([(0, 800), (500, 1200), (1700, 3000)], 2500, 1000) == [1, 0.5, 1]
    assert coverage_bins([(3000, 4000)], 2500, 1000) == [0, 0, 0]


def test_many_to_many_overlap_and_timing_match(tmp_path) -> None:
    first = _run("anchor", [Cue(100, 1500, "こんばんは。"), Cue(4000, 5000, "次")], tmp_path)
    second = _run("alternative", [Cue(300, 800, "こん"), Cue(800, 1700, "ばんは"), Cue(4200, 4900, "次")], tmp_path)
    report = build_comparison([first, second])
    assert len(report["groups"]) == 2
    g = report["groups"][0]
    assert not g["text_diff"] and g["subtitle_diff"] and g["timing_diff"]
    assert len(g["cells"][1]["cues"]) == 2
    assert g["cells"][1]["delta"] == [200, 200]
    assert report["timing"][1]["start"]["p95"] == 200
    assert report["timing"][1]["end"]["n"] == 2


def test_missing_coverage_ranked_and_no_fabricated_timing(tmp_path) -> None:
    zero = _run("missing", [], tmp_path)
    other = _run("other", [Cue(0, 6000, "こんにちは")], tmp_path)
    report = build_comparison([zero, other], [(0, 6000)])
    assert report["runs"][0]["coverage_rate"] == 0
    assert report["anomalies"][0]["label"] == "Coverage gap against other runs"
    assert report["groups"][0]["cells"][1]["delta"] is None
    assert report["timing"][1]["start"]["n"] == 0
    assert report["timing"][1]["start"]["p95"] is None
    with pytest.raises(ValueError, match="same normalized"):
        build_comparison([zero, _run("foreign", [], tmp_path, "foreign")])


def test_timed_unit_matching_requires_text_context_and_nearby_timestamp(tmp_path) -> None:
    first = _run("a", [Cue(0, 500, "こんにちは"), Cue(1000, 1400, "ね")], tmp_path)
    second = _run("b", [Cue(100, 600, "こんにちは"), Cue(8000, 8500, "ね")], tmp_path)
    pairs = match_timed_units(first.artifact, second.artifact)
    assert len(pairs) == 1
    assert pairs[0][1].start_ms - pairs[0][0].start_ms == 100
    report = build_comparison([first, second])
    assert report["unit_timing"][1]["start"]["n"] == 1
    assert report["unit_timing"][1]["start"]["p95"] == 100


def test_review_match_and_report_script_safety(tmp_path) -> None:
    a = _run("a", [Cue(0, 1000, "</script><script>alert(1)</script>")], tmp_path)
    path = tmp_path / "a.acoustic.json"
    write_artifact(path, a.artifact)
    review = tmp_path / "a.review.json"
    document = build_review(tmp_path / "input.wav", a.artifact.to_transcript(), list(a.cues), SubtitleConfig())
    write_review(review, document)
    assert load_run(path, a.artifact).cues == a.cues
    report = build_comparison([a, a])
    target = tmp_path / "report.html"
    write_comparison_html(target, report)
    html = target.read_text(encoding="utf-8")
    assert "__REPORT_DATA__" not in html and "__REPORT_STYLES__" not in html and "__REPORT_SCRIPT__" not in html
    assert "</script><script>alert(1)</script>" not in html
    payload = html.split('<script id="report" type="application/json">', 1)[1].split("</script>", 1)[0]
    assert json.loads(payload)["runs"][0]["raw_text"] == a.artifact.text
    document["transcript"]["text"] = "unrelated"
    write_review(review, document)
    with pytest.raises(ValueError, match="does not match"):
        load_run(path, a.artifact)


def test_diff_and_cli_report_without_media(tmp_path) -> None:
    assert diff_parts("abc", "adc") == [("equal", "a"), ("delete", "b"), ("insert", "d"), ("equal", "c")]
    artifact = _run("test", [Cue(0, 1000, "test")], tmp_path).artifact
    a, b = tmp_path / "a.acoustic.json", tmp_path / "b.acoustic.json"
    write_artifact(a, artifact)
    write_artifact(b, artifact)
    output = tmp_path / "compare.html"
    args = build_parser().parse_args(["benchmark", "compare", str(a), str(b), "--html", str(output)])
    assert run(args) == 0
    assert output.is_file()
    assert not output.with_suffix(".audio.wav").exists()
