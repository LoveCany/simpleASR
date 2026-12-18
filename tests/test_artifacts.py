from fractions import Fraction

import pytest

from simpleasr.artifacts import SCHEMA, AcousticArtifact, artifact_from_dict, load_artifact, write_artifact
from simpleasr.config import AppConfig
from simpleasr.evidence import EvidenceBundle, RawSpan, RawTiming, ShotBoundary, SpeakerTurn, raw_number
from simpleasr.execution import resolve_execution_plan
from simpleasr.media import AudioSource
from simpleasr.timeline import AudioTimeline, AudioWindow, SampleRange
from simpleasr.types import TimedUnit, Transcript


def _artifact(tmp_path):
    audio = AudioSource("source", "audio", tmp_path / "temporary.wav", AudioTimeline(16000, 16000, Fraction(-1, 3)), 2)
    window = AudioWindow("audio", SampleRange(0, 16000), SampleRange(0, 16000), padding_after=8000)
    span = RawSpan(
        "span-0",
        "original!",
        "Japanese",
        "model-input",
        "word",
        (
            RawTiming("r0", "original", 0.1, 0.8),
            RawTiming("r1", "zero", 0.8, 0.8),
            RawTiming("r2", "unknown", None, raw_number(float("nan"))),
            RawTiming("r3", "padding", 1.1, 1.2),
            RawTiming("r4", "outside", 1.5, 1.7),
        ),
        window=window,
        cut_reason="source-end",
    )
    transcript = Transcript(
        "qwen3-asr-1.7b",
        "Japanese",
        "original!",
        [
            TimedUnit("original", 100, 800),
            TimedUnit("padding", 1100, 1200),
        ],
        {"test": [1]},
    )
    plan = resolve_execution_plan(AppConfig(engine="qwen3-asr"), tmp_path)
    artifact = AcousticArtifact.from_result(
        audio, transcript, EvidenceBundle((span,), (("r0",), ("r3",))), plan=plan, device="cpu"
    )
    return artifact, transcript


def test_acoustic_artifact_roundtrip_is_independent_of_wav_and_review(tmp_path) -> None:
    artifact, transcript = _artifact(tmp_path)
    assert artifact.to_dict()["schema"] == SCHEMA
    assert artifact.audio.timeline.media_origin_s == Fraction(-1, 3)
    assert artifact_from_dict(artifact.to_dict()) == artifact
    path = tmp_path / "out.acoustic.json"
    write_artifact(path, artifact)
    original = path.read_bytes()
    assert b"temporary.wav" not in original
    assert b'"NaN"' in original
    assert load_artifact(path) == artifact
    assert load_artifact(path).to_transcript().to_dict() == transcript.to_dict()
    write_artifact(path, load_artifact(path))
    assert path.read_bytes() == original
    assert not list(tmp_path.glob(".acoustic-*.tmp"))
    assert {(item.code, item.target) for item in artifact.issues} == {
        ("invalid-interval", "r1"),
        ("unprojected-timing", "r1"),
        ("missing-or-nonfinite-timing", "r2"),
        ("unprojected-timing", "r2"),
        ("synthetic-padding", "r3"),
        ("outside-model-input", "r4"),
        ("unprojected-timing", "r4"),
        ("effective-outside-audio", "unit-1"),
    }


def test_artifact_snapshot_is_not_mutated_by_transcript_changes(tmp_path) -> None:
    artifact, transcript = _artifact(tmp_path)
    before = artifact.to_dict()
    transcript.units.clear()
    transcript.text = "edited"
    transcript.metadata["test"].append(2)
    projection = artifact.to_transcript()
    projection.units.clear()
    projection.metadata["test"].append(3)
    projection.text = "also edited"
    assert artifact.to_dict() == before


@pytest.mark.parametrize(
    "case, match",
    [
        ("schema", "not a"),
        ("unknown_link", "unknown raw"),
        ("duplicate_span", "duplicate raw span"),
        ("duplicate_raw", "duplicate raw timing"),
        ("duplicate_effective", "duplicate effective"),
        ("missing_link", "requires raw evidence"),
        ("foreign_window", "different audio asset"),
        ("invalid_range", "exceeds the source"),
        ("broken_partition", "partition"),
        ("bad_effective_time", "invalid effective timing"),
        ("negative_duration", "invalid timed unit"),
        ("invalid_raw_time", "invalid raw timing"),
        ("bad_origin", "exact rational"),
        ("bad_coordinates", "requires a window"),
        ("tampered_issues", "issues do not match"),
    ],
)
def test_artifact_reader_rejects_invalid_structure_or_references(tmp_path, case, match) -> None:
    artifact, _ = _artifact(tmp_path)
    doc = artifact.to_dict()
    span = doc["raw_spans"][0]
    unit = doc["effective"]["units"][0]
    if case == "schema":
        doc["schema"] = "simpleasr.review.v1"
    elif case == "unknown_link":
        unit["raw_ids"] = ["wrong"]
    elif case == "duplicate_span":
        doc["raw_spans"].append(span.copy())
    elif case == "duplicate_raw":
        span["units"].append(span["units"][0].copy())
    elif case == "duplicate_effective":
        doc["effective"]["units"].append(unit.copy())
    elif case == "missing_link":
        unit["raw_ids"] = []
    elif case == "foreign_window":
        span["window"]["audio_id"] = "other"
    elif case == "invalid_range":
        span["window"]["input_range"]["end"] = 17000
    elif case == "broken_partition":
        span["window"]["core"]["start"] = 1
    elif case == "bad_effective_time":
        unit["timing"]["start_ms"] = "100"
    elif case == "negative_duration":
        unit["timing"]["end_ms"] = 99
    elif case == "invalid_raw_time":
        span["units"][0]["start_s"] = "invalid"
    elif case == "bad_origin":
        doc["audio"]["media_origin_s"] = [1, 0]
    elif case == "bad_coordinates":
        span["window"] = None
    else:
        doc["issues"] = []
    with pytest.raises(ValueError, match=match):
        artifact_from_dict(doc)


def test_layout_config_does_not_change_acoustic_artifact_manifest(tmp_path) -> None:
    config = AppConfig()
    audio = AudioSource("source", "audio", tmp_path / "wav", AudioTimeline(16000, 16000))
    transcript = Transcript("faster-whisper-v3", "ja", "hello", [TimedUnit("hello", 100, 500)])
    plan = resolve_execution_plan(config, tmp_path)
    a = AcousticArtifact.from_result(audio, transcript, plan=plan, device="cpu")
    config.subtitle.font_size = 80
    config.subtitle.max_lines = 4
    b = AcousticArtifact.from_result(audio, transcript, plan=resolve_execution_plan(config, tmp_path), device="cpu")
    assert a.to_dict() == b.to_dict()
    assert a.raw_spans is None
    assert a.issues[0].code == "raw-evidence-unavailable"
    assert a.to_dict()["manifest"]["models"][0]["revision"] is None


def test_coarse_timing_and_independent_speaker_and_shot_evidence_fit_contract(tmp_path) -> None:
    audio = AudioSource("video", "audio", tmp_path / "wav", AudioTimeline(16000, 32000))
    spans = (
        RawSpan(
            "s1",
            "speaker one",
            "ja",
            "normalized-audio",
            "segment",
            (RawTiming("r1", "speaker one", 0.1, 1.0),),
            speaker_id="S01",
            speaker_scope="window-1",
        ),
        RawSpan(
            "s2",
            "speaker two",
            "ja",
            "normalized-audio",
            "segment",
            (RawTiming("r2", "speaker two", 0.7, 1.5),),
            speaker_id="S02",
            speaker_scope="window-1",
        ),
    )
    transcript = Transcript(
        "future-moss",
        "ja",
        "speaker onespeaker two",
        [TimedUnit("speaker one", 100, 1000), TimedUnit("speaker two", 700, 1500)],
    )
    artifact = AcousticArtifact.from_result(audio, transcript, EvidenceBundle(spans, (("r1",), ("r2",))))
    assert artifact_from_dict(artifact.to_dict()) == artifact
    assert not artifact.issues
    assert all(span.granularity == "segment" for span in artifact.raw_spans)
    assert all(unit.granularity == "segment" for unit in artifact.effective_units)
    turns = [
        SpeakerTurn("audio", SampleRange(1600, 16000), "S01", "window-1"),
        SpeakerTurn("audio", SampleRange(11200, 24000), "S02", "window-1"),
    ]
    for turn in turns:
        turn.validate_against(artifact.audio.audio_id, artifact.audio.timeline)
    assert turns[1].samples.start < turns[0].samples.end
    shot = ShotBoundary("video", 0, 123, Fraction(1, 90000))
    assert shot.stream_time_s == Fraction(123, 90000)
    assert shot.source_id == artifact.audio.source_id
    assert artifact.audio.timeline.media_origin_s is None
    assert artifact.to_transcript().units == transcript.units
