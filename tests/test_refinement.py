from pathlib import Path

import numpy as np
import pytest

from simpleasr.artifacts import AcousticArtifact
from simpleasr.config import SubtitleConfig
from simpleasr.evidence import EvidenceBundle, RawSpan, RawTiming
from simpleasr.media import AudioSource
from simpleasr.refinement import BoundaryEvidence, build_boundary_evidence, punctuation_boundaries, refine_artifact
from simpleasr.speech import SpeechEvidence
from simpleasr.subtitles import transcript_to_cues
from simpleasr.timeline import AudioTimeline, AudioWindow, SampleRange
from simpleasr.types import TimedUnit, Transcript


def _artifact(tmp_path: Path) -> AcousticArtifact:
    timeline = AudioTimeline(16000, 48000)
    source = AudioSource("source", "audio", tmp_path / "audio.wav", timeline)
    raw = RawSpan(
        "span",
        "はい。次ですか？",
        "Japanese",
        "model-input",
        "word",
        (RawTiming("a", "はい", 0.1, 0.8), RawTiming("b", "次", 1.1, 1.1), RawTiming("c", "ですか", 1.2, 2.8)),
        AudioWindow("audio", timeline.source_range, timeline.source_range),
    )
    transcript = Transcript(
        "qwen3-asr", "Japanese", raw.text, [TimedUnit("はい", 100, 800), TimedUnit("ですか", 1200, 2800)]
    )
    return AcousticArtifact.from_result(source, transcript, EvidenceBundle((raw,), (("a",), ("c",))))


def test_punctuation_only_at_exactly_matching_token_boundaries() -> None:
    assert punctuation_boundaries("はい。次ですか？", ("はい", "次", "ですか")) == {0: "。", 2: "？"}
    assert punctuation_boundaries("はい。次ですか？", ("はい", "別", "ですか")) == {}
    assert punctuation_boundaries("はい。次ですか？", ("はい次", "ですか")) == {1: "？"}
    assert punctuation_boundaries("はい。", ("はい。",)) == {}


def test_bounded_edge_refinement_preserves_raw_ids_and_flags_unresolved(tmp_path) -> None:
    original = _artifact(tmp_path)
    evidence = BoundaryEvidence("audio", 3000, ((300, 800), (1200, 1600), (2000, 2800)), ((0, 300), (1600, 2000)))
    refined = refine_artifact(original, evidence)
    assert refined.raw_spans == original.raw_spans and refined.text == original.text
    assert [(u.timing.text, u.timing.start_ms, u.timing.end_ms) for u in refined.effective_units] == [
        ("はい。", 300, 800),
        ("ですか？", 1200, 2800),
    ]
    assert [u.raw_ids for u in refined.effective_units] == [("a",), ("c",)]
    assert any(i.code == "unprojected-timing" and i.target == "b" for i in refined.issues)
    metadata = refined.to_transcript().metadata["refinement"]
    assert len(metadata["changes"]) == 3
    assert metadata["unresolved"][0]["kind"] == "interior-silence-needs-realignment"
    with pytest.raises(ValueError, match="already refined"):
        refine_artifact(refined, evidence)
    with pytest.raises(ValueError, match="does not match"):
        refine_artifact(original, BoundaryEvidence("foreign", 3000, (), ()))


def test_excessive_shift_does_not_rewrite_original_timing(tmp_path) -> None:
    original = _artifact(tmp_path)
    refined = refine_artifact(original, BoundaryEvidence("audio", 3000, ((600, 800),), ((0, 600),)))
    assert refined.effective_units[0].timing.start_ms == 100
    assert refined.to_transcript().metadata["refinement"]["unresolved"][0]["kind"] == "edge-silence-over-limit"


@pytest.mark.parametrize("b_start,b_end", [(150, 280), (300, 400), (310, 400)])
def test_edge_trim_cannot_reorder_overlapping_words(tmp_path, b_start, b_end) -> None:
    timeline = AudioTimeline(16000, 48000)
    source = AudioSource("source", "audio", tmp_path / "audio.wav", timeline)
    span = RawSpan(
        "span",
        "AB",
        "Japanese",
        "model-input",
        "word",
        (RawTiming("a", "A", 0.1, 0.7), RawTiming("b", "B", b_start / 1000, b_end / 1000)),
        AudioWindow("audio", timeline.source_range, timeline.source_range),
    )
    transcript = Transcript(
        "qwen3-asr", "Japanese", span.text, [TimedUnit("A", 100, 700), TimedUnit("B", b_start, b_end)]
    )
    artifact = AcousticArtifact.from_result(source, transcript, EvidenceBundle((span,), (("a",), ("b",))))

    refined = refine_artifact(artifact, BoundaryEvidence("audio", 3000, ((300, 700),), ((0, 300),)))

    assert [(u.timing.start_ms, u.timing.end_ms) for u in refined.effective_units] == [(100, 700), (b_start, b_end)]
    assert not any(i.code == "effective-out-of-order" for i in refined.issues)
    assert refined.to_transcript().metadata["refinement"]["unresolved"][0]["kind"] == "edge-trim-order-conflict"
    assert [cue.text for cue in transcript_to_cues(refined.to_transcript(), SubtitleConfig())] == ["AB"]


def test_preexisting_order_conflict_preserves_renderability(tmp_path) -> None:
    timeline = AudioTimeline(16000, 48000)
    source = AudioSource("source", "audio", tmp_path / "audio.wav", timeline)
    span = RawSpan(
        "span",
        "AB",
        "Japanese",
        "model-input",
        "word",
        (RawTiming("a", "A", 0.3, 0.6), RawTiming("b", "B", 0.1, 0.5)),
        AudioWindow("audio", timeline.source_range, timeline.source_range),
    )
    transcript = Transcript("qwen3-asr", "Japanese", "AB", [TimedUnit("A", 300, 600), TimedUnit("B", 100, 500)])
    artifact = AcousticArtifact.from_result(source, transcript, EvidenceBundle((span,), (("a",), ("b",))))
    refined = refine_artifact(artifact, BoundaryEvidence("audio", 3000, ((100, 200), (500, 600)), ((200, 500),)))
    assert refined.effective_units == artifact.effective_units
    assert refined.to_transcript().metadata["refinement"]["abstained"] == "preexisting-order-conflict"
    assert transcript_to_cues(refined.to_transcript(), SubtitleConfig()) == transcript_to_cues(
        transcript, SubtitleConfig()
    )


def test_chunk_end_punctuation_is_not_treated_as_sentence_end_during_speech(tmp_path) -> None:
    timeline = AudioTimeline(16000, 48000)
    source = AudioSource("source", "audio", tmp_path / "audio.wav", timeline)
    first, second = SampleRange(0, 24000), SampleRange(24000, 48000)
    spans = (
        RawSpan(
            "first",
            "本日の。",
            "Japanese",
            "model-input",
            "word",
            (RawTiming("a", "本日の", 1.1, 1.5),),
            AudioWindow("audio", first, first),
            cut_reason="fixed",
        ),
        RawSpan(
            "second",
            "ライブ。",
            "Japanese",
            "model-input",
            "word",
            (RawTiming("b", "ライブ", 0, 0.5),),
            AudioWindow("audio", second, second),
            cut_reason="source-end",
        ),
    )
    transcript = Transcript(
        "qwen3-asr", "Japanese", "本日の。ライブ。", [TimedUnit("本日の", 1100, 1500), TimedUnit("ライブ", 1500, 2000)]
    )
    artifact = AcousticArtifact.from_result(source, transcript, EvidenceBundle(spans, (("a",), ("b",))))
    refined = refine_artifact(artifact, BoundaryEvidence("audio", 3000, ((1000, 2200),), ()))
    assert [u.timing.text for u in refined.effective_units] == ["本日の", "ライブ。"]
    assert refined.to_transcript().metadata["refinement"]["unresolved"][0]["kind"] == "chunk-edge-punctuation-untrusted"


def test_boundary_evidence_requires_vad_and_relative_low_energy() -> None:
    timeline = AudioTimeline(16000, 48000)
    waveform = np.zeros(48000, dtype=np.float32)
    waveform[16000:32000] = 0.1
    probs = tuple(0.9 if 16000 <= i * 512 < 32000 else 0.01 for i in range(94))
    evidence = SpeechEvidence("audio", timeline, 512, probs)
    boundary = build_boundary_evidence(evidence, waveform)
    assert boundary.quiet and all(e <= 1000 or s >= 2000 for s, e in boundary.quiet)
    loud = np.full(48000, 0.1, dtype=np.float32)
    assert not build_boundary_evidence(evidence, loud).quiet
