import json

import pytest

from simpleasr.config import SubtitleConfig
from simpleasr.review import build_review, load_review, write_review
from simpleasr.types import Cue, TimedUnit, Transcript


def test_review_roundtrip(tmp_path) -> None:
    transcript = Transcript("qwen3-asr-1.7b", "Japanese", "日本語。", [TimedUnit("日本語。", 100, 900)])
    cue = Cue(100, 900, "日本語。", (0,))
    path = tmp_path / "review.json"
    write_review(path, build_review(tmp_path / "audio.wav", transcript, [cue], SubtitleConfig()))
    cues, _ = load_review(path)
    assert cues == [cue]


def test_review_v1_preserves_transcript_and_cue_reference_shape(tmp_path) -> None:
    source = tmp_path / "test.wav"
    transcript = Transcript("fake", "ja", "hello", [TimedUnit("hello", 100, 300, 0.9)], {"source": "native"})
    cue = Cue(100, 800, "hello", (0,))
    document = build_review(source, transcript, [cue], SubtitleConfig())
    assert document["schema"] == "simpleasr.review.v1"
    assert document["source"] == str(source.resolve())
    assert document["transcript"] == {
        "engine": "fake",
        "language": "ja",
        "text": "hello",
        "units": [{"text": "hello", "start_ms": 100, "end_ms": 300, "confidence": 0.9}],
        "metadata": {"source": "native"},
    }
    assert document["cues"] == [{"id": 1, "start_ms": 100, "end_ms": 800, "text": "hello", "unit_ids": [0]}]
    path = tmp_path / "review.json"
    write_review(path, document)
    assert json.loads(path.read_text(encoding="utf-8")) == document


@pytest.mark.parametrize("second_start", [50, 299])
def test_review_v1_rejects_global_overlaps(tmp_path, second_start) -> None:
    path = tmp_path / "review.json"
    path.write_text(
        json.dumps(
            {
                "schema": "simpleasr.review.v1",
                "cues": [
                    {"start_ms": 100, "end_ms": 300, "text": "a"},
                    {"start_ms": second_start, "end_ms": 400, "text": "b"},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-overlapping"):
        load_review(path)
