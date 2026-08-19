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
