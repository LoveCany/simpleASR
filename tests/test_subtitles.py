from simpleasr.config import SubtitleConfig
from simpleasr.subtitles import render_ass, transcript_to_cues
from simpleasr.types import TimedUnit, Transcript


def transcript(items):
    units = [TimedUnit(text, start, end) for text, start, end in items]
    return Transcript("test", "ja", "".join(item[0] for item in items), units)


def test_complete_sentence_is_preserved() -> None:
    result = transcript(
        [
            ("今日は", 0, 500),
            ("学校へ", 500, 1000),
            ("行きます。", 1000, 1700),
            ("明日は", 1800, 2300),
            ("休みです。", 2300, 3100),
        ]
    )
    cues = transcript_to_cues(result, SubtitleConfig())
    assert [cue.text for cue in cues] == ["今日は学校へ行きます。", "明日は休みです。"]


def test_pause_splits_unpunctuated_speech() -> None:
    result = transcript(
        [
            ("今日は", 0, 400),
            ("学校へ", 400, 900),
            ("行きます", 900, 1400),
            ("そのあと", 2100, 2600),
            ("買い物をします", 2600, 3500),
        ]
    )
    cues = transcript_to_cues(result, SubtitleConfig(pause_break_ms=500))
    assert [cue.text for cue in cues] == ["今日は学校へ行きます", "そのあと買い物をします"]


def test_long_sentence_splits_at_clause_not_hard_character() -> None:
    result = transcript(
        [
            ("この商品は", 0, 500),
            ("とても便利なので", 500, 1300),
            ("多くの人に", 1300, 1900),
            ("おすすめしたいと", 1900, 2600),
            ("思います。", 2600, 3300),
        ]
    )
    config = SubtitleConfig(target_chars_per_cue=14, max_chars_per_cue=20)
    cues = transcript_to_cues(result, config)
    assert cues[0].text.endswith("ので")
    assert "".join(cue.text for cue in cues) == result.text


def test_ass_wrap_does_not_split_number() -> None:
    result = transcript([("商品の価格を説明します", 0, 1200), ("50円のパンです。", 1200, 2500)])
    cue = transcript_to_cues(result, SubtitleConfig(max_chars_per_line=12, max_chars_per_cue=44))[0]
    ass = render_ass([cue], SubtitleConfig(max_chars_per_line=12))
    assert "5\\N0" not in ass
