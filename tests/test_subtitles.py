import json
from pathlib import Path

import pytest

from simpleasr.config import SubtitleConfig, load_config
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


def test_short_reply_is_not_glued_to_later_sentence() -> None:
    result = transcript([("はい", 0, 200), ("改めまして", 1800, 2200), ("よろしくお願いします。", 2300, 3200)])
    assert [c.text for c in transcript_to_cues(result, SubtitleConfig())] == [
        "はい",
        "改めましてよろしくお願いします。",
    ]


def test_breath_pause_does_not_split_incomplete_phrase() -> None:
    result = transcript(
        [("改めまして", 0, 400), ("本日の", 400, 800), ("ライブ", 1450, 1800), ("はいかがでしたか。", 1800, 2600)]
    )
    assert [c.text for c in transcript_to_cues(result, SubtitleConfig())] == [
        "改めまして本日のライブはいかがでしたか。"
    ]


def test_vad_continuous_speech_discounts_false_alignment_gap() -> None:
    result = transcript([("本日の", 0, 300), ("ライブは", 1800, 2100), ("いかがでしたか。", 2100, 3000)])
    result.metadata["refinement"] = {"speech_intervals_ms": [[0, 3000]]}
    assert [c.text for c in transcript_to_cues(result, SubtitleConfig())] == ["本日のライブはいかがでしたか。"]


def test_vad_continuous_speech_discounts_linguistic_clause_break_gap() -> None:
    result = transcript([("行きます", 0, 700), ("予定です。", 1400, 2200)])
    result.metadata["refinement"] = {"speech_intervals_ms": [[0, 2200]]}
    assert [c.text for c in transcript_to_cues(result, SubtitleConfig())] == ["行きます予定です。"]

    result.metadata["refinement"] = {"speech_intervals_ms": [[0, 700], [1400, 2200]]}
    assert [c.text for c in transcript_to_cues(result, SubtitleConfig())] == ["行きます", "予定です。"]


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


def test_short_cue_consolidation_default_off_and_validation(tmp_path: Path) -> None:
    result = transcript(
        [
            ("楽しい", 72830, 72892),
            ("です", 72954, 73016),
            ("か？", 73079, 73141),
            ("お、", 73203, 73265),
            ("できる", 73328, 73408),
            ("じゃん。", 74288, 74328),
        ]
    )
    default_cfg = SubtitleConfig()
    assert default_cfg.short_cue_merge_ms == 0
    baseline = transcript_to_cues(result, default_cfg)
    assert [(c.start_ms, c.end_ms, c.text, c.unit_ids) for c in baseline] == [
        (72830, 73193, "楽しいですか？", (0, 1, 2)),
        (73203, 74328, "お、できるじゃん。", (3, 4, 5)),
    ]

    for bad in (-1, True, 450.5, "450"):
        with pytest.raises(ValueError, match="short_cue_merge_ms"):
            SubtitleConfig(short_cue_merge_ms=bad)  # type: ignore[arg-type]

    cfg_path = tmp_path / "bad.json"
    cfg_path.write_text(json.dumps({"subtitle": {"short_cue_merge_ms": -10}}), encoding="utf-8")
    with pytest.raises(ValueError, match="short_cue_merge_ms"):
        load_config(cfg_path)


def test_short_cue_consolidation_merges_compatible_neighbor_and_respects_sentences() -> None:
    close = transcript(
        [
            ("おはようございます。", 0, 900),
            ("はい。", 1120, 1200),
            ("よろしくお願いします。", 1220, 2200),
        ]
    )
    cues = transcript_to_cues(close, SubtitleConfig(short_cue_merge_ms=450))
    assert [(c.start_ms, c.end_ms, c.text, c.unit_ids) for c in cues] == [
        (0, 900, "おはようございます。", (0,)),
        (1120, 2200, "はい。よろしくお願いします。", (1, 2)),
    ]

    sentence_aware = transcript(
        [
            ("今日は終わりです。", 0, 900),
            ("それだから、", 950, 1150),
            ("明日は自宅で", 1200, 1600),
            ("ゆっくり、", 1600, 2000),
            ("昼寝をしてから", 2600, 3400),
            ("休みます。", 3400, 4100),
        ]
    )
    cfg = SubtitleConfig(target_chars_per_cue=10, max_chars_per_cue=20, short_cue_merge_ms=450)
    segmented = transcript_to_cues(sentence_aware, cfg)
    assert segmented[0].text == "今日は終わりです。"
    assert segmented[1].text == "それだから、明日は自宅でゆっくり、"
    assert segmented[1].start_ms == 950
    assert segmented[1].end_ms == 2000


def test_short_cue_consolidation_uses_real_unit_gap_and_abstains_without_safe_neighbor() -> None:
    # Display padding extends cue 0 to 490ms, disguising a 380ms real silence before cue 1,
    # while cue 1 (500..850, 350ms) also has a 300ms real silence before cue 2 (860ms).
    result = transcript(
        [
            ("はい。", 0, 120),
            ("ありがとう。", 500, 560),
            ("ただいま戻りました。", 860, 1800),
        ]
    )
    baseline = transcript_to_cues(result, SubtitleConfig())
    assert [(c.start_ms, c.end_ms) for c in baseline] == [(0, 490), (500, 850), (860, 1800)]

    candidate = transcript_to_cues(result, SubtitleConfig(short_cue_merge_ms=450))
    assert candidate == baseline


def test_short_cue_consolidation_enforces_duration_length_and_chaining_bounds() -> None:
    # Do not extend an overlong cue (> max_cue_ms) or chain three adjacent dialogue turns.
    banter = transcript(
        [
            ("さん、", 64768, 72768),
            ("楽しい", 72830, 72892),
            ("です", 72954, 73016),
            ("か？", 73079, 73141),
            ("お、", 73203, 73265),
            ("できる", 73328, 73408),
            ("じゃん。", 74288, 74328),
            ("ありがとう。", 74368, 74408),
            ("最初", 74448, 74488),
            ("から", 74528, 74768),
            ("やっ", 74768, 74928),
            ("よ。", 75168, 75728),
        ]
    )
    cues = transcript_to_cues(banter, SubtitleConfig(short_cue_merge_ms=450))
    assert [(c.start_ms, c.end_ms, c.text, c.unit_ids) for c in cues] == [
        (64768, 72768, "さん、", (0,)),
        (72830, 74328, "楽しいですか？お、できるじゃん。", (1, 2, 3, 4, 5, 6)),
        (74368, 75728, "ありがとう。最初からやっよ。", (7, 8, 9, 10, 11)),
    ]

    # Abstain when only neighbor is overlong and right side has a real pause > soft_pause_ms.
    isolated_after_long = transcript(
        [
            ("さん、", 64768, 72768),
            ("はい。", 72830, 72880),
            ("次へ進みます。", 73200, 74200),
        ]
    )
    assert transcript_to_cues(isolated_after_long, SubtitleConfig(short_cue_merge_ms=450)) == transcript_to_cues(
        isolated_after_long, SubtitleConfig()
    )

    # Abstain when merging would exceed max_chars_per_cue.
    near_char_limit = transcript(
        [
            ("あ" * 16 + "。", 0, 1200),
            ("はい。", 1240, 1300),
            ("い" * 16 + "。", 1340, 2500),
        ]
    )
    char_cfg = SubtitleConfig(max_chars_per_cue=18, short_cue_merge_ms=450)
    assert [c.text for c in transcript_to_cues(near_char_limit, char_cfg)] == [
        "あ" * 16 + "。",
        "はい。",
        "い" * 16 + "。",
    ]

    # Abstain when even the merged cue would remain shorter than min_cue_ms.
    too_short_pair = transcript(
        [
            ("あ。", 0, 80),
            ("い。", 100, 220),
            ("う。", 560, 1400),
        ]
    )
    assert transcript_to_cues(too_short_pair, SubtitleConfig(short_cue_merge_ms=450)) == transcript_to_cues(
        too_short_pair, SubtitleConfig()
    )

    # Three consecutive short cues never chain into a 3-cue group.
    three_short = transcript(
        [
            ("あ。", 0, 350),
            ("い。", 380, 740),
            ("う。", 760, 820),
            ("え。", 1150, 2000),
        ]
    )
    chained = transcript_to_cues(three_short, SubtitleConfig(short_cue_merge_ms=450))
    assert [(c.start_ms, c.end_ms, c.text, c.unit_ids) for c in chained] == [
        (0, 750, "あ。い。", (0, 1)),
        (760, 1140, "う。", (2,)),
        (1150, 2000, "え。", (3,)),
    ]


def test_short_cue_consolidation_preserves_unit_ownership_and_source_whitespace() -> None:
    result = transcript(
        [
            ("Good", 0, 450),
            (" morning!", 450, 900),
            ("Yes!", 950, 1050),
            (" Thank", 1080, 1500),
            (" you!", 1500, 2000),
        ]
    )
    baseline = transcript_to_cues(result, SubtitleConfig())
    assert [(c.start_ms, c.end_ms, c.text, c.unit_ids) for c in baseline] == [
        (0, 900, "Good morning!", (0, 1)),
        (950, 1070, "Yes!", (2,)),
        (1080, 2000, "Thank you!", (3, 4)),
    ]
    cues = transcript_to_cues(result, SubtitleConfig(short_cue_merge_ms=450))
    assert [(c.start_ms, c.end_ms, c.text, c.unit_ids) for c in cues] == [
        (0, 900, "Good morning!", (0, 1)),
        (950, 2000, "Yes! Thank you!", (2, 3, 4)),
    ]
    covered_ids = tuple(uid for cue in cues for uid in cue.unit_ids)
    assert covered_ids == tuple(range(len(result.units)))
