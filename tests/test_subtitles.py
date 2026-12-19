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


def test_short_cue_consolidation_merges_compatible_within_sentence_neighbor_and_respects_sentences() -> None:
    sentence_aware = transcript(
        [
            ("今日は終わりです。", 0, 900),
            ("それだから、", 950, 1150),
            ("明日は自宅で", 1200, 1600),
            ("ゆっくり、", 1600, 2000),
            ("昼寝をしてから", 2100, 2900),
            ("休みます。", 2900, 3600),
        ]
    )
    baseline_cfg = SubtitleConfig(target_chars_per_cue=10, max_chars_per_cue=20)
    assert [(c.start_ms, c.end_ms, c.text, c.unit_ids) for c in transcript_to_cues(sentence_aware, baseline_cfg)] == [
        (0, 900, "今日は終わりです。", (0,)),
        (950, 1190, "それだから、", (1,)),
        (1200, 2000, "明日は自宅でゆっくり、", (2, 3)),
        (2100, 3600, "昼寝をしてから休みます。", (4, 5)),
    ]

    candidate_cfg = SubtitleConfig(target_chars_per_cue=10, max_chars_per_cue=20, short_cue_merge_ms=450)
    assert [(c.start_ms, c.end_ms, c.text, c.unit_ids) for c in transcript_to_cues(sentence_aware, candidate_cfg)] == [
        (0, 900, "今日は終わりです。", (0,)),
        (950, 2000, "それだから、明日は自宅でゆっくり、", (1, 2, 3)),
        (2100, 3600, "昼寝をしてから休みます。", (4, 5)),
    ]

    # Within-sentence short fragment stranded before an overlong stretched token merges left.
    stretched_tail = transcript(
        [
            ("こう押さえて方も", 152096, 152836),
            ("天才", 152896, 152956),
            ("みたい", 153016, 153076),
            ("な", 153136, 160336),
        ]
    )
    assert [
        (c.start_ms, c.end_ms, c.text, c.unit_ids)
        for c in transcript_to_cues(stretched_tail, SubtitleConfig(short_cue_merge_ms=0))
    ] == [
        (152096, 152836, "こう押さえて方も", (0,)),
        (152896, 153126, "天才みたい", (1, 2)),
        (153136, 160336, "な", (3,)),
    ]
    assert [
        (c.start_ms, c.end_ms, c.text, c.unit_ids)
        for c in transcript_to_cues(stretched_tail, SubtitleConfig(short_cue_merge_ms=450))
    ] == [
        (152096, 153126, "こう押さえて方も天才みたい", (0, 1, 2)),
        (153136, 160336, "な", (3,)),
    ]

    # An unfinished clause may absorb its own short sentence-closing predicate,
    # while that sentence-final period still blocks merging into the next sentence.
    closing_tail = transcript(
        [
            ("昨日のライブは本当に、", 0, 1100),
            ("最高でした。", 1320, 1550),
            ("また来ます。", 1600, 2500),
        ]
    )
    assert [
        (c.start_ms, c.end_ms, c.text, c.unit_ids)
        for c in transcript_to_cues(closing_tail, SubtitleConfig(pause_break_ms=200, short_cue_merge_ms=450))
    ] == [
        (0, 1590, "昨日のライブは本当に、最高でした。", (0, 1)),
        (1600, 2500, "また来ます。", (2,)),
    ]


def test_short_cue_consolidation_preserves_question_answer_boundaries() -> None:
    # MC 72830..75728: question-answer and short standalone reply stay separate.
    mc_banter = transcript(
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
    assert [
        (c.start_ms, c.end_ms, c.text, c.unit_ids)
        for c in transcript_to_cues(mc_banter, SubtitleConfig(short_cue_merge_ms=450))
    ] == [
        (64768, 72768, "さん、", (0,)),
        (72830, 73193, "楽しいですか？", (1, 2, 3)),
        (73203, 74328, "お、できるじゃん。", (4, 5, 6)),
        (74368, 74438, "ありがとう。", (7,)),
        (74448, 75728, "最初からやっよ。", (8, 9, 10, 11)),
    ]

    # Radio 100192..102422: short answer cue is not glued onto the preceding question or following sentence.
    radio_qa = transcript(
        [
            ("一緒", 100192, 100400),
            ("です", 100400, 100700),
            ("か？", 100700, 101072),
            ("一緒", 101088, 101112),
            ("です。", 101112, 101136),
            ("いい仲間ですです。", 101152, 102422),
        ]
    )
    assert [
        (c.start_ms, c.end_ms, c.text, c.unit_ids)
        for c in transcript_to_cues(radio_qa, SubtitleConfig(short_cue_merge_ms=450))
    ] == [
        (100192, 101072, "一緒ですか？", (0, 1, 2)),
        (101088, 101142, "一緒です。", (3, 4)),
        (101152, 102422, "いい仲間ですです。", (5,)),
    ]

    # Closing quotation marks after strong sentence punctuation still act as hard turn boundaries.
    quoted_qa = transcript(
        [
            ("「楽しいですか？」", 0, 200),
            ("「お、できるじゃん。」", 1250, 2200),
        ]
    )
    quoted_cfg = SubtitleConfig(min_cue_ms=300, soft_pause_ms=1100, short_cue_merge_ms=450)
    assert [c.text for c in transcript_to_cues(quoted_qa, quoted_cfg)] == [
        "「楽しいですか？」",
        "「お、できるじゃん。」",
    ]

    # Unpunctuated finite question followed by an isolated reply cue is not merged.
    unpunctuated_qa = transcript(
        [
            ("今日のライブイベントは本当に", 0, 1500),
            ("楽しいですか", 1500, 2100),
            ("はい", 2200, 2320),
            ("めっちゃ盛り上がって最高に楽しい特別な時間です", 2450, 5200),
        ]
    )
    unpunct_cfg = SubtitleConfig(max_chars_per_cue=24, short_cue_merge_ms=450)
    assert [c.text for c in transcript_to_cues(unpunctuated_qa, unpunct_cfg)] == [
        "今日のライブイベントは本当に楽しいですか",
        "はい",
        "めっちゃ盛り上がって最高に楽しい特別な時間です",
    ]

    quoted_reply = transcript(
        [
            ("今日のライブイベントは本当に", 0, 1500),
            ("楽しいですか", 1500, 2100),
            ("「はい」", 2200, 2320),
            ("めっちゃ盛り上がって最高に楽しい特別な時間です", 2450, 5200),
        ]
    )
    assert transcript_to_cues(quoted_reply, unpunct_cfg) == transcript_to_cues(
        quoted_reply, SubtitleConfig(max_chars_per_cue=24)
    )


def test_short_cue_consolidation_preserves_independent_replies_and_allows_continuations() -> None:
    punctuated_reply = transcript(
        [
            ("おはようございます。", 0, 900),
            ("はい。", 1120, 1200),
            ("よろしくお願いします。", 1220, 2200),
        ]
    )
    assert [
        (c.start_ms, c.end_ms, c.text, c.unit_ids)
        for c in transcript_to_cues(punctuated_reply, SubtitleConfig(short_cue_merge_ms=450))
    ] == [
        (0, 900, "おはようございます。", (0,)),
        (1120, 1210, "はい。", (1,)),
        (1220, 2200, "よろしくお願いします。", (2,)),
    ]

    # Unpunctuated isolated reply split by pause_break_ms is not re-glued to the following sentence.
    unpunctuated_reply = transcript(
        [
            ("はい", 0, 180),
            ("よろしくお願いします。", 420, 1600),
        ]
    )
    reply_cfg = SubtitleConfig(pause_break_ms=220, soft_pause_ms=280, short_cue_merge_ms=450)
    assert [c.text for c in transcript_to_cues(unpunctuated_reply, reply_cfg)] == [
        "はい",
        "よろしくお願いします。",
    ]

    # Grammatical continuations of reply stems (e.g. ありがとう+ございます, ごめん+なさい) still merge.
    polite_thanks = transcript(
        [
            ("ありがとう", 0, 220),
            ("ございます。", 440, 1300),
        ]
    )
    cont_cfg = SubtitleConfig(min_chars_per_cue=5, pause_break_ms=200, soft_pause_ms=280, short_cue_merge_ms=450)
    assert [c.text for c in transcript_to_cues(polite_thanks, cont_cfg)] == ["ありがとうございます。"]

    polite_apology = transcript(
        [
            ("ごめん", 0, 200),
            ("なさい。", 420, 1200),
        ]
    )
    apology_cfg = SubtitleConfig(min_chars_per_cue=3, pause_break_ms=200, soft_pause_ms=280, short_cue_merge_ms=450)
    assert [c.text for c in transcript_to_cues(polite_apology, apology_cfg)] == ["ごめんなさい。"]

    modified_thanks = transcript(
        [
            ("いつも支えてくれて、", 0, 1100),
            ("ありがとう", 1150, 1350),
            ("これからもメンバー全員で頑張りますのでよろしくね。", 1400, 5000),
        ]
    )
    mod_cfg = SubtitleConfig(max_chars_per_cue=26, short_cue_merge_ms=450)
    assert [c.text for c in transcript_to_cues(modified_thanks, mod_cfg)] == [
        "いつも支えてくれて、ありがとう",
        "これからもメンバー全員で頑張りますのでよろしくね。",
    ]


def test_short_cue_consolidation_uses_real_unit_gap_and_abstains_without_safe_neighbor() -> None:
    # Display padding extends cue 0 to 490ms, disguising a 380ms real silence before cue 1,
    # while cue 1 (500..850, 350ms) also has a 300ms real silence before cue 2 (860ms).
    result = transcript(
        [
            ("まずは、", 0, 120),
            ("ここで、", 500, 560),
            ("しっかり確認します。", 860, 1800),
        ]
    )
    gap_cfg = SubtitleConfig(min_chars_per_cue=3, pause_break_ms=290)
    baseline = transcript_to_cues(result, gap_cfg)
    assert [(c.start_ms, c.end_ms) for c in baseline] == [(0, 490), (500, 850), (860, 1800)]

    candidate = transcript_to_cues(
        result, SubtitleConfig(min_chars_per_cue=3, pause_break_ms=290, short_cue_merge_ms=450)
    )
    assert candidate == baseline


def test_short_cue_consolidation_enforces_duration_length_and_chaining_bounds() -> None:
    # Abstain when only compatible within-sentence neighbor is overlong (>= max_cue_ms)
    # and the right side has a real pause > soft_pause_ms.
    isolated_after_long = transcript(
        [
            ("さん、", 64768, 72768),
            ("まずは、", 72830, 72880),
            ("次へ進みます。", 73200, 74200),
        ]
    )
    long_base = SubtitleConfig(min_chars_per_cue=3, pause_break_ms=300)
    long_cand = SubtitleConfig(min_chars_per_cue=3, pause_break_ms=300, short_cue_merge_ms=450)
    assert transcript_to_cues(isolated_after_long, long_cand) == transcript_to_cues(isolated_after_long, long_base)

    # Abstain when merging within-sentence clauses would exceed max_chars_per_cue.
    near_char_limit = transcript(
        [
            ("あ" * 15 + "、", 0, 1100),
            ("まずは、", 1320, 1380),
            ("い" * 15 + "。", 1600, 2700),
        ]
    )
    char_cfg = SubtitleConfig(
        min_chars_per_cue=3,
        max_chars_per_cue=18,
        pause_break_ms=200,
        soft_pause_ms=280,
        short_cue_merge_ms=450,
    )
    assert [c.text for c in transcript_to_cues(near_char_limit, char_cfg)] == [
        "あ" * 15 + "、",
        "まずは、",
        "い" * 15 + "。",
    ]

    # Abstain when even the merged within-sentence cue would remain shorter than min_cue_ms.
    too_short_pair = transcript(
        [
            ("あ、", 0, 60),
            ("い、", 270, 310),
            ("う。", 620, 1400),
        ]
    )
    short_base = SubtitleConfig(min_chars_per_cue=2, pause_break_ms=200, soft_pause_ms=280)
    short_cand = SubtitleConfig(min_chars_per_cue=2, pause_break_ms=200, soft_pause_ms=280, short_cue_merge_ms=450)
    assert transcript_to_cues(too_short_pair, short_cand) == transcript_to_cues(too_short_pair, short_base)

    # Three consecutive short within-sentence cues never chain into a 3-cue group.
    three_short = transcript(
        [
            ("あ、", 0, 180),
            ("い、", 400, 560),
            ("う、", 780, 840),
            ("え。", 1160, 2000),
        ]
    )
    chain_cfg = SubtitleConfig(min_chars_per_cue=2, pause_break_ms=200, soft_pause_ms=280, short_cue_merge_ms=450)
    chained = transcript_to_cues(three_short, chain_cfg)
    assert [(c.start_ms, c.end_ms, c.text, c.unit_ids) for c in chained] == [
        (0, 770, "あ、い、", (0, 1)),
        (780, 1150, "う、", (2,)),
        (1160, 2000, "え。", (3,)),
    ]

    # Prefer merging right when the following short cue would otherwise be stranded before a pause.
    stranded_short = transcript(
        [
            ("今日は、", 0, 900),
            ("自宅で、", 1120, 1180),
            ("ゆっくり、", 1400, 1460),
            ("休みます。", 1850, 2700),
        ]
    )
    strand_cfg = SubtitleConfig(min_chars_per_cue=4, pause_break_ms=200, soft_pause_ms=280, short_cue_merge_ms=450)
    assert [(c.start_ms, c.end_ms, c.text, c.unit_ids) for c in transcript_to_cues(stranded_short, strand_cfg)] == [
        (0, 900, "今日は、", (0,)),
        (1120, 1840, "自宅で、ゆっくり、", (1, 2)),
        (1850, 2700, "休みます。", (3,)),
    ]


def test_short_cue_consolidation_preserves_unit_ownership_and_source_whitespace() -> None:
    within_sentence = transcript(
        [
            ("Good", 0, 450),
            (" morning!", 450, 900),
            ("Well,", 950, 1050),
            (" thank", 1270, 1600),
            (" you!", 1600, 2000),
        ]
    )
    base_cfg = SubtitleConfig(min_chars_per_cue=5, pause_break_ms=200, soft_pause_ms=280)
    baseline = transcript_to_cues(within_sentence, base_cfg)
    assert [(c.start_ms, c.end_ms, c.text, c.unit_ids) for c in baseline] == [
        (0, 900, "Good morning!", (0, 1)),
        (950, 1260, "Well,", (2,)),
        (1270, 2000, "thank you!", (3, 4)),
    ]
    cand_cfg = SubtitleConfig(min_chars_per_cue=5, pause_break_ms=200, soft_pause_ms=280, short_cue_merge_ms=450)
    cues = transcript_to_cues(within_sentence, cand_cfg)
    assert [(c.start_ms, c.end_ms, c.text, c.unit_ids) for c in cues] == [
        (0, 900, "Good morning!", (0, 1)),
        (950, 2000, "Well, thank you!", (2, 3, 4)),
    ]
    covered_ids = tuple(uid for cue in cues for uid in cue.unit_ids)
    assert covered_ids == tuple(range(len(within_sentence.units)))

    # Exclamation reply boundary is preserved instead of merging across "!".
    exclamation_turn = transcript(
        [
            ("Good", 0, 450),
            (" morning!", 450, 900),
            ("Yes!", 950, 1050),
            (" Thank", 1080, 1500),
            (" you!", 1500, 2000),
        ]
    )
    assert [
        (c.start_ms, c.end_ms, c.text, c.unit_ids)
        for c in transcript_to_cues(exclamation_turn, SubtitleConfig(short_cue_merge_ms=450))
    ] == [
        (0, 900, "Good morning!", (0, 1)),
        (950, 1070, "Yes!", (2,)),
        (1080, 2000, "Thank you!", (3, 4)),
    ]
