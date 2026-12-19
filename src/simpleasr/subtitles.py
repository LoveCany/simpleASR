from __future__ import annotations

import re
from bisect import bisect_right
from typing import Iterable

from .config import SubtitleConfig
from .types import Cue, TimedUnit, Transcript

_SPACE = re.compile(r"\s+")
_JP_SPACE = re.compile(r"(?<=[\u3040-\u30ff\u3400-\u9fff]) (?=[\u3040-\u30ff\u3400-\u9fff])")
_STRONG = set("。！？!?\n")
_WEAK = set("、，,；;：:")
_NO_LINE_START = set("、。，．！？!?：；)]｝〕〉》」』】〙〗〟’”ァィゥェォッャュョヮヵヶー〜…")
_NO_LINE_END = set("([｛〔〈《「『【〘〖〝‘“")
_CLAUSE_ENDS = (
    "ですからね",
    "でしたか",
    "ましたか",
    "ですか",
    "ますか",
    "ですね",
    "ますね",
    "ですよ",
    "ますよ",
    "ではありません",
    "かもしれません",
    "ということです",
    "と思います",
    "でしょう",
    "だろう",
    "でした",
    "ました",
    "ません",
    "である",
    "だった",
    "です",
    "ます",
    "けれど",
    "けど",
    "のに",
    "ので",
    "から",
    "ながら",
    "たり",
    "なら",
    "って",
)
_PARTICLE_ENDS = (
    "では",
    "には",
    "とは",
    "ても",
    "まで",
    "より",
    "は",
    "が",
    "を",
    "に",
    "で",
    "と",
    "も",
    "へ",
    "ね",
    "よ",
)
_CONNECTIVES = ("そして", "しかし", "ただし", "また", "だから", "それで", "ところが", "一方", "なお", "つまり")


_CLOSING_PUNCT = ")]｝〕〉》」』】〙〗〟’”\"'"
_SHORT_REPLIES = {"はい", "うん", "ええ", "あれ", "えっ", "そう", "いや", "ありがとう", "ごめん"}
_ISOLATED_REPLIES = frozenset(
    {
        "はい",
        "うん",
        "ええ",
        "えっ",
        "いいえ",
        "ありがとう",
        "ありがとうございます",
        "ありがとうございました",
        "ごめん",
        "ごめんなさい",
    }
)
_FINITE_TURN_ENDS = (
    "ですか",
    "ますか",
    "でしたか",
    "ましたか",
    "でしょうか",
    "です",
    "ます",
    "でした",
    "ました",
    "ません",
    "でしょう",
)
_CONTINUATIONS = {"か", "ね", "よ", "の", "が", "を", "に", "は", "と", "も", "へ", "で", "って"}


def clean_text(value: str) -> str:
    return _JP_SPACE.sub("", _SPACE.sub(" ", value).strip())


def _join(units: list[TimedUnit], start: int, end: int) -> str:
    return clean_text("".join(unit.text for unit in units[start:end]))


def _ascii_word(char: str) -> bool:
    return char.isascii() and (char.isalnum() or char in "_-'./")


def _linguistic_score(left: str, right: str) -> int:
    if not left:
        return -10000
    before, after = left[-1], right[:1]
    if after in _NO_LINE_START or before in _NO_LINE_END:
        return -10000
    if after and _ascii_word(before) and _ascii_word(after):
        return -10000
    if before in _STRONG:
        return 1000
    if before in _WEAK:
        return 600
    if any(left.endswith(value) for value in _CLAUSE_ENDS):
        return 420
    if any(right.startswith(value) for value in _CONNECTIVES):
        return 380
    if any(left.endswith(value) for value in _PARTICLE_ENDS):
        return 220
    return 0


def _speech_ranges(transcript: Transcript) -> list[tuple[int, int]]:
    refinement = transcript.metadata.get("refinement")
    ranges = refinement.get("speech_intervals_ms") if isinstance(refinement, dict) else None
    if not isinstance(ranges, list):
        return []
    result = []
    for item in ranges:
        if not isinstance(item, list) or len(item) != 2 or any(type(x) is not int for x in item):
            return []
        a, b = item
        if a < 0 or b <= a or (result and result[-1][1] > a):
            return []
        result.append((a, b))
    return result


def _pause_ms(start: int, end: int, speech: list[tuple[int, int]], ends: list[int]) -> int:
    """With boundary VAD, discount gaps caused by missing/misaligned timestamps."""
    if end <= start or not speech:
        return max(0, end - start)
    cursor = start
    longest = 0
    for i in range(bisect_right(ends, start), len(speech)):
        a, b = speech[i]
        if a >= end:
            break
        longest = max(longest, min(a, end) - cursor)
        cursor = max(cursor, b)
        if cursor >= end:
            break
    return max(longest, end - cursor, 0)


def transcript_to_cues(transcript: Transcript, config: SubtitleConfig) -> list[Cue]:
    units = transcript.units
    if not units:
        if transcript.text.strip():
            raise RuntimeError("recognizer returned text without aligned timestamps")
        return []
    speech = _speech_ranges(transcript)
    speech_ends = [b for _, b in speech]
    cues, start = [], 0
    while start < len(units):
        candidates: list[tuple[float, int]] = []
        selected, end = None, start + 1
        while end <= len(units):
            text = _join(units, start, end)
            duration = units[end - 1].end_ms - units[start].start_ms
            right = _join(units, end, min(len(units), end + 4)) if end < len(units) else ""
            linguistic = _linguistic_score(text, right)
            gap = _pause_ms(units[end - 1].end_ms, units[end].start_ms, speech, speech_ends) if end < len(units) else 0
            following = units[end].text.strip() if end < len(units) else ""
            continuation = following in _CONTINUATIONS or following.startswith(("から", "けど", "けれど", "ので"))
            enough = len(text) >= config.min_chars_per_cue
            score = linguistic - abs(len(text) - config.target_chars_per_cue) * 3
            score += 850 if gap >= config.pause_break_ms else 260 if gap >= config.soft_pause_ms else 0
            if continuation and linguistic < 1000:
                score -= 900
            if enough or end == len(units) or linguistic >= 1000:
                candidates.append((score, end))
            if len(text) > config.max_chars_per_cue or duration > config.max_cue_ms:
                selected = max((item for item in candidates if item[1] < end), default=(0, max(start + 1, end - 1)))[1]
                break
            # A substantial pause or short reply should not be glued to the next
            # sentence merely to satisfy the preferred minimum character count.
            if (
                linguistic >= 1000
                or gap >= max(1000, config.pause_break_ms)
                or (gap >= config.pause_break_ms and not continuation and linguistic >= 420)
                or (gap >= config.pause_break_ms and not continuation and text in _SHORT_REPLIES)
            ):
                selected = end
                break
            if end == len(units):
                selected = end
                break
            end += 1
        selected = selected or min(len(units), start + 1)
        cues.append(
            Cue(
                units[start].start_ms,
                units[selected - 1].end_ms,
                _join(units, start, selected),
                tuple(range(start, selected)),
            )
        )
        start = selected
    normalized = _normalize_timing(cues, config)
    return _consolidate_short_cues(normalized, units, config)


def _ends_strong_sentence(text: str) -> bool:
    stripped = text.rstrip(_CLOSING_PUNCT)
    return bool(stripped) and stripped[-1] in _STRONG


def _is_reply_continuation(left_text: str, right_text: str, continuation: bool) -> bool:
    if continuation:
        return True
    if left_text == "ありがとう" and right_text.startswith("ござい"):
        return True
    if left_text == "ごめん" and right_text.startswith(("なさい", "ください")):
        return True
    if left_text in {"ありがとう", "ごめん"} and right_text.rstrip("。！？!?") in {"な", "なあ"}:
        return True
    return False


def _is_turn_boundary(left_text: str, right_text: str, continuation: bool) -> bool:
    if _ends_strong_sentence(left_text):
        return True
    left_reply = left_text.lstrip("".join(_NO_LINE_END) + "\"'").rstrip(_CLOSING_PUNCT)
    right_reply = right_text.lstrip("".join(_NO_LINE_END) + "\"'").rstrip(_CLOSING_PUNCT).rstrip("。！？!?、，,")
    if left_reply in _ISOLATED_REPLIES and not _is_reply_continuation(left_reply, right_text, continuation):
        return True
    if right_reply in _ISOLATED_REPLIES and left_text.rstrip(_CLOSING_PUNCT).endswith(_FINITE_TURN_ENDS):
        return True
    return False


def _try_merge_pair(
    left: Cue,
    right: Cue,
    units: list[TimedUnit],
    config: SubtitleConfig,
) -> tuple[tuple[int, int, int, int], Cue] | None:
    if not left.unit_ids or not right.unit_ids:
        return None
    if left.unit_ids[0] < 0 or right.unit_ids[-1] >= len(units):
        return None
    if left.unit_ids[-1] + 1 != right.unit_ids[0]:
        return None
    if not (0 <= left.start_ms < left.end_ms <= right.start_ms < right.end_ms):
        return None
    if left.end_ms - left.start_ms >= config.max_cue_ms or right.end_ms - right.start_ms >= config.max_cue_ms:
        return None
    left_last = units[left.unit_ids[-1]]
    right_first = units[right.unit_ids[0]]
    if right_first.start_ms < left_last.start_ms:
        return None
    raw_gap_ms = right_first.start_ms - left_last.end_ms
    if raw_gap_ms > config.soft_pause_ms:
        return None
    merged_duration = right.end_ms - left.start_ms
    if merged_duration < max(config.min_cue_ms, config.short_cue_merge_ms) or merged_duration > config.max_cue_ms:
        return None
    merged_unit_ids = left.unit_ids + right.unit_ids
    merged_text = clean_text("".join(units[uid].text for uid in merged_unit_ids))
    if not merged_text or len(merged_text) > config.max_chars_per_cue:
        return None
    following = right_first.text.strip()
    continuation = following in _CONTINUATIONS or following.startswith(("から", "けど", "けれど", "ので"))
    if _is_turn_boundary(left.text, right.text, continuation):
        return None
    linguistic = _linguistic_score(left.text, right.text)
    break_cost = linguistic - 900 if continuation and linguistic < 1000 else linguistic
    gap_ms = max(0, raw_gap_ms)
    key = (
        break_cost + gap_ms,
        gap_ms,
        merged_duration,
        abs(len(merged_text) - config.target_chars_per_cue),
    )
    return key, Cue(left.start_ms, right.end_ms, merged_text, merged_unit_ids)


def _consolidate_short_cues(cues: list[Cue], units: list[TimedUnit], config: SubtitleConfig) -> list[Cue]:
    threshold = config.short_cue_merge_ms
    if type(threshold) is not int or threshold < 0:
        raise ValueError("subtitle.short_cue_merge_ms must be an integer at least 0")
    if threshold == 0 or len(cues) < 2:
        return cues
    result: list[Cue] = []
    merged_flags: list[bool] = []
    index = 0
    while index < len(cues):
        cue = cues[index]
        if cue.end_ms - cue.start_ms >= threshold:
            result.append(cue)
            merged_flags.append(False)
            index += 1
            continue
        left_choice = _try_merge_pair(result[-1], cue, units, config) if result and not merged_flags[-1] else None
        right_choice = _try_merge_pair(cue, cues[index + 1], units, config) if index + 1 < len(cues) else None
        if left_choice is not None and right_choice is not None:
            next_cue = cues[index + 1]
            next_is_stranded_short = next_cue.end_ms - next_cue.start_ms < threshold and (
                index + 2 >= len(cues) or _try_merge_pair(next_cue, cues[index + 2], units, config) is None
            )
            use_left = not next_is_stranded_short and left_choice[0] <= right_choice[0]
        else:
            use_left = left_choice is not None
        if use_left and left_choice is not None:
            result[-1] = left_choice[1]
            merged_flags[-1] = True
            index += 1
        elif right_choice is not None:
            result.append(right_choice[1])
            merged_flags.append(True)
            index += 2
        else:
            result.append(cue)
            merged_flags.append(False)
            index += 1
    return result


def _normalize_timing(cues: list[Cue], config: SubtitleConfig) -> list[Cue]:
    output = []
    for index, cue in enumerate(cues):
        next_start = cues[index + 1].start_ms if index + 1 < len(cues) else None
        end = max(cue.end_ms, cue.start_ms + config.min_cue_ms)
        if next_start is not None:
            end = min(end, max(cue.start_ms + 1, next_start - 10))
        output.append(Cue(cue.start_ms, end, cue.text, cue.unit_ids))
    return output


def _best_line_cut(text: str, width: int) -> int:
    if len(text) <= width:
        return len(text)
    choices = []
    for cut in range(max(2, round(width * 0.5)), min(width, len(text) - 1) + 1):
        score = _linguistic_score(text[:cut], text[cut:]) + cut
        if score > -1000:
            choices.append((score, cut))
    return max(choices, default=(0, width))[1]


def _wrap(text: str, width: int, max_lines: int) -> str:
    lines, rest = [], text
    while rest and len(lines) < max_lines - 1:
        cut = _best_line_cut(rest, width)
        lines.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:
        lines.append(rest)
    return r"\N".join(_ass_escape(line) for line in lines)


def _ass_time(ms: int) -> str:
    cs = max(0, ms) // 10
    hours, rest = divmod(cs, 360000)
    minutes, rest = divmod(rest, 6000)
    seconds, fraction = divmod(rest, 100)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{fraction:02d}"


def _ass_escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def render_ass(cues: Iterable[Cue], config: SubtitleConfig, title: str = "simpleASR") -> str:
    header = f"""[Script Info]
Title: {title}
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
PlayResX: 1920
PlayResY: 1080
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{config.font_name},{config.font_size},{config.primary_color},&H000000FF,{config.outline_color},&H80000000,0,0,0,0,100,100,0,0,1,{config.outline},{config.shadow},2,60,60,{config.margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = [
        f"Dialogue: 0,{_ass_time(cue.start_ms)},{_ass_time(cue.end_ms)},Default,,0,0,0,,{_wrap(cue.text, config.max_chars_per_line, config.max_lines)}"
        for cue in cues
    ]
    return header + "\n".join(events) + ("\n" if events else "")
