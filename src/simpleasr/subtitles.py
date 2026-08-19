from __future__ import annotations

import re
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


def transcript_to_cues(transcript: Transcript, config: SubtitleConfig) -> list[Cue]:
    units = transcript.units
    if not units:
        if transcript.text.strip():
            raise RuntimeError("recognizer returned text without aligned timestamps")
        return []
    cues, start = [], 0
    while start < len(units):
        candidates: list[tuple[float, int]] = []
        selected, end = None, start + 1
        while end <= len(units):
            text = _join(units, start, end)
            duration = units[end - 1].end_ms - units[start].start_ms
            right = _join(units, end, min(len(units), end + 4)) if end < len(units) else ""
            linguistic = _linguistic_score(text, right)
            gap = units[end].start_ms - units[end - 1].end_ms if end < len(units) else 0
            enough = len(text) >= config.min_chars_per_cue
            score = linguistic - abs(len(text) - config.target_chars_per_cue) * 3
            score += 850 if gap >= config.pause_break_ms else 260 if gap >= config.soft_pause_ms else 0
            if enough or end == len(units) or linguistic >= 1000:
                candidates.append((score, end))
            if (linguistic >= 1000 or gap >= config.pause_break_ms) and (enough or linguistic >= 1000):
                selected = end
                break
            if len(text) > config.max_chars_per_cue or duration > config.max_cue_ms:
                selected = max((item for item in candidates if item[1] < end), default=(0, max(start + 1, end - 1)))[1]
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
    return _normalize_timing(cues, config)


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
