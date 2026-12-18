"""Portable evidence contracts; no model, subtitle or codec dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from typing import Literal

from .timeline import AudioTimeline, AudioWindow, SampleRange

# JSON has no standard non-finite number. Preserve the raw anomaly explicitly.
RawNumber = float | Literal["NaN", "Infinity", "-Infinity"] | None


def raw_number(value: float | None) -> RawNumber:
    if value is None:
        return None
    number = float(value)
    if isfinite(number):
        return number
    if number != number:
        return "NaN"
    return "Infinity" if number > 0 else "-Infinity"


def _valid_number(value: RawNumber) -> bool:
    return (
        value is None
        or (type(value) in (int, float) and isfinite(value))
        or (isinstance(value, str) and value in ("NaN", "Infinity", "-Infinity"))
    )


@dataclass(frozen=True, slots=True)
class RawTiming:
    id: str
    text: str
    start_s: RawNumber
    end_s: RawNumber
    confidence: RawNumber = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id or not isinstance(self.text, str):
            raise ValueError("raw unit requires an ID and text")
        if not all(_valid_number(value) for value in (self.start_s, self.end_s, self.confidence)):
            raise ValueError("invalid raw timing numeric value")


@dataclass(frozen=True, slots=True)
class RawSpan:
    """Recognition text (untrimmed), raw local/native timing and exact source reference."""

    id: str
    text: str
    language: str
    coordinates: Literal["model-input", "normalized-audio"]
    granularity: Literal["word", "segment"]
    units: tuple[RawTiming, ...]
    window: AudioWindow | None = None
    start_s: RawNumber = None
    end_s: RawNumber = None
    cut_reason: str | None = None
    speaker_id: str | None = None
    speaker_scope: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.id, str)
            or not self.id
            or not isinstance(self.text, str)
            or not isinstance(self.language, str)
        ):
            raise ValueError("raw span requires an ID, text and language")
        if self.coordinates not in ("model-input", "normalized-audio") or self.granularity not in ("word", "segment"):
            raise ValueError("invalid raw timing coordinates or granularity")
        if self.window is not None and not isinstance(self.window, AudioWindow):
            raise ValueError("invalid evidence audio window")
        if (self.coordinates == "model-input") != (self.window is not None):
            raise ValueError("model-input evidence requires a window; native evidence must not carry an offset")
        if not _valid_number(self.start_s) or not _valid_number(self.end_s):
            raise ValueError("invalid raw span timing")
        if self.cut_reason is not None and not isinstance(self.cut_reason, str):
            raise ValueError("cut reason must be a string")
        if (self.speaker_id is None) != (self.speaker_scope is None):
            raise ValueError("speaker evidence requires both an ID and its scope")
        if self.speaker_id is not None and not (
            isinstance(self.speaker_id, str)
            and self.speaker_id
            and isinstance(self.speaker_scope, str)
            and self.speaker_scope
        ):
            raise ValueError("invalid speaker evidence")
        if not isinstance(self.units, tuple) or not all(isinstance(unit, RawTiming) for unit in self.units):
            raise ValueError("raw units must be a tuple of raw timings")


@dataclass(frozen=True, slots=True)
class EvidenceBundle:
    """Each effective unit references raw timing IDs; missing capture is explicit."""

    spans: tuple[RawSpan, ...] | None
    links: tuple[tuple[str, ...], ...]


@dataclass(frozen=True, slots=True)
class SpeakerTurn:
    audio_id: str
    samples: SampleRange
    speaker_id: str
    scope: str

    def validate_against(self, audio_id: str, timeline: AudioTimeline) -> None:
        if self.audio_id != audio_id or not self.samples.count or not timeline.source_range.contains(self.samples):
            raise ValueError("speaker turn does not reference valid audio samples")
        if not self.speaker_id or not self.scope:
            raise ValueError("speaker turn requires ID and scope")


@dataclass(frozen=True, slots=True)
class ShotBoundary:
    source_id: str
    stream_index: int
    frame_pts: int
    time_base: Fraction

    def __post_init__(self) -> None:
        if not self.source_id or type(self.stream_index) is not int or self.stream_index < 0:
            raise ValueError("shot boundary requires a source and stream index")
        if type(self.frame_pts) is not int or not isinstance(self.time_base, Fraction) or self.time_base <= 0:
            raise ValueError("shot boundary requires exact frame PTS and positive time base")

    @property
    def stream_time_s(self) -> Fraction:
        return self.frame_pts * self.time_base
