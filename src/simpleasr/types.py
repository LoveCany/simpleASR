from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable

ProgressCallback = Callable[[str, int, int, float | None, float | None], None]


@dataclass(frozen=True, slots=True)
class TimedUnit:
    text: str
    start_ms: int
    end_ms: int
    confidence: float | None = None

    def __post_init__(self) -> None:
        if not self.text or self.start_ms < 0 or self.end_ms <= self.start_ms:
            raise ValueError("invalid timed unit")


@dataclass(slots=True)
class Transcript:
    engine: str
    language: str
    text: str
    units: list[TimedUnit]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "language": self.language,
            "text": self.text,
            "units": [asdict(unit) for unit in self.units],
            "metadata": self.metadata,
        }


@dataclass(frozen=True, slots=True)
class Cue:
    start_ms: int
    end_ms: int
    text: str
    unit_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.start_ms < 0 or self.end_ms <= self.start_ms or not self.text.strip():
            raise ValueError("invalid cue")
