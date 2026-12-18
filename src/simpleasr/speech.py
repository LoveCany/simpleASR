"""Speech probability evidence on the original normalized sample clock.

The only backend-specific dependency is the locked faster-whisper Silero model.
No speech samples are concatenated or removed here.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

from .timeline import AudioTimeline, SampleRange

if TYPE_CHECKING:
    from numpy import ndarray


@dataclass(frozen=True, slots=True)
class VadPolicy:
    threshold: float = 0.35
    min_speech_ms: int = 0
    min_silence_ms: int = 100
    speech_pad_ms: int = 40

    def __post_init__(self) -> None:
        if type(self.threshold) not in (int, float) or not isfinite(self.threshold) or not 0 < self.threshold <= 1:
            raise ValueError("VAD threshold must be in (0, 1]")
        for name in ("min_speech_ms", "min_silence_ms", "speech_pad_ms"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"VAD {name} must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class SpeechEvidence:
    audio_id: str
    timeline: AudioTimeline
    frame_samples: int
    probabilities: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.audio_id or type(self.frame_samples) is not int or self.frame_samples <= 0:
            raise ValueError("speech evidence requires an audio ID and positive frame size")
        expected = (self.timeline.sample_count + self.frame_samples - 1) // self.frame_samples
        if len(self.probabilities) != expected or any(not isfinite(p) or not 0 <= p <= 1 for p in self.probabilities):
            raise ValueError("speech probabilities do not cover the source timeline")

    def speech_ranges(self, policy: VadPolicy) -> tuple[SampleRange, ...]:
        """Hysteresis and minimum silence, followed by merged source-clock padding."""
        rate = self.timeline.sample_rate
        count = self.timeline.sample_count
        min_speech = policy.min_speech_ms * rate / 1000
        min_silence = policy.min_silence_ms * rate / 1000
        pad = round(policy.speech_pad_ms * rate / 1000)
        negative_threshold = max(policy.threshold - 0.15, min(policy.threshold, 0.01))
        ranges = []
        start = None
        silence_start = None
        for index, score in enumerate(self.probabilities):
            position = index * self.frame_samples
            endpoint = min(position + self.frame_samples, count)
            if start is None:
                if score >= policy.threshold:
                    start = position
                continue
            if score >= negative_threshold:
                silence_start = None
                continue
            if silence_start is None:
                silence_start = position
            if endpoint - silence_start >= min_silence:
                if silence_start - start >= min_speech and silence_start > start:
                    ranges.append(SampleRange(start, silence_start))
                start = silence_start = None
        if start is not None and count - start >= min_speech:
            ranges.append(SampleRange(start, count))

        merged = []
        for span in ranges:
            padded = SampleRange(max(0, span.start - pad), min(count, span.end + pad))
            if merged and padded.start <= merged[-1].end:
                merged[-1] = SampleRange(merged[-1].start, max(merged[-1].end, padded.end))
            else:
                merged.append(padded)
        return tuple(merged)


def detect_speech(audio_id: str, timeline: AudioTimeline, waveform: ndarray) -> SpeechEvidence:
    """Isolate the non-public Silero probability API from faster-whisper 1.x."""
    import numpy as np
    from faster_whisper.vad import get_vad_model

    if timeline.sample_rate != 16000 or waveform.ndim != 1 or len(waveform) != timeline.sample_count:
        raise ValueError("Silero requires a matching 16 kHz mono source")
    frame = 512
    if not timeline.sample_count:
        return SpeechEvidence(audio_id, timeline, frame, ())
    padding = (-len(waveform)) % frame
    padded = np.pad(waveform, (0, padding)) if padding else waveform
    # Backend state initializes on every call; frames from the same source are
    # processed together without converting padded tail frames into source time.
    probabilities = np.asarray(get_vad_model()(padded)).reshape(-1)
    return SpeechEvidence(audio_id, timeline, frame, tuple(float(p) for p in probabilities))
