"""Conservative text-boundary and acoustic-edge refinement, no model inference."""

from __future__ import annotations

import wave
from bisect import bisect_right
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
from unicodedata import category, normalize

from .artifacts import AcousticArtifact, AudioReference
from .media import AudioSource
from .speech import SpeechEvidence, VadPolicy, detect_speech
from .types import TimedUnit

if TYPE_CHECKING:
    from numpy import ndarray


# Only source punctuation at existing token boundaries is restored; no new words.
_MARKS = frozenset("。！？!?、，,；;：:…")


def lexical_chars(text: str) -> str:
    return "".join(c for c in normalize("NFKC", text) if not c.isspace() and not category(c).startswith("P"))


def punctuation_boundaries(text: str, tokens: tuple[str, ...]) -> dict[int, str]:
    """Return suffixes from exactly matching recognized and aligned lexical streams."""
    if not tokens or lexical_chars(text) != lexical_chars("".join(tokens)):
        return {}
    positions: dict[int, str] = {}
    offset = 0
    for char in text:
        if char in _MARKS and offset:
            positions[offset] = positions.get(offset, "") + char
        else:
            offset += len(lexical_chars(char))
    if offset != len(lexical_chars(text)):
        return {}
    result = {}
    offset = 0
    for i, token in enumerate(tokens):
        count = len(lexical_chars(token))
        offset += count
        if count and offset in positions and not token.endswith(tuple(_MARKS)):
            result[i] = positions[offset]
    return result


@dataclass(frozen=True, slots=True)
class BoundaryEvidence:
    audio_id: str
    duration_ms: int
    speech: tuple[tuple[int, int], ...]
    quiet: tuple[tuple[int, int], ...]


def build_boundary_evidence(evidence: SpeechEvidence, waveform: ndarray) -> BoundaryEvidence:
    """10 ms RMS plus an independent low-pad VAD policy; both must support quiet.

    Use a local two-second block with surrounding speech for a relative quiet
    level. If the local noise floor approaches speech RMS, abstain.
    """
    import numpy as np

    timeline = evidence.timeline
    if timeline.sample_rate != 16000 or waveform.ndim != 1 or len(waveform) != timeline.sample_count:
        raise ValueError("boundary evidence requires matching 16 kHz normalized audio")
    speech_ranges = evidence.speech_ranges(VadPolicy(0.35, 0, 100, 30))
    duration = round(float(timeline.duration_s) * 1000)
    speech = tuple((round(s.start / 16), round(s.end / 16)) for s in speech_ranges)
    # Only full 10 ms frames are used as quiet evidence: don't treat synthetic tail as silence.
    count = len(waveform) // 160
    if not count:
        return BoundaryEvidence(evidence.audio_id, duration, speech, ())
    rms = np.sqrt(np.mean(np.square(waveform[: count * 160].reshape(-1, 160)), axis=1))
    voiced = np.zeros(count, dtype=bool)
    for s in speech_ranges:
        voiced[s.start // 160 : min(count, (s.end + 159) // 160)] = True
    quiet = np.zeros(count, dtype=bool)
    for start in range(0, count, 200):
        end = min(count, start + 200)
        lo, hi = max(0, start - 200), min(count, end + 200)
        local = rms[lo:hi]
        local_voiced = local[voiced[lo:hi]]
        if len(local_voiced) < 5:
            continue
        floor = float(np.percentile(local, 20))
        typical_speech = float(np.median(local_voiced))
        if typical_speech <= max(0.0001, floor * 2.5):
            continue
        threshold = min(max(0.0001, floor * 1.8), typical_speech * 0.35)
        quiet[start:end] = (~voiced[start:end]) & (rms[start:end] <= threshold)
    transitions = np.flatnonzero(np.diff(np.r_[False, quiet, False].astype(np.int8)))
    ranges = tuple((int(s) * 10, int(e) * 10) for s, e in zip(transitions[::2], transitions[1::2], strict=True))
    return BoundaryEvidence(evidence.audio_id, duration, speech, ranges)


def _edge_quiet(quiet: tuple[tuple[int, int], ...], starts: list[int], edge: int, *, start: bool) -> int:
    # The quiet interval must actually touch the original edge. Do not cross
    # intervening speech to pull a word toward an arbitrary nearby boundary.
    pos = bisect_right(starts, edge if start else edge - 1) - 1
    if pos < 0:
        return edge
    a, b = quiet[pos]
    if start and a <= edge < b:
        return b
    if not start and a < edge <= b:
        return a
    return edge


def refine_artifact(artifact: AcousticArtifact, boundary: BoundaryEvidence) -> AcousticArtifact:
    """Restore exact lexical punctuation and trim only bounded, corroborated edge silence."""
    if boundary.audio_id != artifact.audio.audio_id or boundary.duration_ms != round(
        float(artifact.audio.timeline.duration_s) * 1000
    ):
        raise ValueError("boundary evidence does not match acoustic artifact")
    if artifact.to_transcript().metadata.get("refinement"):
        raise ValueError("already refined; replay from the original acoustic artifact")
    # Existing timing inversions may still be renderable as a single cue. A
    # trim or restored sentence mark can turn them into invalid cue boundaries.
    # Preserve the baseline entirely until this case can be re-aligned.
    inversions = [
        {
            "unit": right.id,
            "kind": "preexisting-order-conflict",
            "start_ms": right.timing.start_ms,
            "end_ms": right.timing.end_ms,
        }
        for left, right in zip(artifact.effective_units, artifact.effective_units[1:])
        if left.timing.start_ms > right.timing.start_ms
    ]
    if inversions:
        return artifact.with_refined_units(
            artifact.effective_units,
            {
                "algorithm": "source-punctuation+vad-rms-edge-v1",
                "changes": [],
                "unresolved": inversions,
                "speech_intervals_ms": [],
                "abstained": "preexisting-order-conflict",
            },
        )
    marks: dict[str, str] = {}
    uncertain_ends: set[str] = set()
    for span in artifact.raw_spans or ():
        if span.coordinates != "model-input":
            continue
        mapping = punctuation_boundaries(span.text, tuple(u.text for u in span.units))
        marks.update({span.units[i].id: punctuation for i, punctuation in mapping.items()})
        # ASR often adds terminal punctuation merely because the model window
        # ended. Do not manufacture a hard subtitle break at a computational cut
        # unless boundary evidence contains a sufficiently wide pause there.
        if span.window and span.cut_reason != "source-end" and span.units:
            cut = round(span.window.core.end * 1000 / artifact.audio.timeline.sample_rate)
            if cut < boundary.duration_ms:
                prior = max((e for _, e in boundary.speech if e <= cut), default=0)
                following = min((s for s, _ in boundary.speech if s >= cut), default=boundary.duration_ms)
                inside_speech = any(s < cut < e for s, e in boundary.speech)
                if inside_speech or not boundary.speech or following - prior < 350:
                    uncertain_ends.add(span.units[-1].id)
    quiet_starts = [a for a, _ in boundary.quiet]
    speech_starts = [a for a, _ in boundary.speech]
    changes = []
    unresolved = []
    output = []
    for index, u in enumerate(artifact.effective_units):
        t = u.timing
        new_text = t.text
        if len(u.raw_ids) == 1 and u.raw_ids[0] in marks and not t.text.endswith(tuple(_MARKS)):
            if u.raw_ids[0] in uncertain_ends:
                unresolved.append(
                    {
                        "unit": u.id,
                        "kind": "chunk-edge-punctuation-untrusted",
                        "start_ms": t.start_ms,
                        "end_ms": t.end_ms,
                    }
                )
            else:
                new_text += marks[u.raw_ids[0]]
                changes.append({"unit": u.id, "kind": "source-punctuation", "suffix": marks[u.raw_ids[0]]})
        start, end = t.start_ms, t.end_ms
        # Never shift/squeeze a whole phrase or segment using word-edge evidence.
        if u.granularity == "word" and end <= boundary.duration_ms:
            a = _edge_quiet(boundary.quiet, quiet_starts, start, start=True)
            b = _edge_quiet(boundary.quiet, quiet_starts, end, start=False)
            if a - start > 350 or end - b > 350:
                unresolved.append({"unit": u.id, "kind": "edge-silence-over-limit", "start_ms": start, "end_ms": end})
            ns = a if 100 <= a - start <= 350 else start
            ne = b if 100 <= end - b <= 350 else end
            # Never introduce a new start-order inversion. Overlapping words can
            # legitimately share an interval, and the next word may not itself be
            # eligible for trimming. Preserve the original start in that case.
            if index + 1 < len(artifact.effective_units) and ns > start:
                next_start = artifact.effective_units[index + 1].timing.start_ms
                if next_start - ns < 20:
                    ns = start
                    unresolved.append(
                        {"unit": u.id, "kind": "edge-trim-order-conflict", "start_ms": start, "end_ms": end}
                    )
            # Refuse outside-speech/overtrimmed results. Interior silence is not
            # grounds for arbitrarily choosing either side of a stretched word.
            idx = bisect_right(speech_starts, ne - 1) - 1
            has_speech = idx >= 0 and boundary.speech[idx][1] > ns
            if ne - ns >= 80 and has_speech and (ns, ne) != (start, end):
                changes.append({"unit": u.id, "kind": "edge-trim", "before": [start, end], "after": [ns, ne]})
                start, end = ns, ne
            elif end - start >= 1000:
                # Flag long word intervals containing reliable interior silence.
                j = bisect_right(quiet_starts, start)
                if (
                    j < len(boundary.quiet)
                    and boundary.quiet[j][0] < end
                    and boundary.quiet[j][1] <= end
                    and boundary.quiet[j][1] - boundary.quiet[j][0] >= 200
                ):
                    unresolved.append(
                        {"unit": u.id, "kind": "interior-silence-needs-realignment", "start_ms": start, "end_ms": end}
                    )
        output.append(replace(u, timing=TimedUnit(new_text, start, end, t.confidence)))
    return artifact.with_refined_units(
        tuple(output),
        {
            "algorithm": "source-punctuation+vad-rms-edge-v1",
            "changes": changes,
            "unresolved": unresolved,
            "vad": {"threshold": 0.35, "speech_pad_ms": 30, "min_silence_ms": 100},
            "speech_intervals_ms": [list(s) for s in boundary.speech],
            "rms_frame_ms": 10,
            "edge_shift_ms": [100, 350],
        },
    )


def refine_from_audio(artifact: AcousticArtifact, audio: AudioSource) -> AcousticArtifact:
    import numpy as np

    if AudioReference.from_audio(audio) != artifact.audio:
        raise ValueError("refinement requires the original normalized audio asset")
    with wave.open(str(audio.path), "rb") as wav:
        waveform = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768
    evidence = detect_speech(audio.audio_id, audio.timeline, waveform)
    return refine_artifact(artifact, build_boundary_evidence(evidence, waveform))
