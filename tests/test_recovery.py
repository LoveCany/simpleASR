from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from wave import open as open_wave

import numpy as np
import pytest

from simpleasr import cli, media
from simpleasr.artifacts import AcousticArtifact, EffectiveUnit, load_artifact, write_artifact
from simpleasr.config import AppConfig
from simpleasr.evidence import EvidenceBundle, RawSpan, RawTiming
from simpleasr.execution import resolve_execution_plan
from simpleasr.media import AudioSource
from simpleasr.recovery import (
    RecoveryPolicy,
    _select_japanese_separator_retry_text,
    _tokenize_japanese_for_aligner,
    open_qwen_aligner,
    recover_artifact,
    recover_from_audio,
    resolve_recovery_runtime,
)
from simpleasr.review import load_review
from simpleasr.staged import LocalTimedUnit
from simpleasr.timeline import AudioTimeline, AudioWindow, SampleRange
from simpleasr.types import TimedUnit, Transcript


def _make_local_aligner_dir(tmp_path: Path, rel: str = "models/Qwen3-ForcedAligner-0.6B") -> Path:
    path = tmp_path / rel
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    return path


def _qwen_artifact(
    tmp_path: Path,
    *,
    raw_units: tuple[RawTiming, ...],
    effective: list[TimedUnit],
    links: tuple[tuple[str, ...], ...],
    duration_samples: int = 80000,
    span_text: str | None = None,
    metadata: dict | None = None,
    device: str = "cpu",
    extra_spans: tuple[RawSpan, ...] = (),
    window: AudioWindow | None = None,
    coordinates: str = "model-input",
    granularity: str = "word",
) -> AcousticArtifact:
    timeline = AudioTimeline(16000, duration_samples)
    audio = AudioSource("source-1", "audio-1", tmp_path / "audio.wav", timeline)
    if window is None and coordinates == "model-input":
        end_first = duration_samples if not extra_spans else extra_spans[0].window.core.start
        window = AudioWindow("audio-1", SampleRange(0, end_first), SampleRange(0, end_first))
    if span_text is None:
        span_text = "".join(unit.text for unit in raw_units)
    span = RawSpan(
        "span-0",
        span_text,
        "Japanese",
        coordinates,
        granularity,
        raw_units,
        window=window,
        cut_reason="source-end" if not extra_spans else "vad-pause",
    )
    spans = (span, *extra_spans)
    cfg = AppConfig(engine="qwen3-asr")
    cfg.inference.device = device
    plan = resolve_execution_plan(cfg, tmp_path)
    transcript = Transcript("qwen3-asr-1.7b", "Japanese", span_text, effective, metadata or {"alignment": "qwen"})
    return AcousticArtifact.from_result(audio, transcript, EvidenceBundle(spans, links), plan=plan, device=device)


def test_safe_recovery_preserves_originals_and_updates_unprojected_only(tmp_path: Path) -> None:
    waveform = np.arange(80000, dtype=np.float32) / 80000.0
    raw = (
        RawTiming("span-0/timing-0", "びっくり", 0.5, 0.8),
        RawTiming("span-0/timing-1", "なんか", 1.2, 1.2),
        RawTiming("span-0/timing-2", "ごめん", 2.0, 2.4),
    )
    eff = [TimedUnit("びっくり", 500, 800), TimedUnit("ごめん。", 2000, 2400)]
    refinement_meta = {
        "algorithm": "source-punctuation+vad-rms-edge-v1",
        "changes": [{"unit": "unit-1", "kind": "source-punctuation", "suffix": "。"}],
        "unresolved": [],
        "speech_intervals_ms": [[500, 800], [1050, 1550], [2000, 2400]],
    }
    artifact = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=eff,
        links=(("span-0/timing-0",), ("span-0/timing-2",)),
        metadata={"alignment": "Qwen3-ForcedAligner-0.6B", "refinement": refinement_meta},
    )
    before_dict = artifact.to_dict()
    calls = []

    def fake_aligner(local_wave: np.ndarray, sr: int, text: str, language: str) -> tuple[LocalTimedUnit, ...]:
        calls.append((local_wave.copy(), sr, text, language))
        return (
            LocalTimedUnit("びっくり", 0.0, 0.32),
            LocalTimedUnit("なんか", 0.64, 0.96),
            LocalTimedUnit("ごめん", 1.52, 1.9),
        )

    recovered = recover_artifact(artifact, waveform, fake_aligner, runtime_metadata={"device": "cpu"})

    assert len(calls) == 1
    expected_slice = waveform[round(0.5 * 16000) : round(2.4 * 16000)]
    assert np.array_equal(calls[0][0], expected_slice)
    assert calls[0][1:] == (16000, "びっくりなんかごめん", "Japanese")

    # Byte-for-byte preservation of raw spans, full recognized text, manifest, and old effective units.
    rec_dict = recovered.to_dict()
    assert rec_dict["raw_spans"] == before_dict["raw_spans"]
    assert rec_dict["manifest"] == before_dict["manifest"]
    assert rec_dict["effective"]["text"] == before_dict["effective"]["text"]
    assert rec_dict["effective"]["metadata"]["refinement"] == refinement_meta
    preserved_old = [u for u in rec_dict["effective"]["units"] if u["id"] in {"unit-0", "unit-1"}]
    assert preserved_old == before_dict["effective"]["units"]

    # Inserted recovered effective unit between anchors with stable ID and exact offset restoration.
    assert [u.id for u in recovered.effective_units] == ["unit-0", "recovered:span-0/timing-1", "unit-1"]
    added = recovered.effective_units[1]
    assert added.raw_ids == ("span-0/timing-1",)
    assert added.granularity == "word"
    assert added.timing == TimedUnit("なんか", 1140, 1460, None)

    # Raw invalid issue remains; only unprojected-timing is reduced.
    assert {(i.code, i.target) for i in artifact.issues} == {
        ("invalid-interval", "span-0/timing-1"),
        ("unprojected-timing", "span-0/timing-1"),
    }
    assert {(i.code, i.target) for i in recovered.issues} == {("invalid-interval", "span-0/timing-1")}

    # Audit metadata includes sample range, text, returned local timestamps, summary, and runtime.
    audit = recovered.to_transcript().metadata["recovery"]
    assert audit["runtime"] == {"device": "cpu"}
    assert audit["summary"]["attempted_groups"] == 1
    assert audit["summary"]["accepted_groups"] == 1
    assert audit["summary"]["accepted_raw_units"] == 1
    assert audit["accepted_raw_ids"] == ["span-0/timing-1"]
    group = audit["groups"][0]
    assert group["status"] == "accepted"
    assert group["input_sample_range"] == [8000, 38400]
    assert group["retry_text"] == "びっくりなんかごめん"
    assert len(group["returned_local_timestamps"]) == 3


@pytest.mark.parametrize("case", ["empty_speech", "anchor_text", "span_text"])
def test_recovery_requires_consistent_text_and_available_speech(tmp_path: Path, case: str) -> None:
    raw = (
        RawTiming("span-0/timing-0", "A", 0.5, 0.8),
        RawTiming("span-0/timing-1", "B", 1.2, 1.2),
        RawTiming("span-0/timing-2", "C", 2.0, 2.4),
    )
    artifact = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[TimedUnit("X" if case == "anchor_text" else "A", 500, 800), TimedUnit("C", 2000, 2400)],
        links=(("span-0/timing-0",), ("span-0/timing-2",)),
        span_text="AXC" if case == "span_text" else "ABC",
        metadata={"refinement": {"speech_intervals_ms": []}} if case == "empty_speech" else None,
    )
    recovered = recover_artifact(artifact, np.zeros(80000, dtype=np.float32), lambda *_: pytest.fail("no retry"))
    assert recovered.effective_units == artifact.effective_units
    assert recovered.to_transcript().metadata["recovery"]["summary"]["attempted_groups"] == 0


def test_multi_token_group_recovery(tmp_path: Path) -> None:
    waveform = np.zeros(80000, dtype=np.float32)
    raw = (
        RawTiming("span-0/timing-0", "ね", 0.5, 0.8),
        RawTiming("span-0/timing-1", "はい", 0.9, 0.9),
        RawTiming("span-0/timing-2", "はい", 1.2, 1.2),
        RawTiming("span-0/timing-3", "改め", 1.8, 2.2),
    )
    artifact = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[TimedUnit("ね", 500, 800), TimedUnit("改め", 1800, 2200)],
        links=(("span-0/timing-0",), ("span-0/timing-3",)),
        span_text="ねはいはい改め",
    )

    def fake_aligner(_wave, _sr, text, _lang):
        assert text == "ねはいはい改め"
        return (
            LocalTimedUnit("ね", 0.0, 0.3),
            LocalTimedUnit("はい", 0.4, 0.7),
            LocalTimedUnit("はい", 0.8, 1.1),
            LocalTimedUnit("改め", 1.3, 1.7),
        )

    recovered = recover_artifact(artifact, waveform, fake_aligner)
    assert [(u.id, u.timing.text, u.timing.start_ms, u.timing.end_ms) for u in recovered.effective_units] == [
        ("unit-0", "ね", 500, 800),
        ("recovered:span-0/timing-1", "はい", 900, 1200),
        ("recovered:span-0/timing-2", "はい", 1300, 1600),
        ("unit-1", "改め", 1800, 2200),
    ]


@pytest.mark.parametrize(
    "case, expected_reason",
    [
        ("no_gap", "insufficient-gap"),
        ("edge_start", "edge-no-bracket-anchors"),
        ("edge_end", "edge-no-bracket-anchors"),
        ("window_too_short", "window-out-of-bounds"),
        ("window_too_long", "window-out-of-bounds"),
        ("raw_point_outside", "raw-point-outside-anchor-gap"),
        ("no_lexical_gain", "no-lexical-gain"),
        ("speech_absent_gap", "speech-absent-in-gap"),
        ("overlap_existing_unit", "gap-overlaps-existing-effective-unit"),
    ],
)
def test_screening_rejects_ineligible_groups_without_calling_aligner(
    tmp_path: Path, case: str, expected_reason: str
) -> None:
    duration_samples = 240000 if case == "window_too_long" else 80000
    waveform = np.zeros(duration_samples, dtype=np.float32)
    metadata = None
    if case == "no_gap":
        raw = (
            RawTiming("span-0/timing-0", "A", 0.5, 1.0),
            RawTiming("span-0/timing-1", "B", 1.0, 1.0),
            RawTiming("span-0/timing-2", "C", 1.0, 1.5),
        )
        eff = [TimedUnit("A", 500, 1000), TimedUnit("C", 1000, 1500)]
        links = (("span-0/timing-0",), ("span-0/timing-2",))
    elif case == "edge_start":
        raw = (RawTiming("span-0/timing-0", "A", 0.5, 0.5), RawTiming("span-0/timing-1", "B", 0.6, 1.2))
        eff = [TimedUnit("B", 600, 1200)]
        links = (("span-0/timing-1",),)
    elif case == "edge_end":
        raw = (RawTiming("span-0/timing-0", "A", 0.5, 1.0), RawTiming("span-0/timing-1", "B", 1.2, 1.2))
        eff = [TimedUnit("A", 500, 1000)]
        links = (("span-0/timing-0",),)
    elif case == "window_too_short":
        raw = (
            RawTiming("span-0/timing-0", "A", 0.5, 0.6),
            RawTiming("span-0/timing-1", "B", 0.65, 0.65),
            RawTiming("span-0/timing-2", "C", 0.72, 0.85),
        )
        eff = [TimedUnit("A", 500, 600), TimedUnit("C", 720, 850)]
        links = (("span-0/timing-0",), ("span-0/timing-2",))
    elif case == "window_too_long":
        raw = (
            RawTiming("span-0/timing-0", "A", 0.5, 1.0),
            RawTiming("span-0/timing-1", "B", 5.0, 5.0),
            RawTiming("span-0/timing-2", "C", 11.0, 11.5),
        )
        eff = [TimedUnit("A", 500, 1000), TimedUnit("C", 11000, 11500)]
        links = (("span-0/timing-0",), ("span-0/timing-2",))
    elif case == "raw_point_outside":
        raw = (
            RawTiming("span-0/timing-0", "A", 0.5, 0.8),
            RawTiming("span-0/timing-1", "B", 0.4, 0.4),
            RawTiming("span-0/timing-2", "C", 1.2, 1.6),
        )
        eff = [TimedUnit("A", 500, 800), TimedUnit("C", 1200, 1600)]
        links = (("span-0/timing-0",), ("span-0/timing-2",))
    elif case == "no_lexical_gain":
        raw = (
            RawTiming("span-0/timing-0", "A", 0.5, 0.8),
            RawTiming("span-0/timing-1", "、", 1.0, 1.0),
            RawTiming("span-0/timing-2", "C", 1.2, 1.6),
        )
        eff = [TimedUnit("A", 500, 800), TimedUnit("C", 1200, 1600)]
        links = (("span-0/timing-0",), ("span-0/timing-2",))
    elif case == "speech_absent_gap":
        raw = (
            RawTiming("span-0/timing-0", "A", 0.5, 0.8),
            RawTiming("span-0/timing-1", "B", 1.0, 1.0),
            RawTiming("span-0/timing-2", "C", 1.4, 1.8),
        )
        eff = [TimedUnit("A", 500, 800), TimedUnit("C", 1400, 1800)]
        links = (("span-0/timing-0",), ("span-0/timing-2",))
        metadata = {"refinement": {"speech_intervals_ms": [[500, 800], [1400, 1800]]}}
    else:
        raw = (
            RawTiming("span-0/timing-0", "X", 0.4, 1.1),
            RawTiming("span-0/timing-1", "A", 0.5, 0.8),
            RawTiming("span-0/timing-2", "B", 1.0, 1.0),
            RawTiming("span-0/timing-3", "C", 1.4, 1.8),
        )
        eff = [TimedUnit("X", 400, 1100), TimedUnit("A", 500, 800), TimedUnit("C", 1400, 1800)]
        links = (("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",))

    artifact = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=eff,
        links=links,
        duration_samples=duration_samples,
        metadata=metadata,
    )
    called = False

    def unexpected_aligner(*_args):
        nonlocal called
        called = True
        return ()

    recovered = recover_artifact(artifact, waveform, unexpected_aligner)
    assert not called
    assert recovered.effective_units == artifact.effective_units
    audit = recovered.to_transcript().metadata["recovery"]
    assert audit["summary"]["attempted_groups"] == 0
    assert audit["summary"]["accepted_groups"] == 0
    assert audit["groups"][0]["reason"] == expected_reason


@pytest.mark.parametrize(
    "case, returned, expected_reason",
    [
        (
            "token_mismatch",
            (
                LocalTimedUnit("びっくり", 0.0, 0.3),
                LocalTimedUnit("なん", 0.5, 0.7),
                LocalTimedUnit("か", 0.7, 0.9),
                LocalTimedUnit("ごめん", 1.5, 1.9),
            ),
            "token-sequence-mismatch",
        ),
        (
            "nonfinite",
            (
                LocalTimedUnit("びっくり", 0.0, 0.3),
                LocalTimedUnit("なんか", float("nan"), 0.8),
                LocalTimedUnit("ごめん", 1.5, 1.9),
            ),
            "invalid-or-out-of-window-interval",
        ),
        (
            "inverted",
            (
                LocalTimedUnit("びっくり", 0.0, 0.3),
                LocalTimedUnit("なんか", 0.9, 0.6),
                LocalTimedUnit("ごめん", 1.5, 1.9),
            ),
            "invalid-or-out-of-window-interval",
        ),
        (
            "outside_window",
            (
                LocalTimedUnit("びっくり", 0.0, 0.3),
                LocalTimedUnit("なんか", 0.6, 0.9),
                LocalTimedUnit("ごめん", 1.5, 2.5),
            ),
            "invalid-or-out-of-window-interval",
        ),
        (
            "overlap_returned",
            (
                LocalTimedUnit("びっくり", 0.0, 0.5),
                LocalTimedUnit("なんか", 0.4, 0.9),
                LocalTimedUnit("ごめん", 1.5, 1.9),
            ),
            "non-monotonic-or-overlapping-returned-intervals",
        ),
        (
            "anchor_drift",
            (
                LocalTimedUnit("びっくり", 0.0, 0.6),
                LocalTimedUnit("なんか", 0.8, 1.1),
                LocalTimedUnit("ごめん", 1.5, 1.9),
            ),
            "anchor-drift-over-tolerance",
        ),
        (
            "too_short",
            (
                LocalTimedUnit("びっくり", 0.0, 0.3),
                LocalTimedUnit("なんか", 0.6, 0.66),
                LocalTimedUnit("ごめん", 1.5, 1.9),
            ),
            "recovered-token-too-short",
        ),
        (
            "outside_original_gap",
            (
                LocalTimedUnit("びっくり", 0.0, 0.2),
                LocalTimedUnit("なんか", 0.22, 0.45),
                LocalTimedUnit("ごめん", 1.5, 1.9),
            ),
            "recovered-token-outside-original-gap",
        ),
        (
            "speech_absent_token",
            (
                LocalTimedUnit("びっくり", 0.0, 0.3),
                LocalTimedUnit("なんか", 0.5, 0.7),
                LocalTimedUnit("ごめん", 1.5, 1.9),
            ),
            "recovered-token-speech-absent",
        ),
    ],
)
def test_alignment_verification_rejects_bad_predictions(
    tmp_path: Path, case: str, returned: tuple[LocalTimedUnit, ...], expected_reason: str
) -> None:
    waveform = np.zeros(80000, dtype=np.float32)
    raw = (
        RawTiming("span-0/timing-0", "びっくり", 0.5, 0.8),
        RawTiming("span-0/timing-1", "なんか", 1.2, 1.2),
        RawTiming("span-0/timing-2", "ごめん", 2.0, 2.4),
    )
    metadata = None
    if case == "speech_absent_token":
        # Gap [800, 2000] has speech only in [1500, 1800], while aligner places token at 500+500..700 = [1000, 1200].
        metadata = {"refinement": {"speech_intervals_ms": [[500, 800], [1500, 1800], [2000, 2400]]}}
    artifact = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[TimedUnit("びっくり", 500, 800), TimedUnit("ごめん", 2000, 2400)],
        links=(("span-0/timing-0",), ("span-0/timing-2",)),
        metadata=metadata,
    )
    recovered = recover_artifact(
        artifact, waveform, lambda *_args: returned, policy=RecoveryPolicy(anchor_tolerance_ms=240)
    )
    assert recovered.effective_units == artifact.effective_units
    audit = recovered.to_transcript().metadata["recovery"]
    assert audit["summary"]["attempted_groups"] == 1
    assert audit["summary"]["accepted_groups"] == 0
    assert audit["summary"]["rejected_groups"] == 1
    assert audit["groups"][0]["reason"] == expected_reason


def test_cross_span_omissions_are_never_recovered(tmp_path: Path) -> None:
    waveform = np.zeros(64000, dtype=np.float32)
    span1 = RawSpan(
        "span-1",
        "次",
        "Japanese",
        "model-input",
        "word",
        (RawTiming("span-1/timing-0", "次", 0.2, 0.6),),
        window=AudioWindow("audio-1", SampleRange(32000, 64000), SampleRange(32000, 64000)),
        cut_reason="source-end",
    )
    artifact = _qwen_artifact(
        tmp_path,
        raw_units=(RawTiming("span-0/timing-0", "前", 0.5, 0.8), RawTiming("span-0/timing-1", "欠落", 1.2, 1.2)),
        effective=[TimedUnit("前", 500, 800), TimedUnit("次", 2200, 2600)],
        links=(("span-0/timing-0",), ("span-1/timing-0",)),
        duration_samples=64000,
        span_text="前欠落",
        extra_spans=(span1,),
    )
    recovered = recover_artifact(artifact, waveform, lambda *_args: pytest.fail("must not align cross-span"))
    assert recovered.effective_units == artifact.effective_units
    assert recovered.to_transcript().metadata["recovery"]["groups"][0]["reason"] == "edge-no-bracket-anchors"


def test_repeat_recovery_is_rejected_and_owning_boundary_enforces_invariants(tmp_path: Path) -> None:
    waveform = np.zeros(80000, dtype=np.float32)
    raw = (
        RawTiming("span-0/timing-0", "びっくり", 0.5, 0.8),
        RawTiming("span-0/timing-1", "なんか", 1.2, 1.2),
        RawTiming("span-0/timing-2", "ごめん", 2.0, 2.4),
    )
    artifact = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[TimedUnit("びっくり", 500, 800), TimedUnit("ごめん", 2000, 2400)],
        links=(("span-0/timing-0",), ("span-0/timing-2",)),
    )
    recovered = recover_artifact(
        artifact,
        waveform,
        lambda *_args: (
            LocalTimedUnit("びっくり", 0.0, 0.3),
            LocalTimedUnit("なんか", 0.6, 0.9),
            LocalTimedUnit("ごめん", 1.5, 1.9),
        ),
    )
    with pytest.raises(ValueError, match="already recovered"):
        recover_artifact(recovered, waveform, lambda *_args: ())
    with pytest.raises(ValueError, match="already recovered"):
        recovered.with_recovered_units(recovered.effective_units, {"algorithm": "x"})

    # Owning boundary rejects altering existing unit or text or duplicating raw link or overlapping.
    mutated = (
        EffectiveUnit("unit-0", TimedUnit("びっくり", 510, 800), ("span-0/timing-0",), "word"),
        artifact.effective_units[1],
    )
    with pytest.raises(ValueError, match="preserve all existing"):
        artifact.with_recovered_units(mutated, {"algorithm": "x"})

    wrong_text = (
        artifact.effective_units[0],
        EffectiveUnit("recovered:span-0/timing-1", TimedUnit("別語", 1000, 1200), ("span-0/timing-1",), "word"),
        artifact.effective_units[1],
    )
    with pytest.raises(ValueError, match="text must match"):
        artifact.with_recovered_units(wrong_text, {"algorithm": "x"})

    overlapping = (
        artifact.effective_units[0],
        EffectiveUnit("recovered:span-0/timing-1", TimedUnit("なんか", 750, 1200), ("span-0/timing-1",), "word"),
        artifact.effective_units[1],
    )
    with pytest.raises(ValueError, match="overlaps"):
        artifact.with_recovered_units(overlapping, {"algorithm": "x"})

    wrong_order_raw = (
        RawTiming("span-0/timing-0", "A", 0.5, 0.8),
        RawTiming("span-0/timing-1", "B", 1.2, 1.2),
        RawTiming("span-0/timing-2", "C", 1.2, 1.2),
        RawTiming("span-0/timing-3", "D", 2.0, 2.4),
    )
    ordered = _qwen_artifact(
        tmp_path,
        raw_units=wrong_order_raw,
        effective=[TimedUnit("A", 500, 800), TimedUnit("D", 2000, 2400)],
        links=(("span-0/timing-0",), ("span-0/timing-3",)),
    )
    reversed_recovery = (
        ordered.effective_units[0],
        EffectiveUnit("recovered:C", TimedUnit("C", 900, 1100), ("span-0/timing-2",), "word"),
        EffectiveUnit("recovered:B", TimedUnit("B", 1200, 1400), ("span-0/timing-1",), "word"),
        ordered.effective_units[1],
    )
    with pytest.raises(ValueError, match="raw order"):
        ordered.with_recovered_units(reversed_recovery, {"algorithm": "x"})


def test_runtime_manifest_validation_and_local_only_aligner_cleanup(tmp_path: Path, monkeypatch) -> None:
    _make_local_aligner_dir(tmp_path)
    raw = (
        RawTiming("span-0/timing-0", "A", 0.5, 0.8),
        RawTiming("span-0/timing-1", "B", 1.2, 1.2),
        RawTiming("span-0/timing-2", "C", 2.0, 2.4),
    )
    artifact = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[TimedUnit("A", 500, 800), TimedUnit("C", 2000, 2400)],
        links=(("span-0/timing-0",), ("span-0/timing-2",)),
        device="cpu",
    )
    # Note: qwen3_asr directory intentionally does NOT exist! Only aligner is required.
    cfg = AppConfig(engine="qwen3-asr")
    cfg.inference.device = "cpu"
    runtime = resolve_recovery_runtime(artifact, cfg, tmp_path)
    assert runtime.device == "cpu"
    assert runtime.precision == "float32"
    assert runtime.language == "Japanese"

    with monkeypatch.context() as patch:
        patch.setattr("simpleasr.recovery.version", lambda _: "0.0.999")
        with pytest.raises(ValueError, match="version recorded"):
            resolve_recovery_runtime(artifact, cfg, tmp_path)

    # Device mismatch rejected.
    bad_dev = AppConfig(engine="qwen3-asr")
    bad_dev.inference.device = "cuda:0"
    with pytest.raises(ValueError, match="device"):
        resolve_recovery_runtime(artifact, bad_dev, tmp_path)

    # Model path mismatch rejected.
    other_dir = _make_local_aligner_dir(tmp_path, "models/other-aligner")
    bad_model = AppConfig(engine="qwen3-asr")
    bad_model.inference.device = "cpu"
    bad_model.models.qwen3_aligner = str(other_dir)
    with pytest.raises(ValueError, match="model path"):
        resolve_recovery_runtime(artifact, bad_model, tmp_path)

    # Language mismatch rejected.
    bad_lang = AppConfig(engine="qwen3-asr")
    bad_lang.inference.device = "cpu"
    bad_lang.inference.language = "en"
    with pytest.raises(ValueError, match="language"):
        resolve_recovery_runtime(artifact, bad_lang, tmp_path)

    # Aligner loader loads ONLY Qwen3ForcedAligner with local_files_only=True and releases GPU on failure.
    moves: list[str] = []
    cache_clears = []
    loaded_kwargs = {}

    class FakeModel:
        def to(self, dev):
            moves.append(str(dev))
            return self

    class FakeForcedAligner:
        def __init__(self):
            self.model = FakeModel()

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            loaded_kwargs["path"] = path
            loaded_kwargs["kwargs"] = kwargs
            return cls()

        def align(self, audio, text, language):
            raise RuntimeError("injected aligner failure")

    fake_torch = SimpleNamespace(
        bfloat16="bf16",
        float32="fp32",
        cuda=SimpleNamespace(empty_cache=lambda: cache_clears.append(1), OutOfMemoryError=MemoryError),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "qwen_asr", SimpleNamespace(Qwen3ForcedAligner=FakeForcedAligner))

    cuda_art = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[TimedUnit("A", 500, 800), TimedUnit("C", 2000, 2400)],
        links=(("span-0/timing-0",), ("span-0/timing-2",)),
        device="cuda:0",
    )
    cuda_cfg = AppConfig(engine="qwen3-asr")
    cuda_cfg.inference.device = "cuda:0"
    cuda_runtime = resolve_recovery_runtime(cuda_art, cuda_cfg, tmp_path)
    with pytest.raises(RuntimeError, match="injected aligner failure"):
        with open_qwen_aligner(cuda_runtime) as aligner:
            aligner(np.zeros(16000, dtype=np.float32), 16000, "ABC", "Japanese")
    assert loaded_kwargs["kwargs"]["local_files_only"] is True
    assert loaded_kwargs["kwargs"]["device_map"] == "cuda:0"
    assert loaded_kwargs["kwargs"]["dtype"] == "bf16"
    assert moves == ["cpu"]
    assert len(cache_clears) >= 1


def test_cli_recover_artifact_path_safety_and_end_to_end(tmp_path: Path, monkeypatch) -> None:
    _make_local_aligner_dir(tmp_path)
    source = tmp_path / "clip.wav"
    source.write_bytes(b"fake-media")
    cfg_path = tmp_path / "config.json"
    cfg_data = {
        "engine": "qwen3-asr",
        "models": {"qwen3_aligner": "models/Qwen3-ForcedAligner-0.6B"},
        "inference": {"language": "ja", "device": "cpu", "precision": "auto"},
    }
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

    def decode(command, **kwargs):
        with open_wave(command[-1], "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\0\0" * 80000)
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(media, "require_ffmpeg", lambda: "fake-ffmpeg")
    monkeypatch.setattr(media.subprocess, "run", decode)

    with media.open_media(source) as m:
        audio = m.decode_audio()
        raw = (
            RawTiming("span-0/timing-0", "びっくり", 0.5, 0.8),
            RawTiming("span-0/timing-1", "なんか", 1.2, 1.2),
            RawTiming("span-0/timing-2", "ごめん", 2.0, 2.4),
        )
        span = RawSpan(
            "span-0",
            "びっくりなんかごめん",
            "Japanese",
            "model-input",
            "word",
            raw,
            window=AudioWindow(audio.audio_id, audio.timeline.source_range, audio.timeline.source_range),
            cut_reason="source-end",
        )
        cfg_obj = AppConfig(engine="qwen3-asr")
        cfg_obj.inference.device = "cpu"
        plan = resolve_execution_plan(cfg_obj, tmp_path)
        art = AcousticArtifact.from_result(
            audio,
            Transcript(
                "qwen3-asr-1.7b",
                "Japanese",
                "びっくりなんかごめん",
                [TimedUnit("びっくり", 500, 800), TimedUnit("ごめん", 2000, 2400)],
            ),
            EvidenceBundle((span,), (("span-0/timing-0",), ("span-0/timing-2",))),
            plan=plan,
            device="cpu",
        )
    orig_path = tmp_path / "orig.acoustic.json"
    write_artifact(orig_path, art)
    orig_bytes = orig_path.read_bytes()

    # Path collisions (config, media, input, duplicate outputs) fail before model loading.
    monkeypatch.setattr(
        "simpleasr.recovery.open_qwen_aligner",
        lambda _rt: pytest.fail("collision must fail before loading aligner"),
    )
    for bad_args in (
        [
            "recover-artifact",
            str(orig_path),
            "--media",
            str(source),
            "--acoustic-json",
            str(orig_path),
            "-o",
            str(tmp_path / "out.ass"),
            "-c",
            str(cfg_path),
        ],
        [
            "recover-artifact",
            str(orig_path),
            "--media",
            str(source),
            "--acoustic-json",
            str(cfg_path),
            "-o",
            str(tmp_path / "out.ass"),
            "-c",
            str(cfg_path),
        ],
        [
            "recover-artifact",
            str(orig_path),
            "--media",
            str(source),
            "--acoustic-json",
            str(tmp_path / "rec.json"),
            "-o",
            str(source),
            "-c",
            str(cfg_path),
        ],
        [
            "recover-artifact",
            str(orig_path),
            "--media",
            str(source),
            "--acoustic-json",
            str(tmp_path / "same.json"),
            "--review-json",
            str(tmp_path / "same.json"),
            "-o",
            str(tmp_path / "out.ass"),
            "-c",
            str(cfg_path),
        ],
    ):
        with pytest.raises(ValueError, match="distinct"):
            cli.run(cli.build_parser().parse_args(bad_args))

    existing = tmp_path / "existing.acoustic.json"
    existing.write_bytes(orig_bytes)
    with pytest.raises(ValueError, match="already exists"):
        cli.run(
            cli.build_parser().parse_args(
                [
                    "recover-artifact",
                    str(orig_path),
                    "--media",
                    str(source),
                    "--acoustic-json",
                    str(existing),
                    "-o",
                    str(tmp_path / "out.ass"),
                    "-c",
                    str(cfg_path),
                ]
            )
        )
    assert existing.read_bytes() == orig_bytes

    # Successful replay with fake aligner leaves original artifact untouched.
    from contextlib import contextmanager

    @contextmanager
    def fake_open(_runtime):
        yield lambda _w, _sr, _t, _l: (
            LocalTimedUnit("びっくり", 0.0, 0.3),
            LocalTimedUnit("なんか", 0.6, 0.9),
            LocalTimedUnit("ごめん", 1.5, 1.9),
        )

    monkeypatch.setattr("simpleasr.recovery.open_qwen_aligner", fake_open)
    out_acoustic = tmp_path / "rec.acoustic.json"
    out_review = tmp_path / "rec.review.json"
    out_ass = tmp_path / "rec.ass"
    rc = cli.run(
        cli.build_parser().parse_args(
            [
                "recover-artifact",
                str(orig_path),
                "--media",
                str(source),
                "--acoustic-json",
                str(out_acoustic),
                "--review-json",
                str(out_review),
                "-o",
                str(out_ass),
                "-c",
                str(cfg_path),
            ]
        )
    )
    assert rc == 0
    assert orig_path.read_bytes() == orig_bytes
    loaded = load_artifact(out_acoustic)
    assert [u.timing.text for u in loaded.effective_units] == ["びっくり", "なんか", "ごめん"]
    cues, _ = load_review(out_review)
    assert "なんか" in "".join(c.text for c in cues)
    assert out_ass.is_file()


def test_additional_safety_guards_precision_audio_padding_and_shared_anchor(tmp_path: Path) -> None:
    _make_local_aligner_dir(tmp_path)
    # 1. Non-Qwen artifact rejected.
    timeline = AudioTimeline(16000, 80000)
    audio = AudioSource("src", "aud", tmp_path / "audio.wav", timeline)
    whisper_plan = resolve_execution_plan(AppConfig(engine="faster-whisper-v3"), tmp_path)
    whisper_span = RawSpan(
        "span-0",
        "hello",
        "ja",
        "normalized-audio",
        "word",
        (RawTiming("span-0/timing-0", "hello", 0.1, 0.5),),
    )
    whisper_art = AcousticArtifact.from_result(
        audio,
        Transcript("faster-whisper-v3", "ja", "hello", [TimedUnit("hello", 100, 500)]),
        EvidenceBundle((whisper_span,), (("span-0/timing-0",),)),
        plan=whisper_plan,
        device="cpu",
    )
    with pytest.raises(ValueError, match="only Qwen3-ASR"):
        recover_artifact(whisper_art, np.zeros(80000, dtype=np.float32), lambda *_args: ())

    # 2. Precision mismatch and audio identity mismatch rejected.
    raw = (
        RawTiming("span-0/timing-0", "A", 0.5, 0.8),
        RawTiming("span-0/timing-1", "B", 1.2, 1.2),
        RawTiming("span-0/timing-2", "C", 2.0, 2.4),
    )
    cuda_art = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[TimedUnit("A", 500, 800), TimedUnit("C", 2000, 2400)],
        links=(("span-0/timing-0",), ("span-0/timing-2",)),
        device="cuda:0",
    )
    bad_prec = AppConfig(engine="qwen3-asr")
    bad_prec.inference.device = "cuda:0"
    bad_prec.inference.precision = "float16"
    with pytest.raises(ValueError, match="precision"):
        resolve_recovery_runtime(cuda_art, bad_prec, tmp_path)

    wrong_audio = AudioSource("different", "different", tmp_path / "audio.wav", timeline)
    good_cfg = AppConfig(engine="qwen3-asr")
    good_cfg.inference.device = "cuda:0"
    with pytest.raises(ValueError, match="original normalized audio"):
        recover_from_audio(cuda_art, wrong_audio, good_cfg, tmp_path)

    # 3. Synthetic padding raw timing rejected without calling aligner.
    padded_window = AudioWindow("audio-1", SampleRange(0, 80000), SampleRange(0, 80000), padding_after=16000)
    padded_art = _qwen_artifact(
        tmp_path,
        raw_units=(
            RawTiming("span-0/timing-0", "A", 0.5, 0.8),
            RawTiming("span-0/timing-1", "B", 5.5, 5.5),
            RawTiming("span-0/timing-2", "C", 2.0, 2.4),
        ),
        effective=[TimedUnit("A", 500, 800), TimedUnit("C", 2000, 2400)],
        links=(("span-0/timing-0",), ("span-0/timing-2",)),
        window=padded_window,
    )
    rec_pad = recover_artifact(
        padded_art, np.zeros(80000, dtype=np.float32), lambda *_args: pytest.fail("must not run")
    )
    assert rec_pad.to_transcript().metadata["recovery"]["groups"][0]["reason"] == "raw-timing-outside-model-input"

    # 4. Two adjacent groups sharing a middle anchor recover safely without moving the shared anchor.
    shared_raw = (
        RawTiming("span-0/timing-0", "あ", 0.5, 0.8),
        RawTiming("span-0/timing-1", "い", 1.1, 1.1),
        RawTiming("span-0/timing-2", "う", 1.5, 1.8),
        RawTiming("span-0/timing-3", "え", 2.1, 2.1),
        RawTiming("span-0/timing-4", "お", 2.5, 2.9),
    )
    shared_art = _qwen_artifact(
        tmp_path,
        raw_units=shared_raw,
        effective=[TimedUnit("あ", 500, 800), TimedUnit("う", 1500, 1800), TimedUnit("お", 2500, 2900)],
        links=(("span-0/timing-0",), ("span-0/timing-2",), ("span-0/timing-4",)),
        span_text="あいうえお",
    )

    def shared_aligner(_w, _sr, text, _lang):
        if text == "あいう":
            return (LocalTimedUnit("あ", 0.0, 0.3), LocalTimedUnit("い", 0.5, 0.8), LocalTimedUnit("う", 1.0, 1.3))
        assert text == "うえお"
        return (LocalTimedUnit("う", 0.0, 0.3), LocalTimedUnit("え", 0.5, 0.8), LocalTimedUnit("お", 1.0, 1.4))

    rec_shared = recover_artifact(shared_art, np.zeros(80000, dtype=np.float32), shared_aligner)
    assert [(u.id, u.timing.text, u.timing.start_ms, u.timing.end_ms) for u in rec_shared.effective_units] == [
        ("unit-0", "あ", 500, 800),
        ("recovered:span-0/timing-1", "い", 1000, 1300),
        ("unit-1", "う", 1500, 1800),
        ("recovered:span-0/timing-3", "え", 2000, 2300),
        ("unit-2", "お", 2500, 2900),
    ]


def test_japanese_retokenization_retry_recovers_space_and_comma_separated_groups(tmp_path: Path) -> None:
    """Demonstrate Nagisa re-tokenization regression before fix and exact-boundary recovery after."""
    waveform = np.zeros(80000, dtype=np.float32)

    # Case 1: Space-separated retry (MC span-3/timing-7..8: '越しいただきありがとうござい' shifts 'い').
    assert _tokenize_japanese_for_aligner("越しいただきありがとうござい") == (
        "越し",
        "いただき",
        "ありがとう",
        "ござい",
    )
    assert _tokenize_japanese_for_aligner("越しい ただき ありがとう ござい") == (
        "越しい",
        "ただき",
        "ありがとう",
        "ござい",
    )

    raw_space = (
        RawTiming("span-0/timing-0", "越しい", 0.5, 0.82),
        RawTiming("span-0/timing-1", "ただき", 0.82, 0.82),
        RawTiming("span-0/timing-2", "ありがとう", 1.06, 1.06),
        RawTiming("span-0/timing-3", "ござい", 1.78, 2.1),
    )
    art_space = _qwen_artifact(
        tmp_path,
        raw_units=raw_space,
        effective=[TimedUnit("越しい", 500, 820), TimedUnit("ござい", 1780, 2100)],
        links=(("span-0/timing-0",), ("span-0/timing-3",)),
        metadata={"refinement": {"speech_intervals_ms": [[400, 2200]]}},
    )
    seen_space: list[str] = []

    def nagisa_space_aligner(_wave, _sr, text: str, _lang: str) -> tuple[LocalTimedUnit, ...]:
        seen_space.append(text)
        tokens = _tokenize_japanese_for_aligner(text)
        assert tokens is not None
        if tokens == ("越し", "いただき", "ありがとう", "ござい"):
            return (
                LocalTimedUnit("越し", 0.08, 0.32),
                LocalTimedUnit("いただき", 0.32, 0.64),
                LocalTimedUnit("ありがとう", 0.8, 1.28),
                LocalTimedUnit("ござい", 1.36, 1.6),
            )
        assert tokens == ("越しい", "ただき", "ありがとう", "ござい")
        return (
            LocalTimedUnit("越しい", 0.0, 0.32),
            LocalTimedUnit("ただき", 0.56, 0.64),
            LocalTimedUnit("ありがとう", 0.8, 1.28),
            LocalTimedUnit("ござい", 1.36, 1.6),
        )

    rec_space = recover_artifact(art_space, waveform, nagisa_space_aligner)
    assert seen_space == ["越しいただきありがとうござい", "越しい ただき ありがとう ござい"]
    assert [(u.id, u.timing.text, u.timing.start_ms, u.timing.end_ms) for u in rec_space.effective_units] == [
        ("unit-0", "越しい", 500, 820),
        ("recovered:span-0/timing-1", "ただき", 1060, 1140),
        ("recovered:span-0/timing-2", "ありがとう", 1300, 1780),
        ("unit-1", "ござい", 1780, 2100),
    ]
    audit_space = rec_space.to_transcript().metadata["recovery"]
    assert audit_space["summary"]["tokenization_retry_groups"] == 1
    assert audit_space["summary"]["accepted_raw_units"] == 2
    group_space = audit_space["groups"][0]
    assert group_space["retry_text"] == "越しい ただき ありがとう ござい"
    assert group_space["tokenization_retry"]["initial_retry_text"] == "越しいただきありがとうござい"
    assert group_space["tokenization_retry"]["separator"] == " "
    assert [t["text"] for t in group_space["tokenization_retry"]["initial_returned_local_timestamps"]] == [
        "越し",
        "いただき",
        "ありがとう",
        "ござい",
    ]

    # Case 2: Japanese comma fallback when both concatenated and space-separated merge ('まし' + 'て' -> 'まして'),
    # while preserving refined source punctuation on the existing effective anchors.
    assert _tokenize_japanese_for_aligner("まして塩止め") == ("まして", "塩止め")
    assert _tokenize_japanese_for_aligner("まし て 塩止め") == ("まして", "塩止め")
    assert _tokenize_japanese_for_aligner("まし、て、塩止め") == ("まし", "て", "塩止め")

    raw_comma = (
        RawTiming("span-0/timing-0", "まし", 0.5, 0.74),
        RawTiming("span-0/timing-1", "て", 0.74, 0.74),
        RawTiming("span-0/timing-2", "塩止め", 1.46, 1.78),
    )
    art_comma = _qwen_artifact(
        tmp_path,
        raw_units=raw_comma,
        effective=[TimedUnit("まし、", 500, 740), TimedUnit("塩止め。", 1460, 1780)],
        links=(("span-0/timing-0",), ("span-0/timing-2",)),
        span_text="まし、て、塩止め。",
        metadata={"refinement": {"speech_intervals_ms": [[400, 1900]]}},
    )
    seen_comma: list[str] = []

    def nagisa_comma_aligner(_wave, _sr, text: str, _lang: str) -> tuple[LocalTimedUnit, ...]:
        seen_comma.append(text)
        tokens = _tokenize_japanese_for_aligner(text)
        assert tokens is not None
        if tokens == ("まして", "塩止め"):
            return (LocalTimedUnit("まして", 0.0, 0.56), LocalTimedUnit("塩止め", 0.96, 1.28))
        assert tokens == ("まし", "て", "塩止め")
        return (
            LocalTimedUnit("まし", 0.0, 0.24),
            LocalTimedUnit("て", 0.24, 0.56),
            LocalTimedUnit("塩止め", 0.96, 1.28),
        )

    rec_comma = recover_artifact(art_comma, waveform, nagisa_comma_aligner)
    assert seen_comma == ["まして塩止め", "まし、て、塩止め"]
    assert [(u.id, u.timing.text, u.timing.start_ms, u.timing.end_ms) for u in rec_comma.effective_units] == [
        ("unit-0", "まし、", 500, 740),
        ("recovered:span-0/timing-1", "て", 740, 1060),
        ("unit-1", "塩止め。", 1460, 1780),
    ]
    assert rec_comma.to_transcript().metadata["recovery"]["groups"][0]["tokenization_retry"]["separator"] == "、"


def test_japanese_retokenization_retry_repeated_tokens_preserves_order_and_provenance(tmp_path: Path) -> None:
    """Repeated omitted tokens ('はい', 'はい') must recover distinct sequential units without swapping."""
    waveform = np.zeros(80000, dtype=np.float32)
    assert _tokenize_japanese_for_aligner("ねはいはい改め") == ("ねはい", "はい", "改め")
    assert _tokenize_japanese_for_aligner("ね はい はい 改め") == ("ね", "はい", "はい", "改め")

    raw = (
        RawTiming("span-0/timing-0", "ね", 0.5, 0.8),
        RawTiming("span-0/timing-1", "はい", 0.8, 0.8),
        RawTiming("span-0/timing-2", "はい", 1.2, 1.2),
        RawTiming("span-0/timing-3", "改め", 1.8, 2.2),
    )
    art = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[TimedUnit("ね。", 500, 800), TimedUnit("改め", 1800, 2200)],
        links=(("span-0/timing-0",), ("span-0/timing-3",)),
        span_text="ね。はいはい改め",
    )
    calls: list[str] = []

    def aligner(_w, _sr, text: str, _lang: str) -> tuple[LocalTimedUnit, ...]:
        calls.append(text)
        if text == "ねはいはい改め":
            return (
                LocalTimedUnit("ねはい", 0.0, 0.6),
                LocalTimedUnit("はい", 0.6, 1.1),
                LocalTimedUnit("改め", 1.3, 1.7),
            )
        assert text == "ね はい はい 改め"
        return (
            LocalTimedUnit("ね", 0.0, 0.3),
            LocalTimedUnit("はい", 0.35, 0.65),
            LocalTimedUnit("はい", 0.8, 1.15),
            LocalTimedUnit("改め", 1.3, 1.7),
        )

    rec = recover_artifact(art, waveform, aligner)
    assert calls == ["ねはいはい改め", "ね はい はい 改め"]
    assert [(u.id, u.raw_ids, u.timing.text, u.timing.start_ms, u.timing.end_ms) for u in rec.effective_units] == [
        ("unit-0", ("span-0/timing-0",), "ね。", 500, 800),
        ("recovered:span-0/timing-1", ("span-0/timing-1",), "はい", 850, 1150),
        ("recovered:span-0/timing-2", ("span-0/timing-2",), "はい", 1300, 1650),
        ("unit-1", ("span-0/timing-3",), "改め", 1800, 2200),
    ]


@pytest.mark.parametrize(
    "case, raw_tokens, first_returned",
    [
        (
            "changed_text",
            ("まし", "て", "塩止め"),
            (LocalTimedUnit("まし", 0.0, 0.24), LocalTimedUnit("で", 0.3, 0.5), LocalTimedUnit("塩止め", 0.96, 1.28)),
        ),
        (
            "extra_punctuation_token",
            ("まし", "て", "塩止め"),
            (
                LocalTimedUnit("まし", 0.0, 0.24),
                LocalTimedUnit("、", 0.24, 0.3),
                LocalTimedUnit("て", 0.3, 0.56),
                LocalTimedUnit("塩止め", 0.96, 1.28),
            ),
        ),
        (
            "empty_returned",
            ("まし", "て", "塩止め"),
            (),
        ),
        (
            "unseparable_self_split",
            ("何", "か", "愛さ"),
            (
                LocalTimedUnit("何", 0.0, 0.24),
                LocalTimedUnit("か", 0.3, 0.56),
                LocalTimedUnit("愛", 0.96, 1.12),
                LocalTimedUnit("さ", 1.12, 1.28),
            ),
        ),
        (
            "raw_token_with_punctuation",
            ("まし", "て。", "塩止め"),
            (LocalTimedUnit("まして", 0.0, 0.56), LocalTimedUnit("塩止め", 0.96, 1.28)),
        ),
        (
            "ambiguous_already_matching_nagisa",
            ("びっくり", "なんか", "ごめん"),
            (
                LocalTimedUnit("びっくり", 0.0, 0.24),
                LocalTimedUnit("なん", 0.3, 0.5),
                LocalTimedUnit("か", 0.5, 0.7),
                LocalTimedUnit("ごめん", 0.96, 1.28),
            ),
        ),
    ],
)
def test_japanese_retokenization_abstains_on_changed_ambiguous_punctuation_or_unseparable(
    tmp_path: Path,
    case: str,
    raw_tokens: tuple[str, str, str],
    first_returned: tuple[LocalTimedUnit, ...],
) -> None:
    """Changed lexical stream, punctuation tokens, unseparable splits, or non-Nagisa mismatches must NOT retry."""
    waveform = np.zeros(80000, dtype=np.float32)
    raw = (
        RawTiming("span-0/timing-0", raw_tokens[0], 0.5, 0.74),
        RawTiming("span-0/timing-1", raw_tokens[1], 0.9, 0.9),
        RawTiming("span-0/timing-2", raw_tokens[2], 1.46, 1.78),
    )
    art = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[TimedUnit(raw_tokens[0], 500, 740), TimedUnit(raw_tokens[2], 1460, 1780)],
        links=(("span-0/timing-0",), ("span-0/timing-2",)),
    )
    calls: list[str] = []

    def aligner(_w, _sr, text: str, _lang: str) -> tuple[LocalTimedUnit, ...]:
        calls.append(text)
        return first_returned

    rec = recover_artifact(art, waveform, aligner)
    assert len(calls) == 1, f"{case} should not trigger a retry"
    assert rec.effective_units == art.effective_units
    audit = rec.to_transcript().metadata["recovery"]
    assert audit["summary"]["tokenization_retry_groups"] == 0
    assert audit["summary"]["accepted_groups"] == 0
    assert audit["groups"][0]["reason"] == "token-sequence-mismatch"
    assert "tokenization_retry" not in audit["groups"][0]


@pytest.mark.parametrize(
    "case, retried_returned, expected_reason",
    [
        (
            "zero_duration",
            (
                LocalTimedUnit("まし", 0.0, 0.24),
                LocalTimedUnit("て", 0.32, 0.32),
                LocalTimedUnit("塩止め", 0.96, 1.28),
            ),
            "invalid-or-out-of-window-interval",
        ),
        (
            "anchor_drift",
            (
                LocalTimedUnit("まし", 0.0, 0.55),
                LocalTimedUnit("て", 0.6, 0.8),
                LocalTimedUnit("塩止め", 0.96, 1.28),
            ),
            "anchor-drift-over-tolerance",
        ),
        (
            "too_short",
            (
                LocalTimedUnit("まし", 0.0, 0.24),
                LocalTimedUnit("て", 0.4, 0.45),
                LocalTimedUnit("塩止め", 0.96, 1.28),
            ),
            "recovered-token-too-short",
        ),
        (
            "outside_original_gap",
            (
                LocalTimedUnit("まし", 0.0, 0.16),
                LocalTimedUnit("て", 0.18, 0.4),
                LocalTimedUnit("塩止め", 0.96, 1.28),
            ),
            "recovered-token-outside-original-gap",
        ),
        (
            "overlap_returned",
            (
                LocalTimedUnit("まし", 0.0, 0.3),
                LocalTimedUnit("て", 0.28, 0.56),
                LocalTimedUnit("塩止め", 0.96, 1.28),
            ),
            "non-monotonic-or-overlapping-returned-intervals",
        ),
        (
            "speech_absent",
            (
                LocalTimedUnit("まし", 0.0, 0.24),
                LocalTimedUnit("て", 0.3, 0.5),
                LocalTimedUnit("塩止め", 0.96, 1.28),
            ),
            "recovered-token-speech-absent",
        ),
    ],
)
def test_japanese_retokenization_retry_still_enforces_all_boundary_guards(
    tmp_path: Path,
    case: str,
    retried_returned: tuple[LocalTimedUnit, ...],
    expected_reason: str,
) -> None:
    """After separator retry restores exact tokens, invalid boundaries must still be rejected."""
    waveform = np.zeros(80000, dtype=np.float32)
    raw = (
        RawTiming("span-0/timing-0", "まし", 0.5, 0.74),
        RawTiming("span-0/timing-1", "て", 0.9, 0.9),
        RawTiming("span-0/timing-2", "塩止め", 1.46, 1.78),
    )
    metadata = (
        {"refinement": {"speech_intervals_ms": [[500, 740], [1150, 1400], [1460, 1780]]}}
        if case == "speech_absent"
        else None
    )
    art = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[TimedUnit("まし", 500, 740), TimedUnit("塩止め", 1460, 1780)],
        links=(("span-0/timing-0",), ("span-0/timing-2",)),
        metadata=metadata,
    )
    calls: list[str] = []

    def aligner(_w, _sr, text: str, _lang: str) -> tuple[LocalTimedUnit, ...]:
        calls.append(text)
        if text == "まして塩止め":
            return (LocalTimedUnit("まして", 0.0, 0.56), LocalTimedUnit("塩止め", 0.96, 1.28))
        assert text == "まし、て、塩止め"
        return retried_returned

    rec = recover_artifact(art, waveform, aligner)
    assert calls == ["まして塩止め", "まし、て、塩止め"]
    assert rec.effective_units == art.effective_units
    audit = rec.to_transcript().metadata["recovery"]
    assert audit["summary"]["tokenization_retry_groups"] == 1
    assert audit["summary"]["accepted_groups"] == 0
    assert audit["groups"][0]["reason"] == expected_reason
    assert audit["groups"][0]["tokenization_retry"]["separator"] == "、"


def test_previously_accepted_path_and_non_japanese_do_not_retry(tmp_path: Path, monkeypatch) -> None:
    """Already-matching Japanese paths (including ASCII-spaced D 4 DJ) and non-Japanese never retry."""
    waveform = np.zeros(80000, dtype=np.float32)
    raw = (
        RawTiming("span-0/timing-0", "D", 0.5, 0.66),
        RawTiming("span-0/timing-1", "4", 0.66, 0.66),
        RawTiming("span-0/timing-2", "DJ", 0.9, 1.22),
    )
    art = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[TimedUnit("D", 500, 660), TimedUnit("DJ", 900, 1220)],
        links=(("span-0/timing-0",), ("span-0/timing-2",)),
        span_text="D4DJ",
    )
    calls: list[str] = []

    def aligner(_w, _sr, text: str, _lang: str) -> tuple[LocalTimedUnit, ...]:
        calls.append(text)
        return (
            LocalTimedUnit("D", 0.0, 0.16),
            LocalTimedUnit("4", 0.16, 0.32),
            LocalTimedUnit("DJ", 0.4, 0.72),
        )

    rec = recover_artifact(art, waveform, aligner)
    assert calls == ["D 4 DJ"]
    assert rec.effective_units[1].timing == TimedUnit("4", 660, 820, None)
    audit = rec.to_transcript().metadata["recovery"]
    assert audit["summary"]["tokenization_retry_groups"] == 0
    assert "tokenization_retry" not in audit["groups"][0]

    # Non-Japanese mismatch does not invoke Japanese Nagisa retry.
    eng_timeline = AudioTimeline(16000, 80000)
    eng_audio = AudioSource("src-en", "aud-en", tmp_path / "en.wav", eng_timeline)
    eng_span = RawSpan(
        "span-0",
        "don't stop now",
        "English",
        "model-input",
        "word",
        (
            RawTiming("span-0/timing-0", "don't", 0.5, 0.8),
            RawTiming("span-0/timing-1", "stop", 1.0, 1.0),
            RawTiming("span-0/timing-2", "now", 1.4, 1.8),
        ),
        window=AudioWindow("aud-en", SampleRange(0, 80000), SampleRange(0, 80000)),
        cut_reason="source-end",
    )
    eng_cfg = AppConfig(engine="qwen3-asr")
    eng_cfg.inference.device = "cpu"
    eng_cfg.inference.language = "en"
    eng_art = AcousticArtifact.from_result(
        eng_audio,
        Transcript(
            "qwen3-asr-1.7b",
            "English",
            "don't stop now",
            [TimedUnit("don't", 500, 800), TimedUnit("now", 1400, 1800)],
        ),
        EvidenceBundle((eng_span,), (("span-0/timing-0",), ("span-0/timing-2",))),
        plan=resolve_execution_plan(eng_cfg, tmp_path),
        device="cpu",
    )
    eng_calls: list[str] = []
    rec_eng = recover_artifact(
        eng_art,
        waveform,
        lambda _w, _sr, text, _lang: (
            eng_calls.append(text)
            or (
                LocalTimedUnit("don'tstop", 0.0, 0.5),
                LocalTimedUnit("now", 0.9, 1.3),
            )
        ),
    )
    assert eng_calls == ["don't stop now"]
    assert rec_eng.effective_units == eng_art.effective_units
    assert rec_eng.to_transcript().metadata["recovery"]["summary"]["tokenization_retry_groups"] == 0

    # ASCII comma fallback works when space and Japanese comma both fail in tokenizer.
    monkeypatch.setattr(
        "simpleasr.recovery._tokenize_japanese_for_aligner",
        lambda text: ("A", "B", "C") if text == "A,B,C" else ("AB", "C"),
    )
    assert _select_japanese_separator_retry_text(("A", "B", "C"), "ABC") == ("A,B,C", ",")

    # Missing nagisa degrades safely to abstention (returns None).
    monkeypatch.setattr("simpleasr.recovery._tokenize_japanese_for_aligner", lambda _text: None)
    assert _select_japanese_separator_retry_text(("まし", "て", "塩止め"), "まして塩止め") is None
