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


def test_context_tokens_policy_default_and_validation() -> None:
    assert RecoveryPolicy().context_tokens == 0
    assert RecoveryPolicy(context_tokens=3).context_tokens == 3
    for bad in (-1, 4, True, 1.5, "1"):
        with pytest.raises(ValueError, match="context_tokens"):
            RecoveryPolicy(context_tokens=bad)  # type: ignore[arg-type]


def test_context_window_retry_recovers_tight_window_and_preserves_default_opt_in(tmp_path: Path) -> None:
    """Tight 3-token window fails with zero-duration omitted token; opt-in context_tokens=1 recovers it."""
    waveform = np.arange(128000, dtype=np.float32) / 128000.0
    raw = (
        RawTiming("span-0/timing-0", "ありがとう", 1.0, 1.32),
        RawTiming("span-0/timing-1", "ござい", 1.32, 1.64),
        RawTiming("span-0/timing-2", "ます", 2.28, 2.28),
        RawTiming("span-0/timing-3", "本当", 2.28, 2.60),
        RawTiming("span-0/timing-4", "に", 2.60, 2.92),
    )
    art = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[
            TimedUnit("ありがとう", 1000, 1320),
            TimedUnit("ござい", 1320, 1640),
            TimedUnit("本当", 2280, 2600),
            TimedUnit("に", 2600, 2920),
        ],
        links=(
            ("span-0/timing-0",),
            ("span-0/timing-1",),
            ("span-0/timing-3",),
            ("span-0/timing-4",),
        ),
        duration_samples=128000,
        metadata={"refinement": {"speech_intervals_ms": [[950, 2950]]}},
    )
    seen_default: list[tuple[int, str]] = []

    def aligner(local_wave: np.ndarray, _sr: int, text: str, _lang: str) -> tuple[LocalTimedUnit, ...]:
        seen_default.append((len(local_wave), text))
        if text == "ございまず本当" or text == "ございます本当":
            return (
                LocalTimedUnit("ござい", 0.0, 0.32),
                LocalTimedUnit("ます", 0.96, 0.96),
                LocalTimedUnit("本当", 0.96, 1.28),
            )
        assert text == "ありがとうございます本当に"
        return (
            LocalTimedUnit("ありがとう", 0.0, 0.32),
            LocalTimedUnit("ござい", 0.32, 0.64),
            LocalTimedUnit("ます", 0.64, 0.96),
            LocalTimedUnit("本当", 1.28, 1.60),
            LocalTimedUnit("に", 1.60, 1.92),
        )

    # Default policy (context_tokens=0) reproduces round 4 with zero context retries.
    rec_default = recover_artifact(art, waveform, aligner)
    assert [t for _, t in seen_default] == ["ございます本当"]
    assert rec_default.effective_units == art.effective_units
    assert rec_default.to_transcript().metadata["recovery"]["summary"]["accepted_raw_units"] == 0
    assert rec_default.to_transcript().metadata["recovery"]["summary"]["context_retry_groups"] == 0

    # Opt-in context_tokens=1 retries with exact expanded audio slice and text, verifying all 4 anchors.
    seen_ctx: list[tuple[np.ndarray, str]] = []

    def ctx_aligner(local_wave: np.ndarray, sr: int, text: str, lang: str) -> tuple[LocalTimedUnit, ...]:
        seen_ctx.append((local_wave.copy(), text))
        return aligner(local_wave, sr, text, lang)

    rec_ctx = recover_artifact(art, waveform, ctx_aligner, policy=RecoveryPolicy(context_tokens=1))
    assert [t for _, t in seen_ctx] == ["ございます本当", "ありがとうございます本当に"]
    assert np.array_equal(seen_ctx[1][0], waveform[round(1.0 * 16000) : round(2.92 * 16000)])
    assert [(u.id, u.timing.text, u.timing.start_ms, u.timing.end_ms) for u in rec_ctx.effective_units] == [
        ("unit-0", "ありがとう", 1000, 1320),
        ("unit-1", "ござい", 1320, 1640),
        ("recovered:span-0/timing-2", "ます", 1640, 1960),
        ("unit-2", "本当", 2280, 2600),
        ("unit-3", "に", 2600, 2920),
    ]
    audit = rec_ctx.to_transcript().metadata["recovery"]
    assert audit["summary"]["accepted_raw_units"] == 1
    assert audit["summary"]["context_retry_groups"] == 1
    assert audit["summary"]["context_retry_attempts"] == 1
    assert audit["summary"]["context_accepted_groups"] == 1
    assert audit["summary"]["context_accepted_raw_units"] == 1
    group = audit["groups"][0]
    assert group["status"] == "accepted"
    assert group["accepted_attempt"] == "context"
    assert group["input_sample_range"] == [16000, 46720]
    assert group["retry_text"] == "ありがとうございます本当に"
    assert group["base_attempt"]["retry_text"] == "ございます本当"
    assert group["base_attempt"]["reason"] == "invalid-or-out-of-window-interval"
    assert len(group["context_retries"]) == 1
    assert group["context_retries"][0]["context_step"] == 1
    assert group["context_retries"][0]["left_context_raw_ids"] == ["span-0/timing-0"]
    assert group["context_retries"][0]["right_context_raw_ids"] == ["span-0/timing-4"]


def test_context_window_recovers_short_window_and_progressive_steps_without_duplicate_calls(tmp_path: Path) -> None:
    """Short <500ms windows skip the invalid base call and expand progressively up to context_tokens."""
    waveform = np.zeros(128000, dtype=np.float32)
    # Asymmetric left-only expansion (right neighbor is another zero-duration unit), needing k=3.
    raw = (
        RawTiming("span-0/timing-0", "私", 1.28, 1.52),
        RawTiming("span-0/timing-1", "結構", 1.52, 1.60),
        RawTiming("span-0/timing-2", "不安", 1.60, 1.92),
        RawTiming("span-0/timing-3", "そう", 1.92, 2.16),
        RawTiming("span-0/timing-4", "な", 2.16, 2.16),
        RawTiming("span-0/timing-5", "の", 2.32, 2.40),
        RawTiming("span-0/timing-6", "で", 2.40, 2.40),
        RawTiming("span-0/timing-7", "たくさん", 2.40, 2.72),
    )
    art = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[
            TimedUnit("私", 1280, 1520),
            TimedUnit("結構", 1520, 1600),
            TimedUnit("不安", 1600, 1920),
            TimedUnit("そう", 1920, 2160),
            TimedUnit("の", 2320, 2400),
            TimedUnit("たくさん", 2400, 2720),
        ],
        links=(
            ("span-0/timing-0",),
            ("span-0/timing-1",),
            ("span-0/timing-2",),
            ("span-0/timing-3",),
            ("span-0/timing-5",),
            ("span-0/timing-7",),
        ),
        duration_samples=128000,
        metadata={"refinement": {"speech_intervals_ms": [[1200, 3100]]}},
    )

    # With context_tokens=0, [そう, な, の] is 480ms < 500ms -> screened out without calling aligner.
    rec0 = recover_artifact(art, waveform, lambda *_: pytest.fail("must not run on short window when disabled"))
    assert rec0.to_transcript().metadata["recovery"]["groups"][0]["reason"] == "window-out-of-bounds"

    calls: list[str] = []

    def progressive_aligner(_wave, _sr, text: str, _lang: str) -> tuple[LocalTimedUnit, ...]:
        calls.append(text)
        if text == "不安そうなの":
            return (
                LocalTimedUnit("不安", 0.0, 0.32),
                LocalTimedUnit("そう", 0.32, 0.56),
                LocalTimedUnit("な", 0.56, 0.72),
                LocalTimedUnit("の", 0.72, 0.72),
            )
        if text == "結構不安そうなの":
            return (
                LocalTimedUnit("結構", 0.0, 0.08),
                LocalTimedUnit("不安", 0.08, 0.40),
                LocalTimedUnit("そう", 0.40, 0.64),
                LocalTimedUnit("な", 0.64, 0.80),
                LocalTimedUnit("の", 0.80, 0.80),
            )
        assert text == "私結構不安そうなの"
        return (
            LocalTimedUnit("私", 0.0, 0.16),
            LocalTimedUnit("結構", 0.16, 0.32),
            LocalTimedUnit("不安", 0.32, 0.64),
            LocalTimedUnit("そう", 0.64, 0.88),
            LocalTimedUnit("な", 0.88, 1.04),
            LocalTimedUnit("の", 1.04, 1.12),
        )

    rec3 = recover_artifact(art, waveform, progressive_aligner, policy=RecoveryPolicy(context_tokens=3))
    # Never called base 480ms text 'そうなの'; progressed k=1 -> k=2 -> k=3 cleanly; stopped before timing-6 'で'.
    assert calls == ["不安そうなの", "結構不安そうなの", "私結構不安そうなの"]
    recovered_ids = [u.id for u in rec3.effective_units if u.id.startswith("recovered:")]
    assert recovered_ids == ["recovered:span-0/timing-4"]
    added = next(u for u in rec3.effective_units if u.id == "recovered:span-0/timing-4")
    assert added.timing == TimedUnit("な", 2160, 2320, None)
    audit_group = next(
        g for g in rec3.to_transcript().metadata["recovery"]["groups"] if g["omitted_raw_ids"] == ["span-0/timing-4"]
    )
    assert "base_attempt" not in audit_group
    assert [c["context_step"] for c in audit_group["context_retries"]] == [1, 2, 3]


def test_context_window_enforces_outer_anchor_drift_span_bounds_speech_and_separator_retry(tmp_path: Path) -> None:
    """Verify strict outer-anchor guard, Japanese separator retry inside context, and screening guards."""
    waveform = np.zeros(128000, dtype=np.float32)

    # 1. Outer context anchor drift (>240ms) MUST reject even when inner L/R and omitted token look valid.
    raw_outer = (
        RawTiming("span-0/timing-0", "一緒", 1.0, 3.0),
        RawTiming("span-0/timing-1", "に", 3.0, 3.08),
        RawTiming("span-0/timing-2", "し", 3.08, 3.08),
        RawTiming("span-0/timing-3", "ない", 3.24, 3.40),
        RawTiming("span-0/timing-4", "で", 3.40, 3.64),
    )
    art_outer = _qwen_artifact(
        tmp_path,
        raw_units=raw_outer,
        effective=[
            TimedUnit("一緒", 1000, 3000),
            TimedUnit("に", 3000, 3080),
            TimedUnit("ない", 3240, 3400),
            TimedUnit("で", 3400, 3640),
        ],
        links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",), ("span-0/timing-4",)),
        duration_samples=128000,
        metadata={"refinement": {"speech_intervals_ms": [[900, 3700]]}},
    )

    def drifting_outer_aligner(_w, _sr, _text, _lang):
        return (
            LocalTimedUnit("一緒", 1.76, 2.00),  # start drifted +1760ms!
            LocalTimedUnit("に", 2.00, 2.08),
            LocalTimedUnit("し", 2.08, 2.16),
            LocalTimedUnit("ない", 2.24, 2.40),
            LocalTimedUnit("で", 2.40, 2.64),
        )

    rec_outer = recover_artifact(art_outer, waveform, drifting_outer_aligner, policy=RecoveryPolicy(context_tokens=1))
    assert rec_outer.effective_units == art_outer.effective_units
    group_outer = rec_outer.to_transcript().metadata["recovery"]["groups"][0]
    assert group_outer["status"] == "rejected"
    assert group_outer["reason"] == "context-anchor-drift-over-tolerance"

    # 2. Short window with absent speech in gap is still screened out without calling aligner.
    raw_quiet = (
        RawTiming("span-0/timing-0", "から", 0.5, 0.9),
        RawTiming("span-0/timing-1", "泣い", 1.0, 1.08),
        RawTiming("span-0/timing-2", "てる", 1.16, 1.16),
        RawTiming("span-0/timing-3", "よ", 1.32, 1.40),
        RawTiming("span-0/timing-4", "ね", 1.40, 1.80),
    )
    art_quiet = _qwen_artifact(
        tmp_path,
        raw_units=raw_quiet,
        effective=[
            TimedUnit("から", 500, 900),
            TimedUnit("泣い", 1000, 1080),
            TimedUnit("よ", 1320, 1400),
            TimedUnit("ね", 1400, 1800),
        ],
        links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",), ("span-0/timing-4",)),
        duration_samples=128000,
        metadata={"refinement": {"speech_intervals_ms": [[500, 1080], [1320, 1800]]}},
    )
    rec_quiet = recover_artifact(
        art_quiet,
        waveform,
        lambda *_: pytest.fail("must not align speech-absent short window"),
        policy=RecoveryPolicy(context_tokens=2),
    )
    assert rec_quiet.to_transcript().metadata["recovery"]["groups"][0]["reason"] == "speech-absent-in-gap"

    # 3. Context window does not cross span boundary and still screens out unexpandable short windows.
    span1 = RawSpan(
        "span-1",
        "次",
        "Japanese",
        "model-input",
        "word",
        (RawTiming("span-1/timing-0", "次", 0.1, 0.9),),
        window=AudioWindow("audio-1", SampleRange(48000, 96000), SampleRange(48000, 96000)),
        cut_reason="source-end",
    )
    art_cross = _qwen_artifact(
        tmp_path,
        raw_units=(
            RawTiming("span-0/timing-0", "に", 1.0, 1.08),
            RawTiming("span-0/timing-1", "し", 1.16, 1.16),
            RawTiming("span-0/timing-2", "て", 1.24, 1.32),
        ),
        effective=[TimedUnit("に", 1000, 1080), TimedUnit("て", 1240, 1320), TimedUnit("次", 3100, 3900)],
        links=(("span-0/timing-0",), ("span-0/timing-2",), ("span-1/timing-0",)),
        duration_samples=96000,
        extra_spans=(span1,),
    )
    rec_cross = recover_artifact(
        art_cross,
        np.zeros(96000, dtype=np.float32),
        lambda *_: pytest.fail("must not cross span boundary"),
        policy=RecoveryPolicy(context_tokens=2),
    )
    assert rec_cross.to_transcript().metadata["recovery"]["groups"][0]["reason"] == "window-out-of-bounds"

    # 4. Context retry uses Japanese Nagisa separator retry when expanded text re-tokenizes lexically identically.
    assert _tokenize_japanese_for_aligner("ポンポン叩いてはいこれ") == ("ポンポン", "叩い", "て", "は", "いこれ")
    assert _tokenize_japanese_for_aligner("ポンポン 叩い て はい これ") == ("ポンポン", "叩い", "て", "はい", "これ")
    raw_sep = (
        RawTiming("span-0/timing-0", "ポンポン", 0.68, 1.00),
        RawTiming("span-0/timing-1", "叩い", 1.00, 1.24),
        RawTiming("span-0/timing-2", "て", 1.32, 1.32),
        RawTiming("span-0/timing-3", "はい", 3.56, 3.72),
        RawTiming("span-0/timing-4", "これ", 4.44, 4.68),
    )
    art_sep = _qwen_artifact(
        tmp_path,
        raw_units=raw_sep,
        effective=[
            TimedUnit("ポンポン", 680, 1000),
            TimedUnit("叩い", 1000, 1240),
            TimedUnit("はい", 3560, 3720),
            TimedUnit("これ", 4440, 4680),
        ],
        links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",), ("span-0/timing-4",)),
        duration_samples=128000,
        metadata={"refinement": {"speech_intervals_ms": [[600, 4700]]}},
    )
    sep_calls: list[str] = []

    def sep_aligner(_w, _sr, text: str, _lang: str) -> tuple[LocalTimedUnit, ...]:
        sep_calls.append(text)
        if text == "叩いてはい":
            return (
                LocalTimedUnit("叩い", 0.0, 0.24),
                LocalTimedUnit("て", 0.32, 0.32),
                LocalTimedUnit("は", 2.56, 2.60),
                LocalTimedUnit("い", 2.60, 2.64),
            )
        if text == "叩い て はい":
            return (
                LocalTimedUnit("叩い", 0.0, 0.24),
                LocalTimedUnit("て", 0.32, 0.32),
                LocalTimedUnit("はい", 2.56, 2.64),
            )
        if text == "ポンポン叩いてはいこれ":
            return (
                LocalTimedUnit("ポンポン", 0.0, 0.32),
                LocalTimedUnit("叩い", 0.32, 0.56),
                LocalTimedUnit("て", 0.56, 0.64),
                LocalTimedUnit("は", 2.88, 2.96),
                LocalTimedUnit("いこれ", 2.96, 3.92),
            )
        assert text == "ポンポン 叩い て はい これ"
        return (
            LocalTimedUnit("ポンポン", 0.0, 0.32),
            LocalTimedUnit("叩い", 0.32, 0.56),
            LocalTimedUnit("て", 0.56, 0.64),
            LocalTimedUnit("はい", 2.88, 3.04),
            LocalTimedUnit("これ", 3.76, 3.92),
        )

    rec_sep = recover_artifact(art_sep, waveform, sep_aligner, policy=RecoveryPolicy(context_tokens=1))
    assert sep_calls == ["叩いてはい", "叩い て はい", "ポンポン叩いてはいこれ", "ポンポン 叩い て はい これ"]
    added_sep = next(u for u in rec_sep.effective_units if u.id == "recovered:span-0/timing-2")
    assert added_sep.timing == TimedUnit("て", 1240, 1320, None)
    g_sep = rec_sep.to_transcript().metadata["recovery"]["groups"][0]
    assert g_sep["context_retries"][0]["tokenization_retry"]["separator"] == " "

    # 5. Omitted token spilling outside original [L.end, R.start] gap in context retry is still rejected.
    def spill_aligner(_w, _sr, text: str, _lang: str) -> tuple[LocalTimedUnit, ...]:
        if text == "叩い て はい":
            return (
                LocalTimedUnit("叩い", 0.0, 0.24),
                LocalTimedUnit("て", 0.32, 0.32),
                LocalTimedUnit("はい", 2.56, 2.64),
            )
        if text == "叩いてはい":
            return (
                LocalTimedUnit("叩い", 0.0, 0.24),
                LocalTimedUnit("て", 0.32, 0.32),
                LocalTimedUnit("はい", 2.56, 2.64),
            )
        return (
            LocalTimedUnit("ポンポン", 0.0, 0.32),
            LocalTimedUnit("叩い", 0.32, 0.48),  # ends 80ms early (within 240ms tol)
            LocalTimedUnit("て", 0.48, 0.64),  # starts at 1160ms < L.end (1240ms) -> outside original gap!
            LocalTimedUnit("はい", 2.88, 3.04),
            LocalTimedUnit("これ", 3.76, 3.92),
        )

    rec_spill = recover_artifact(art_sep, waveform, spill_aligner, policy=RecoveryPolicy(context_tokens=1))
    assert rec_spill.effective_units == art_sep.effective_units
    g_spill = rec_spill.to_transcript().metadata["recovery"]["groups"][0]
    assert g_spill["status"] == "rejected"
    assert g_spill["context_retries"][0]["reason"] == "recovered-token-outside-original-gap"


def test_context_window_respects_max_window_ms_and_never_runs_when_base_succeeds(tmp_path: Path) -> None:
    """Base-accepted groups never trigger context retries; expansion stops before exceeding max_window_ms."""
    waveform = np.zeros(240000, dtype=np.float32)
    raw = (
        RawTiming("span-0/timing-0", "前", 0.2, 0.5),
        RawTiming("span-0/timing-1", "びっくり", 0.5, 0.8),
        RawTiming("span-0/timing-2", "なんか", 1.2, 1.2),
        RawTiming("span-0/timing-3", "ごめん", 2.0, 2.4),
        RawTiming("span-0/timing-4", "後", 2.4, 2.8),
    )
    art = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[
            TimedUnit("前", 200, 500),
            TimedUnit("びっくり", 500, 800),
            TimedUnit("ごめん", 2000, 2400),
            TimedUnit("後", 2400, 2800),
        ],
        links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",), ("span-0/timing-4",)),
        duration_samples=240000,
    )
    calls: list[str] = []

    def ok_base(_w, _sr, text: str, _lang: str) -> tuple[LocalTimedUnit, ...]:
        calls.append(text)
        return (
            LocalTimedUnit("びっくり", 0.0, 0.3),
            LocalTimedUnit("なんか", 0.6, 0.9),
            LocalTimedUnit("ごめん", 1.5, 1.9),
        )

    rec_base = recover_artifact(art, waveform, ok_base, policy=RecoveryPolicy(context_tokens=3))
    assert calls == ["びっくりなんかごめん"]
    audit_base = rec_base.to_transcript().metadata["recovery"]
    assert audit_base["summary"]["context_retry_groups"] == 0
    assert "context_retries" not in audit_base["groups"][0]

    # Neighbor pushing window above max_window_ms (10000ms) is excluded on that side while other side still expands.
    raw_long = (
        RawTiming("span-0/timing-0", "長", 0.0, 10.5),
        RawTiming("span-0/timing-1", "A", 10.5, 10.8),
        RawTiming("span-0/timing-2", "B", 11.0, 11.0),
        RawTiming("span-0/timing-3", "C", 11.2, 11.5),
        RawTiming("span-0/timing-4", "D", 11.5, 11.8),
    )
    art_long = _qwen_artifact(
        tmp_path,
        raw_units=raw_long,
        effective=[
            TimedUnit("長", 0, 10500),
            TimedUnit("A", 10500, 10800),
            TimedUnit("C", 11200, 11500),
            TimedUnit("D", 11500, 11800),
        ],
        links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",), ("span-0/timing-4",)),
        duration_samples=240000,
    )
    seen_long: list[str] = []

    def long_aligner(_w, _sr, text: str, _lang: str) -> tuple[LocalTimedUnit, ...]:
        seen_long.append(text)
        if text == "A B C":
            return (LocalTimedUnit("A", 0.0, 0.3), LocalTimedUnit("B", 0.4, 0.4), LocalTimedUnit("C", 0.7, 1.0))
        assert text == "A B C D"
        return (
            LocalTimedUnit("A", 0.0, 0.3),
            LocalTimedUnit("B", 0.4, 0.6),
            LocalTimedUnit("C", 0.7, 1.0),
            LocalTimedUnit("D", 1.0, 1.3),
        )

    rec_long = recover_artifact(art_long, waveform, long_aligner, policy=RecoveryPolicy(context_tokens=2))
    assert seen_long == ["A B C", "A B C D"]
    assert next(u for u in rec_long.effective_units if u.id == "recovered:span-0/timing-2").timing == TimedUnit(
        "B", 10900, 11100, None
    )


def test_cli_recover_artifact_context_tokens_flag(tmp_path: Path, monkeypatch) -> None:
    """CLI --context-tokens passes through opt-in policy and rejects out-of-range values before model loading."""
    _make_local_aligner_dir(tmp_path)
    source = tmp_path / "clip.wav"
    source.write_bytes(b"fake-media")
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "engine": "qwen3-asr",
                "models": {"qwen3_aligner": "models/Qwen3-ForcedAligner-0.6B"},
                "inference": {"language": "ja", "device": "cpu", "precision": "auto"},
            }
        ),
        encoding="utf-8",
    )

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
            RawTiming("span-0/timing-0", "て", 0.4, 0.56),
            RawTiming("span-0/timing-1", "た", 0.56, 0.72),
            RawTiming("span-0/timing-2", "ん", 0.72, 0.72),
            RawTiming("span-0/timing-3", "です", 0.80, 0.96),
            RawTiming("span-0/timing-4", "けど", 0.96, 1.20),
        )
        span = RawSpan(
            "span-0",
            "てたんですけど",
            "Japanese",
            "model-input",
            "word",
            raw,
            window=AudioWindow(audio.audio_id, audio.timeline.source_range, audio.timeline.source_range),
            cut_reason="source-end",
        )
        cfg_obj = AppConfig(engine="qwen3-asr")
        cfg_obj.inference.device = "cpu"
        art = AcousticArtifact.from_result(
            audio,
            Transcript(
                "qwen3-asr-1.7b",
                "Japanese",
                "てたんですけど",
                [
                    TimedUnit("て", 400, 560),
                    TimedUnit("た", 560, 720),
                    TimedUnit("です", 800, 960),
                    TimedUnit("けど", 960, 1200),
                ],
            ),
            EvidenceBundle(
                (span,), (("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",), ("span-0/timing-4",))
            ),
            plan=resolve_execution_plan(cfg_obj, tmp_path),
            device="cpu",
        )
    orig_path = tmp_path / "orig.acoustic.json"
    write_artifact(orig_path, art)

    monkeypatch.setattr(
        "simpleasr.recovery.open_qwen_aligner",
        lambda _rt: pytest.fail("invalid context_tokens must fail before loading aligner"),
    )
    with pytest.raises(ValueError, match="context_tokens"):
        cli.run(
            cli.build_parser().parse_args(
                [
                    "recover-artifact",
                    str(orig_path),
                    "--media",
                    str(source),
                    "--acoustic-json",
                    str(tmp_path / "bad.acoustic.json"),
                    "-o",
                    str(tmp_path / "bad.ass"),
                    "-c",
                    str(cfg_path),
                    "--context-tokens",
                    "4",
                ]
            )
        )

    from contextlib import contextmanager

    @contextmanager
    def fake_open(_runtime):
        yield lambda _w, _sr, text, _l: (
            LocalTimedUnit("て", 0.0, 0.16),
            LocalTimedUnit("た", 0.16, 0.32),
            LocalTimedUnit("ん", 0.32, 0.40),
            LocalTimedUnit("です", 0.40, 0.56),
            LocalTimedUnit("けど", 0.56, 0.80),
        )

    monkeypatch.setattr("simpleasr.recovery.open_qwen_aligner", fake_open)
    out_acoustic = tmp_path / "ctx.acoustic.json"
    out_ass = tmp_path / "ctx.ass"
    rc = cli.run(
        cli.build_parser().parse_args(
            [
                "recover-artifact",
                str(orig_path),
                "--media",
                str(source),
                "--acoustic-json",
                str(out_acoustic),
                "-o",
                str(out_ass),
                "-c",
                str(cfg_path),
                "--context-tokens",
                "1",
            ]
        )
    )
    assert rc == 0
    loaded = load_artifact(out_acoustic)
    assert [u.timing.text for u in loaded.effective_units] == ["て", "た", "ん", "です", "けど"]
    assert loaded.to_transcript().metadata["recovery"]["policy"]["context_tokens"] == 1


def test_max_anchor_shift_policy_default_and_validation() -> None:
    assert RecoveryPolicy().max_anchor_shift_ms == 0
    assert RecoveryPolicy(context_tokens=1, max_anchor_shift_ms=480).max_anchor_shift_ms == 480
    for bad in (-1, 481, True, 120.5, "80"):
        with pytest.raises(ValueError, match="max_anchor_shift_ms"):
            RecoveryPolicy(context_tokens=1, max_anchor_shift_ms=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requires context_tokens >= 1"):
        RecoveryPolicy(context_tokens=0, max_anchor_shift_ms=160)


def test_anchor_gap_recovery_pre_fix_baseline_vs_opt_in_and_full_provenance(tmp_path: Path) -> None:
    """Demonstrate baseline insufficient-gap rejection vs opt-in bounded anchor revision with full provenance."""
    waveform = np.arange(128000, dtype=np.float32) / 128000.0
    # Mirrors MC #11 (D 4 [DJ] の 一員): L ('4') is overextended (560ms) swallowing 'DJ', gap=0ms.
    raw = (
        RawTiming("span-0/timing-0", "D", 1.00, 1.16),
        RawTiming("span-0/timing-1", "4", 1.16, 1.72),
        RawTiming("span-0/timing-2", "DJ", 1.72, 1.72),
        RawTiming("span-0/timing-3", "の", 1.72, 1.80),
        RawTiming("span-0/timing-4", "一員", 1.88, 2.20),
    )
    refinement_meta = {
        "algorithm": "source-punctuation+vad-rms-edge-v1",
        "changes": [{"unit": "unit-1", "kind": "source-punctuation", "suffix": "、"}],
        "unresolved": [],
        "speech_intervals_ms": [[950, 2250]],
    }
    art = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[
            TimedUnit("D", 1000, 1160),
            TimedUnit("4、", 1160, 1720),
            TimedUnit("の", 1720, 1800),
            TimedUnit("一員", 1880, 2200),
        ],
        links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",), ("span-0/timing-4",)),
        span_text="D4、DJの一員",
        duration_samples=128000,
        metadata={"alignment": "Qwen3-ForcedAligner-0.6B", "refinement": refinement_meta},
    )
    before_dict = art.to_dict()

    # Pre-fix / Round 5 baseline (max_anchor_shift_ms=0, context_tokens=3): screened out as insufficient-gap.
    rec_r5 = recover_artifact(
        art,
        waveform,
        lambda *_: pytest.fail("baseline must screen out insufficient-gap without calling aligner"),
        policy=RecoveryPolicy(context_tokens=3),
    )
    assert rec_r5.effective_units == art.effective_units
    r5_audit = rec_r5.to_transcript().metadata["recovery"]
    assert r5_audit["groups"][0]["reason"] == "insufficient-gap"
    assert r5_audit["summary"]["revised_anchor_count"] == 0
    assert r5_audit["revised_anchors"] == []

    # Opt-in max_anchor_shift_ms=480: revises ONLY implicated L ('4、'), preserves punctuation & raw evidence.
    seen_calls: list[tuple[np.ndarray, str]] = []

    def aligner(local_wave: np.ndarray, _sr: int, text: str, _lang: str) -> tuple[LocalTimedUnit, ...]:
        seen_calls.append((local_wave.copy(), text))
        return (
            LocalTimedUnit("D", 0.0, 0.16),
            LocalTimedUnit("4", 0.16, 0.32),
            LocalTimedUnit("DJ", 0.32, 0.72),
            LocalTimedUnit("の", 0.72, 0.80),
            LocalTimedUnit("一員", 0.80, 1.20),
        )

    rec_r6 = recover_artifact(
        art,
        waveform,
        aligner,
        policy=RecoveryPolicy(context_tokens=3, max_anchor_shift_ms=480),
        runtime_metadata={"device": "cpu"},
    )
    assert len(seen_calls) == 1
    assert seen_calls[0][1] == "D 4 DJの一員"
    assert np.array_equal(seen_calls[0][0], waveform[round(1.0 * 16000) : round(2.2 * 16000)])

    # Byte-for-byte preservation of raw spans, recognized text, manifest, refinement metadata, and unrelated units.
    rec_dict = rec_r6.to_dict()
    assert rec_dict["raw_spans"] == before_dict["raw_spans"]
    assert rec_dict["manifest"] == before_dict["manifest"]
    assert rec_dict["effective"]["text"] == before_dict["effective"]["text"]
    assert rec_dict["effective"]["metadata"]["refinement"] == refinement_meta

    # Effective units: only unit-1 ('4、') changed timing; punctuation, links, and all other units intact.
    assert [(u.id, u.raw_ids, u.timing.text, u.timing.start_ms, u.timing.end_ms) for u in rec_r6.effective_units] == [
        ("unit-0", ("span-0/timing-0",), "D", 1000, 1160),
        ("unit-1", ("span-0/timing-1",), "4、", 1160, 1320),
        ("recovered:span-0/timing-2", ("span-0/timing-2",), "DJ", 1320, 1720),
        ("unit-2", ("span-0/timing-3",), "の", 1720, 1800),
        ("unit-3", ("span-0/timing-4",), "一員", 1880, 2200),
    ]

    # Full provenance recorded.
    audit = rec_r6.to_transcript().metadata["recovery"]
    assert audit["summary"]["accepted_raw_units"] == 1
    assert audit["summary"]["anchor_gap_attempted_groups"] == 1
    assert audit["summary"]["anchor_gap_accepted_groups"] == 1
    assert audit["summary"]["anchor_gap_accepted_raw_units"] == 1
    assert audit["summary"]["revised_anchor_count"] == 1
    assert audit["accepted_raw_ids"] == ["span-0/timing-2"]
    assert len(audit["revised_anchors"]) == 1
    rev = audit["revised_anchors"][0]
    assert rev["effective_id"] == "unit-1"
    assert rev["raw_id"] == "span-0/timing-1"
    assert rev["role"] == "left"
    assert rev["before_ms"] == [1160, 1720]
    assert rev["after_ms"] == [1160, 1320]
    assert rev["delta_ms"] == [0, -400]
    assert rev["input_sample_range"] == [16000, 35200]
    assert rev["retry_text"] == "D 4 DJの一員"
    assert rev["context_step"] == 1
    assert rev["model_returned_local_interval_s"] == [0.16, 0.32]
    group = audit["groups"][0]
    assert group["attempt_mode"] == "anchor-gap"
    assert group["accepted_attempt"] == "anchor-gap-context"
    assert group["original_anchors"]["left"]["interval_ms"] == [1160, 1720]
    assert group["recovered_units"][0]["model_returned_local_interval_s"] == [0.32, 0.72]


def test_anchor_gap_keeps_non_implicated_anchor_unchanged_and_supports_right_revision_and_separator_retry(
    tmp_path: Path,
) -> None:
    """Non-implicated anchor stays untouched within tolerance; right-anchor revision and separator retry work."""
    waveform = np.zeros(128000, dtype=np.float32)
    # Pattern 1: Left implicated, right NOT implicated even though pred_R.end drifts +80ms within tolerance.
    raw1 = (
        RawTiming("span-0/timing-0", "リホ", 1.00, 1.32),
        RawTiming("span-0/timing-1", "DJ", 1.32, 1.64),
        RawTiming("span-0/timing-2", "を", 1.64, 1.64),
        RawTiming("span-0/timing-3", "盛り上げる", 1.64, 2.04),
        RawTiming("span-0/timing-4", "存在", 2.12, 2.44),
    )
    art1 = _qwen_artifact(
        tmp_path,
        raw_units=raw1,
        effective=[
            TimedUnit("リホ", 1000, 1320),
            TimedUnit("DJ", 1320, 1640),
            TimedUnit("盛り上げる", 1640, 2040),
            TimedUnit("存在", 2120, 2440),
        ],
        links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",), ("span-0/timing-4",)),
        duration_samples=128000,
        metadata={"refinement": {"speech_intervals_ms": [[950, 2500]]}},
    )

    def aligner1(_w, _sr, _text, _lang):
        return (
            LocalTimedUnit("リホ", 0.0, 0.32),
            LocalTimedUnit("DJ", 0.32, 0.56),
            LocalTimedUnit("を", 0.56, 0.64),
            LocalTimedUnit("盛り上げる", 0.64, 1.12),  # end +80ms within tolerance; NOT implicated by 'を'
            LocalTimedUnit("存在", 1.12, 1.44),
        )

    rec1 = recover_artifact(art1, waveform, aligner1, policy=RecoveryPolicy(context_tokens=1, max_anchor_shift_ms=480))
    assert [(u.id, u.timing.start_ms, u.timing.end_ms) for u in rec1.effective_units] == [
        ("unit-0", 1000, 1320),
        ("unit-1", 1320, 1560),
        ("recovered:span-0/timing-2", 1560, 1640),
        ("unit-2", 1640, 2040),  # completely untouched!
        ("unit-3", 2120, 2440),
    ]
    assert [r["effective_id"] for r in rec1.to_transcript().metadata["recovery"]["revised_anchors"]] == ["unit-1"]

    # Pattern 2: Right anchor revised + Japanese Nagisa separator retry inside anchor-gap context window.
    assert _tokenize_japanese_for_aligner("ポンポン叩いてはいこれ") == ("ポンポン", "叩い", "て", "は", "いこれ")
    raw2 = (
        RawTiming("span-0/timing-0", "ポンポン", 0.68, 1.00),
        RawTiming("span-0/timing-1", "叩い", 1.00, 1.24),
        RawTiming("span-0/timing-2", "て", 1.24, 1.24),
        RawTiming("span-0/timing-3", "はい", 1.24, 1.56),
        RawTiming("span-0/timing-4", "これ", 1.56, 1.80),
    )
    art2 = _qwen_artifact(
        tmp_path,
        raw_units=raw2,
        effective=[
            TimedUnit("ポンポン", 680, 1000),
            TimedUnit("叩い", 1000, 1240),
            TimedUnit("はい", 1240, 1560),
            TimedUnit("これ", 1560, 1800),
        ],
        links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",), ("span-0/timing-4",)),
        duration_samples=128000,
        metadata={"refinement": {"speech_intervals_ms": [[600, 1850]]}},
    )
    calls2: list[str] = []

    def aligner2(_w, _sr, text: str, _lang: str):
        calls2.append(text)
        if text == "ポンポン叩いてはいこれ":
            return (
                LocalTimedUnit("ポンポン", 0.0, 0.32),
                LocalTimedUnit("叩い", 0.32, 0.56),
                LocalTimedUnit("て", 0.56, 0.64),
                LocalTimedUnit("は", 0.64, 0.72),
                LocalTimedUnit("いこれ", 0.72, 1.12),
            )
        assert text == "ポンポン 叩い て はい これ"
        return (
            LocalTimedUnit("ポンポン", 0.0, 0.32),
            LocalTimedUnit("叩い", 0.32, 0.56),
            LocalTimedUnit("て", 0.56, 0.64),
            LocalTimedUnit("はい", 0.64, 0.88),
            LocalTimedUnit("これ", 0.88, 1.12),
        )

    rec2 = recover_artifact(art2, waveform, aligner2, policy=RecoveryPolicy(context_tokens=1, max_anchor_shift_ms=480))
    assert calls2 == ["ポンポン叩いてはいこれ", "ポンポン 叩い て はい これ"]
    assert [(u.id, u.timing.start_ms, u.timing.end_ms) for u in rec2.effective_units] == [
        ("unit-0", 680, 1000),
        ("unit-1", 1000, 1240),
        ("recovered:span-0/timing-2", 1240, 1320),
        ("unit-2", 1320, 1560),
        ("unit-3", 1560, 1800),
    ]
    g2 = rec2.to_transcript().metadata["recovery"]["groups"][0]
    assert g2["tokenization_retry"]["separator"] == " "
    assert g2["revised_anchors"][0]["role"] == "right"
    assert g2["revised_anchors"][0]["delta_ms"] == [80, 0]


@pytest.mark.parametrize(
    "case, expected_reason",
    [
        ("impossible_pack", "insufficient-gap"),
        ("preexisting_overlap", "preexisting-anchor-overlap"),
        ("speech_absent_window", "speech-absent-in-window"),
        ("no_external_context", "no-external-context-anchors"),
        ("no_context_on_revisable_side", "no-external-context-anchors"),
    ],
)
def test_anchor_gap_screening_rejections_do_not_call_aligner(tmp_path: Path, case: str, expected_reason: str) -> None:
    waveform = np.zeros(128000, dtype=np.float32)
    metadata: dict | None = {"refinement": {"speech_intervals_ms": [[400, 3000]]}}
    if case == "impossible_pack":
        raw = (
            RawTiming("span-0/timing-0", "前", 0.50, 0.90),
            RawTiming("span-0/timing-1", "A", 0.90, 1.06),
            RawTiming("span-0/timing-2", "B", 1.06, 1.06),
            RawTiming("span-0/timing-3", "C", 1.06, 1.06),
            RawTiming("span-0/timing-4", "D", 1.06, 1.14),
            RawTiming("span-0/timing-5", "後", 1.14, 1.60),
        )
        eff = [
            TimedUnit("前", 500, 900),
            TimedUnit("A", 900, 1060),
            TimedUnit("D", 1060, 1140),
            TimedUnit("後", 1140, 1600),
        ]
        links = (("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-4",), ("span-0/timing-5",))
    elif case == "preexisting_overlap":
        raw = (
            RawTiming("span-0/timing-0", "前", 0.50, 0.90),
            RawTiming("span-0/timing-1", "A", 0.90, 1.40),
            RawTiming("span-0/timing-2", "B", 1.30, 1.30),
            RawTiming("span-0/timing-3", "C", 1.30, 1.70),
            RawTiming("span-0/timing-4", "後", 1.70, 2.10),
        )
        eff = [
            TimedUnit("前", 500, 900),
            TimedUnit("A", 900, 1400),
            TimedUnit("C", 1300, 1700),
            TimedUnit("後", 1700, 2100),
        ]
        links = (("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",), ("span-0/timing-4",))
    elif case == "speech_absent_window":
        raw = (
            RawTiming("span-0/timing-0", "前", 0.50, 0.90),
            RawTiming("span-0/timing-1", "A", 1.00, 1.40),
            RawTiming("span-0/timing-2", "B", 1.40, 1.40),
            RawTiming("span-0/timing-3", "C", 1.40, 1.80),
            RawTiming("span-0/timing-4", "後", 1.90, 2.30),
        )
        eff = [
            TimedUnit("前", 500, 900),
            TimedUnit("A", 1000, 1400),
            TimedUnit("C", 1400, 1800),
            TimedUnit("後", 1900, 2300),
        ]
        links = (("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",), ("span-0/timing-4",))
        metadata = {"refinement": {"speech_intervals_ms": [[500, 900], [1900, 2300]]}}
    elif case == "no_external_context":
        # Mirrors MC #02: both neighbors are zero-duration omitted groups, so no reliable external context exists.
        raw = (
            RawTiming("span-0/timing-0", "前", 0.90, 0.90),
            RawTiming("span-0/timing-1", "A", 1.00, 1.48),
            RawTiming("span-0/timing-2", "B", 1.48, 1.48),
            RawTiming("span-0/timing-3", "C", 1.48, 1.72),
            RawTiming("span-0/timing-4", "後", 1.72, 1.72),
        )
        eff = [TimedUnit("A", 1000, 1480), TimedUnit("C", 1480, 1720)]
        links = (("span-0/timing-1",), ("span-0/timing-3",))
    else:
        # L is 80ms (cannot shrink), R is 320ms (could shrink), but right has no external context!
        raw = (
            RawTiming("span-0/timing-0", "前", 0.60, 1.00),
            RawTiming("span-0/timing-1", "A", 1.00, 1.08),
            RawTiming("span-0/timing-2", "B", 1.08, 1.08),
            RawTiming("span-0/timing-3", "C", 1.08, 1.40),
        )
        eff = [TimedUnit("前", 600, 1000), TimedUnit("A", 1000, 1080), TimedUnit("C", 1080, 1400)]
        links = (("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",))

    art = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=eff,
        links=links,
        duration_samples=128000,
        metadata=metadata,
    )
    rec = recover_artifact(
        art,
        waveform,
        lambda *_: pytest.fail(f"{case} must be screened out before alignment"),
        policy=RecoveryPolicy(context_tokens=2, max_anchor_shift_ms=480),
    )
    assert rec.effective_units == art.effective_units
    groups = [
        g for g in rec.to_transcript().metadata["recovery"]["groups"] if "span-0/timing-2" in g["omitted_raw_ids"]
    ]
    assert groups[0]["reason"] == expected_reason


@pytest.mark.parametrize(
    "case, returned, speech_ms, expected_reason",
    [
        (
            "outer_context_drift",
            (
                LocalTimedUnit("前", 0.0, 0.72),  # drifted +320ms > 240ms
                LocalTimedUnit("A", 0.72, 0.88),
                LocalTimedUnit("B", 0.88, 1.04),
                LocalTimedUnit("C", 1.04, 1.36),
                LocalTimedUnit("後", 1.36, 1.76),
            ),
            [[500, 2400]],
            "context-anchor-drift-over-tolerance",
        ),
        (
            "anchor_expands_outward_no_clipping",
            (
                LocalTimedUnit("前", 0.0, 0.32),
                LocalTimedUnit("A", 0.32, 0.80),  # start moved outward 920 < 1000 -> MUST REJECT, never clip!
                LocalTimedUnit("B", 0.80, 1.04),
                LocalTimedUnit("C", 1.04, 1.36),
                LocalTimedUnit("後", 1.36, 1.76),
            ),
            [[500, 2400]],
            "anchor-revision-out-of-bounds",
        ),
        (
            "outer_boundary_drift_inward_over_tol",
            (
                LocalTimedUnit("前", 0.0, 0.40),
                LocalTimedUnit("A", 0.72, 0.88),  # start drifted +320ms > 240ms
                LocalTimedUnit("B", 0.88, 1.04),
                LocalTimedUnit("C", 1.04, 1.36),
                LocalTimedUnit("後", 1.36, 1.76),
            ),
            [[500, 2400]],
            "anchor-outer-boundary-drift-over-tolerance",
        ),
        (
            "inner_shift_over_limit",
            (
                LocalTimedUnit("前", 0.0, 0.40),
                LocalTimedUnit("A", 0.40, 0.48),  # inner shift 560ms > max_anchor_shift_ms (240ms in test)
                LocalTimedUnit("B", 0.48, 1.04),
                LocalTimedUnit("C", 1.04, 1.36),
                LocalTimedUnit("後", 1.36, 1.76),
            ),
            [[500, 2400]],
            "anchor-shift-over-limit",
        ),
        (
            "revised_anchor_too_short",
            (
                LocalTimedUnit("前", 0.0, 0.40),
                LocalTimedUnit("A", 0.56, 0.60),  # start +160ms<=240ms, end -440ms<=480ms, dur=40ms < 80ms
                LocalTimedUnit("B", 0.60, 1.04),
                LocalTimedUnit("C", 1.04, 1.36),
                LocalTimedUnit("後", 1.36, 1.76),
            ),
            [[500, 2400]],
            "revised-anchor-too-short",
        ),
        (
            "revised_anchor_speech_absent",
            (
                LocalTimedUnit("前", 0.0, 0.40),
                LocalTimedUnit("A", 0.40, 0.88),  # 1000..1480 has NO speech!
                LocalTimedUnit("B", 0.88, 1.04),  # 1480..1640 has speech
                LocalTimedUnit("C", 1.04, 1.36),
                LocalTimedUnit("後", 1.36, 1.76),
            ),
            [[600, 1000], [1480, 2400]],
            "revised-anchor-speech-absent",
        ),
        (
            "recovered_token_speech_absent",
            (
                LocalTimedUnit("前", 0.0, 0.40),
                LocalTimedUnit("A", 0.40, 0.88),
                LocalTimedUnit("B", 0.88, 1.04),  # 1480..1640 has NO speech!
                LocalTimedUnit("C", 1.04, 1.36),
                LocalTimedUnit("後", 1.36, 1.76),
            ),
            [[600, 1480], [1640, 2400]],
            "recovered-token-speech-absent",
        ),
        (
            "non_implicated_anchor_drift",
            (
                LocalTimedUnit("前", 0.0, 0.40),
                LocalTimedUnit("A", 0.40, 0.88),
                LocalTimedUnit("B", 0.88, 1.04),
                LocalTimedUnit("C", 1.32, 1.36),  # C not implicated, start +280ms > 240ms; 後 has 0ms drift
                LocalTimedUnit("後", 1.36, 1.76),
            ),
            [[500, 2400]],
            "anchor-drift-over-tolerance",
        ),
        (
            "omitted_outside_anchor_envelope",
            (
                LocalTimedUnit("前", 0.0, 0.24),
                LocalTimedUnit("A", 0.24, 0.32),
                LocalTimedUnit("B", 0.32, 0.48),  # starts at 920 < orig_L.start 1000
                LocalTimedUnit("C", 1.04, 1.36),
                LocalTimedUnit("後", 1.36, 1.76),
            ),
            [[500, 2400]],
            "recovered-token-outside-anchor-envelope",
        ),
    ],
)
def test_anchor_gap_alignment_rejects_invalid_drifting_unanchored_or_silent_returns(
    tmp_path: Path,
    case: str,
    returned: tuple[LocalTimedUnit, ...],
    speech_ms: list[list[int]],
    expected_reason: str,
) -> None:
    waveform = np.zeros(128000, dtype=np.float32)
    # Window [600, 2360]: 前[600,1000], A[1000,1640] (dur=640), B(zero), C[1640,1960], 後[1960,2360]
    raw = (
        RawTiming("span-0/timing-0", "前", 0.60, 1.00),
        RawTiming("span-0/timing-1", "A", 1.00, 1.64),
        RawTiming("span-0/timing-2", "B", 1.64, 1.64),
        RawTiming("span-0/timing-3", "C", 1.64, 1.96),
        RawTiming("span-0/timing-4", "後", 1.96, 2.36),
    )
    art = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[
            TimedUnit("前", 600, 1000),
            TimedUnit("A", 1000, 1640),
            TimedUnit("C", 1640, 1960),
            TimedUnit("後", 1960, 2360),
        ],
        links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",), ("span-0/timing-4",)),
        duration_samples=128000,
        metadata={"refinement": {"speech_intervals_ms": speech_ms}},
    )
    max_shift = 240 if case == "inner_shift_over_limit" else 480
    rec = recover_artifact(
        art,
        waveform,
        lambda *_: returned,
        policy=RecoveryPolicy(context_tokens=1, max_anchor_shift_ms=max_shift),
    )
    assert rec.effective_units == art.effective_units
    audit = rec.to_transcript().metadata["recovery"]
    assert audit["summary"]["accepted_raw_units"] == 0
    assert audit["summary"]["revised_anchor_count"] == 0
    assert audit["groups"][0]["reason"] == expected_reason


def test_anchor_gap_rejects_implicated_anchor_without_side_context(tmp_path: Path) -> None:
    """When only left context exists, revising the right anchor MUST be rejected."""
    waveform = np.zeros(128000, dtype=np.float32)
    raw = (
        RawTiming("span-0/timing-0", "前", 0.60, 1.00),
        RawTiming("span-0/timing-1", "A", 1.00, 1.24),
        RawTiming("span-0/timing-2", "B", 1.24, 1.24),
        RawTiming("span-0/timing-3", "C", 1.24, 1.56),
    )
    art = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[TimedUnit("前", 600, 1000), TimedUnit("A", 1000, 1240), TimedUnit("C", 1240, 1560)],
        links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",)),
        duration_samples=128000,
        metadata={"refinement": {"speech_intervals_ms": [[500, 1700]]}},
    )

    def aligner(_w, _sr, _text, _lang):
        # B lands inside C (1240..1320), implicating R ('C'), which has NO right context!
        return (
            LocalTimedUnit("前", 0.0, 0.40),
            LocalTimedUnit("A", 0.40, 0.64),
            LocalTimedUnit("B", 0.64, 0.72),
            LocalTimedUnit("C", 0.72, 0.96),
        )

    rec = recover_artifact(art, waveform, aligner, policy=RecoveryPolicy(context_tokens=1, max_anchor_shift_ms=480))
    assert rec.effective_units == art.effective_units
    assert rec.to_transcript().metadata["recovery"]["groups"][0]["reason"] == "revised-anchor-lacks-external-context"


def test_anchor_gap_protects_standard_round5_anchors_and_handles_neighbor_conflicts_deterministically(
    tmp_path: Path,
) -> None:
    """Protect Round 5 accepted anchors and abstain symmetrically on conflicting neighboring anchor revisions."""
    waveform = np.zeros(160000, dtype=np.float32)

    # 1. Standard Round 5 recovery uses anchor 'B' (unit-2) as outer context anchor;
    # adjacent anchor-gap group (A [X] B) tries to revise 'B' -> Round 5 wins, anchor-gap rejected!
    raw_r5_ctx = (
        RawTiming("span-0/timing-0", "P", 0.40, 0.70),
        RawTiming("span-0/timing-1", "A", 0.70, 1.10),
        RawTiming("span-0/timing-2", "X", 1.10, 1.10),
        RawTiming("span-0/timing-3", "B", 1.10, 1.30),
        RawTiming("span-0/timing-4", "C", 1.30, 1.50),
        RawTiming("span-0/timing-5", "Y", 1.60, 1.60),
        RawTiming("span-0/timing-6", "D", 1.70, 1.80),
        RawTiming("span-0/timing-7", "Q", 1.80, 2.20),
    )
    # Here: B (unit-2) is left_ctx of R5 group (C [Y] D, 500ms at k=1: [1100, 2200]), AND right anchor of (A [X] B)!
    art_protect = _qwen_artifact(
        tmp_path,
        raw_units=raw_r5_ctx,
        effective=[
            TimedUnit("P", 400, 700),
            TimedUnit("A", 700, 1100),
            TimedUnit("B", 1100, 1300),
            TimedUnit("C", 1300, 1500),
            TimedUnit("D", 1700, 1800),
            TimedUnit("Q", 1800, 2200),
        ],
        links=(
            ("span-0/timing-0",),
            ("span-0/timing-1",),
            ("span-0/timing-3",),
            ("span-0/timing-4",),
            ("span-0/timing-6",),
            ("span-0/timing-7",),
        ),
        duration_samples=160000,
        metadata={"refinement": {"speech_intervals_ms": [[350, 2300]]}},
    )

    def protect_aligner(_w, _sr, text: str, _lang: str):
        if text == "C Y D":
            # Force context retry k=1 -> B C Y D Q
            return (LocalTimedUnit("C", 0.0, 0.2), LocalTimedUnit("Y", 0.25, 0.25), LocalTimedUnit("D", 0.4, 0.5))
        if text == "B C Y D Q":
            return (
                LocalTimedUnit("B", 0.0, 0.2),
                LocalTimedUnit("C", 0.2, 0.4),
                LocalTimedUnit("Y", 0.45, 0.55),
                LocalTimedUnit("D", 0.6, 0.7),
                LocalTimedUnit("Q", 0.7, 1.1),
            )
        assert text == "P A X B C"
        # Anchor-gap tries to revise B (unit-2) from [1100, 1300] -> [1200, 1300]
        return (
            LocalTimedUnit("P", 0.0, 0.3),
            LocalTimedUnit("A", 0.3, 0.7),
            LocalTimedUnit("X", 0.7, 0.8),
            LocalTimedUnit("B", 0.8, 0.9),
            LocalTimedUnit("C", 0.9, 1.1),
        )

    rec_protect = recover_artifact(
        art_protect, waveform, protect_aligner, policy=RecoveryPolicy(context_tokens=1, max_anchor_shift_ms=480)
    )
    # Standard Round 5 unit Y is preserved; anchor-gap X is rejected to protect R5's anchor B!
    assert [u.id for u in rec_protect.effective_units if u.id.startswith("recovered:")] == ["recovered:span-0/timing-5"]
    assert next(u for u in rec_protect.effective_units if u.id == "unit-2").timing == TimedUnit("B", 1100, 1300)
    audit_p = rec_protect.to_transcript().metadata["recovery"]
    assert audit_p["summary"]["anchor_gap_conflict_rejected_groups"] == 1
    ag_p = next(g for g in audit_p["groups"] if g["omitted_raw_ids"] == ["span-0/timing-2"])
    assert ag_p["reason"] == "anchor-conflict-with-standard-recovery"
    assert ag_p["conflict_anchor_effective_ids"] == ["unit-2"]

    # 2. Two neighboring anchor-gap groups BOTH try to revise the SAME shared anchor -> symmetric abstention!
    # Layout: P A [X] B C [Y] D Q — wait: to revise B from both sides with external context on both sides,
    # put B as right anchor of G1 and left_ctx of G2 (or test G1 revising B while G2 references B unchanged!).
    # Wait: G1=(A [X] B) with right_ctx=[C], G2=(C [Y] D) with left_ctx=[B]!
    # G1 revises B (and references C), G2 revises C (and references B) -> BOTH conflict and abstain!
    raw_pair = (
        RawTiming("span-0/timing-0", "P", 0.40, 0.70),
        RawTiming("span-0/timing-1", "A", 0.70, 1.00),
        RawTiming("span-0/timing-2", "X", 1.00, 1.00),  # G1
        RawTiming("span-0/timing-3", "B", 1.00, 1.40),  # shared!
        RawTiming("span-0/timing-4", "C", 1.40, 1.80),  # shared!
        RawTiming("span-0/timing-5", "Y", 1.80, 1.80),  # G2
        RawTiming("span-0/timing-6", "D", 1.80, 2.10),
        RawTiming("span-0/timing-7", "Q", 2.10, 2.50),
    )
    art_pair = _qwen_artifact(
        tmp_path,
        raw_units=raw_pair,
        effective=[
            TimedUnit("P", 400, 700),
            TimedUnit("A", 700, 1000),
            TimedUnit("B", 1000, 1400),
            TimedUnit("C", 1400, 1800),
            TimedUnit("D", 1800, 2100),
            TimedUnit("Q", 2100, 2500),
        ],
        links=(
            ("span-0/timing-0",),
            ("span-0/timing-1",),
            ("span-0/timing-3",),
            ("span-0/timing-4",),
            ("span-0/timing-6",),
            ("span-0/timing-7",),
        ),
        duration_samples=160000,
        metadata={"refinement": {"speech_intervals_ms": [[350, 2600]]}},
    )

    def conflict_aligner(_w, _sr, text: str, _lang: str):
        if text == "P A X B C":
            # G1 revises B: [1000, 1400] -> [1160, 1400]
            return (
                LocalTimedUnit("P", 0.0, 0.30),
                LocalTimedUnit("A", 0.30, 0.60),
                LocalTimedUnit("X", 0.60, 0.76),
                LocalTimedUnit("B", 0.76, 1.00),
                LocalTimedUnit("C", 1.00, 1.40),
            )
        assert text == "B C Y D Q"
        # G2 revises C: [1400, 1800] -> [1400, 1640] (while relying on B as outer ctx!)
        return (
            LocalTimedUnit("B", 0.0, 0.40),
            LocalTimedUnit("C", 0.40, 0.64),
            LocalTimedUnit("Y", 0.64, 0.80),
            LocalTimedUnit("D", 0.80, 1.10),
            LocalTimedUnit("Q", 1.10, 1.50),
        )

    rec_conflict = recover_artifact(
        art_pair, waveform, conflict_aligner, policy=RecoveryPolicy(context_tokens=1, max_anchor_shift_ms=480)
    )
    assert rec_conflict.effective_units == art_pair.effective_units
    audit_c = rec_conflict.to_transcript().metadata["recovery"]
    assert audit_c["summary"]["accepted_raw_units"] == 0
    assert audit_c["summary"]["anchor_gap_conflict_rejected_groups"] == 2
    assert all(g["reason"] == "conflicting-anchor-revision" for g in audit_c["groups"])

    # 3. Same layout, but G1 revises A (NOT B) and G2 revises D (NOT C): completely disjoint revisions -> BOTH accept!
    def compatible_aligner(_w, _sr, text: str, _lang: str):
        if text == "P A X B C":
            return (
                LocalTimedUnit("P", 0.0, 0.30),
                LocalTimedUnit("A", 0.30, 0.44),
                LocalTimedUnit("X", 0.44, 0.60),
                LocalTimedUnit("B", 0.60, 1.00),
                LocalTimedUnit("C", 1.00, 1.40),
            )
        assert text == "B C Y D Q"
        return (
            LocalTimedUnit("B", 0.0, 0.40),
            LocalTimedUnit("C", 0.40, 0.80),
            LocalTimedUnit("Y", 0.80, 0.96),
            LocalTimedUnit("D", 0.96, 1.10),
            LocalTimedUnit("Q", 1.10, 1.50),
        )

    rec_compat = recover_artifact(
        art_pair, waveform, compatible_aligner, policy=RecoveryPolicy(context_tokens=1, max_anchor_shift_ms=480)
    )
    assert [u.id for u in rec_compat.effective_units if u.id.startswith("recovered:")] == [
        "recovered:span-0/timing-2",
        "recovered:span-0/timing-5",
    ]
    assert [r["effective_id"] for r in rec_compat.to_transcript().metadata["recovery"]["revised_anchors"]] == [
        "unit-1",
        "unit-4",
    ]

    # 4. Failed neighbor does NOT block a valid neighbor (mirrors radio #19/#20: ない [よう] に [言っ] てる).
    raw_rad = (
        RawTiming("span-0/timing-0", "間違え", 0.68, 1.00),
        RawTiming("span-0/timing-1", "ない", 1.00, 1.16),
        RawTiming("span-0/timing-2", "よう", 1.16, 1.16),
        RawTiming("span-0/timing-3", "に", 1.16, 1.24),
        RawTiming("span-0/timing-4", "言っ", 1.24, 1.24),
        RawTiming("span-0/timing-5", "てる", 1.24, 1.40),
        RawTiming("span-0/timing-6", "ん", 1.40, 1.56),
        RawTiming("span-0/timing-7", "です", 1.56, 1.72),
        RawTiming("span-0/timing-8", "けど", 1.72, 1.96),
    )
    art_rad = _qwen_artifact(
        tmp_path,
        raw_units=raw_rad,
        effective=[
            TimedUnit("間違え", 680, 1000),
            TimedUnit("ない", 1000, 1160),
            TimedUnit("に", 1160, 1240),
            TimedUnit("てる", 1240, 1400),
            TimedUnit("ん", 1400, 1560),
            TimedUnit("です", 1560, 1720),
            TimedUnit("けど", 1720, 1960),
        ],
        links=(
            ("span-0/timing-0",),
            ("span-0/timing-1",),
            ("span-0/timing-3",),
            ("span-0/timing-5",),
            ("span-0/timing-6",),
            ("span-0/timing-7",),
            ("span-0/timing-8",),
        ),
        duration_samples=160000,
        metadata={"refinement": {"speech_intervals_ms": [[600, 2000]]}},
    )

    def rad_aligner(_w, _sr, text: str, _lang: str):
        if text == "間違えないように":
            return (
                LocalTimedUnit("間違え", 0.0, 0.32),
                LocalTimedUnit("ない", 0.32, 0.40),
                LocalTimedUnit("よう", 0.40, 0.48),
                LocalTimedUnit("に", 0.48, 0.56),
            )
        # Neighbor 'に言ってるんですけど' collapses '言っ' to zero.
        return (
            LocalTimedUnit("に", 0.0, 0.08),
            LocalTimedUnit("言っ", 0.08, 0.08),
            LocalTimedUnit("てる", 0.08, 0.24),
            LocalTimedUnit("ん", 0.24, 0.40),
            LocalTimedUnit("です", 0.40, 0.56),
            LocalTimedUnit("けど", 0.56, 0.80),
        )

    rec_rad = recover_artifact(
        art_rad, waveform, rad_aligner, policy=RecoveryPolicy(context_tokens=3, max_anchor_shift_ms=480)
    )
    assert [(u.id, u.timing.start_ms, u.timing.end_ms) for u in rec_rad.effective_units[:4]] == [
        ("unit-0", 680, 1000),
        ("unit-1", 1000, 1080),
        ("recovered:span-0/timing-2", 1080, 1160),
        ("unit-2", 1160, 1240),
    ]

    # 5. Asymmetric conflict: G1 revises B while G2 revises D (disjoint revised IDs) yet G2 relied on B as left_ctx!
    def asym_conflict_aligner(_w, _sr, text: str, _lang: str):
        if text == "P A X B C":
            return (
                LocalTimedUnit("P", 0.0, 0.30),
                LocalTimedUnit("A", 0.30, 0.60),
                LocalTimedUnit("X", 0.60, 0.76),
                LocalTimedUnit("B", 0.76, 1.00),
                LocalTimedUnit("C", 1.00, 1.40),
            )
        assert text == "B C Y D Q"
        return (
            LocalTimedUnit("B", 0.0, 0.40),
            LocalTimedUnit("C", 0.40, 0.80),
            LocalTimedUnit("Y", 0.80, 0.96),
            LocalTimedUnit("D", 0.96, 1.10),
            LocalTimedUnit("Q", 1.10, 1.50),
        )

    rec_asym = recover_artifact(
        art_pair, waveform, asym_conflict_aligner, policy=RecoveryPolicy(context_tokens=1, max_anchor_shift_ms=480)
    )
    assert rec_asym.effective_units == art_pair.effective_units
    assert all(
        g["reason"] == "conflicting-anchor-revision" for g in rec_asym.to_transcript().metadata["recovery"]["groups"]
    )


def test_with_recovered_units_enforces_strict_anchor_revision_contracts(tmp_path: Path) -> None:
    """Artifact contract rejects unrelated edits, outward expansion, text changes, or non-adjacent revisions."""
    raw = (
        RawTiming("span-0/timing-0", "前", 0.50, 0.80),
        RawTiming("span-0/timing-1", "A", 0.80, 1.20),
        RawTiming("span-0/timing-2", "B", 1.20, 1.20),
        RawTiming("span-0/timing-3", "C", 1.20, 1.50),
    )
    art = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[TimedUnit("前", 500, 800), TimedUnit("A", 800, 1200), TimedUnit("C", 1200, 1500)],
        links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",)),
    )
    rec_b = EffectiveUnit("recovered:span-0/timing-2", TimedUnit("B", 1040, 1200), ("span-0/timing-2",), "word")
    rev_a = EffectiveUnit("unit-1", TimedUnit("A", 800, 1040), ("span-0/timing-1",), "word")

    # Without revised_anchor_ids, changing unit-1 is still rejected!
    with pytest.raises(ValueError, match="preserve all existing effective units"):
        art.with_recovered_units((art.effective_units[0], rev_a, rec_b, art.effective_units[2]), {"algorithm": "x"})

    # Revising an unrelated (non-adjacent) unit ('unit-0') is rejected!
    rev_unrelated = EffectiveUnit("unit-0", TimedUnit("前", 500, 720), ("span-0/timing-0",), "word")
    with pytest.raises(ValueError, match="directly adjacent"):
        art.with_recovered_units(
            (rev_unrelated, rev_a, rec_b, art.effective_units[2]),
            {"algorithm": "x"},
            revised_anchor_ids=frozenset({"unit-0", "unit-1"}),
        )

    # Expanding an anchor outward beyond its original timing is rejected!
    expanded_a = EffectiveUnit("unit-1", TimedUnit("A", 760, 1040), ("span-0/timing-1",), "word")
    with pytest.raises(ValueError, match="sub-interval"):
        art.with_recovered_units(
            (art.effective_units[0], expanded_a, rec_b, art.effective_units[2]),
            {"algorithm": "x"},
            revised_anchor_ids=frozenset({"unit-1"}),
        )

    # Changing text of revised anchor is rejected!
    renamed_a = EffectiveUnit("unit-1", TimedUnit("X", 800, 1040), ("span-0/timing-1",), "word")
    with pytest.raises(ValueError, match="preserve text"):
        art.with_recovered_units(
            (art.effective_units[0], renamed_a, rec_b, art.effective_units[2]),
            {"algorithm": "x"},
            revised_anchor_ids=frozenset({"unit-1"}),
        )

    # Overlapping recovered unit and revised anchor is rejected!
    overlap_b = EffectiveUnit("recovered:span-0/timing-2", TimedUnit("B", 1000, 1200), ("span-0/timing-2",), "word")
    with pytest.raises(ValueError, match="overlaps"):
        art.with_recovered_units(
            (art.effective_units[0], rev_a, overlap_b, art.effective_units[2]),
            {"algorithm": "x"},
            revised_anchor_ids=frozenset({"unit-1"}),
        )


def test_cli_recover_artifact_max_anchor_shift_ms_flag(tmp_path: Path, monkeypatch) -> None:
    """CLI --max-anchor-shift-ms validates before model loading and runs opt-in anchor-gap recovery end-to-end."""
    _make_local_aligner_dir(tmp_path)
    source = tmp_path / "clip.wav"
    source.write_bytes(b"fake-media")
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "engine": "qwen3-asr",
                "models": {"qwen3_aligner": "models/Qwen3-ForcedAligner-0.6B"},
                "inference": {"language": "ja", "device": "cpu", "precision": "auto"},
            }
        ),
        encoding="utf-8",
    )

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
            RawTiming("span-0/timing-0", "D", 1.00, 1.16),
            RawTiming("span-0/timing-1", "4", 1.16, 1.72),
            RawTiming("span-0/timing-2", "DJ", 1.72, 1.72),
            RawTiming("span-0/timing-3", "の", 1.72, 1.80),
            RawTiming("span-0/timing-4", "一員", 1.88, 2.20),
        )
        span = RawSpan(
            "span-0",
            "D4DJの一員",
            "Japanese",
            "model-input",
            "word",
            raw,
            window=AudioWindow(audio.audio_id, audio.timeline.source_range, audio.timeline.source_range),
            cut_reason="source-end",
        )
        cfg_obj = AppConfig(engine="qwen3-asr")
        cfg_obj.inference.device = "cpu"
        art = AcousticArtifact.from_result(
            audio,
            Transcript(
                "qwen3-asr-1.7b",
                "Japanese",
                "D4DJの一員",
                [
                    TimedUnit("D", 1000, 1160),
                    TimedUnit("4", 1160, 1720),
                    TimedUnit("の", 1720, 1800),
                    TimedUnit("一員", 1880, 2200),
                ],
                {"refinement": {"speech_intervals_ms": [[950, 2250]]}},
            ),
            EvidenceBundle(
                (span,), (("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",), ("span-0/timing-4",))
            ),
            plan=resolve_execution_plan(cfg_obj, tmp_path),
            device="cpu",
        )
    orig_path = tmp_path / "orig.acoustic.json"
    write_artifact(orig_path, art)

    monkeypatch.setattr(
        "simpleasr.recovery.open_qwen_aligner",
        lambda _rt: pytest.fail("invalid max_anchor_shift_ms must fail before loading aligner"),
    )
    # Missing --context-tokens >= 1 fails before model loading.
    with pytest.raises(ValueError, match="requires context_tokens >= 1"):
        cli.run(
            cli.build_parser().parse_args(
                [
                    "recover-artifact",
                    str(orig_path),
                    "--media",
                    str(source),
                    "--acoustic-json",
                    str(tmp_path / "bad.acoustic.json"),
                    "-o",
                    str(tmp_path / "bad.ass"),
                    "-c",
                    str(cfg_path),
                    "--max-anchor-shift-ms",
                    "480",
                ]
            )
        )

    from contextlib import contextmanager

    @contextmanager
    def fake_open(_runtime):
        yield lambda _w, _sr, text, _l: (
            LocalTimedUnit("D", 0.0, 0.16),
            LocalTimedUnit("4", 0.16, 0.32),
            LocalTimedUnit("DJ", 0.32, 0.72),
            LocalTimedUnit("の", 0.72, 0.80),
            LocalTimedUnit("一員", 0.80, 1.20),
        )

    monkeypatch.setattr("simpleasr.recovery.open_qwen_aligner", fake_open)
    out_acoustic = tmp_path / "ag.acoustic.json"
    out_review = tmp_path / "ag.review.json"
    out_ass = tmp_path / "ag.ass"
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
                "--context-tokens",
                "1",
                "--max-anchor-shift-ms",
                "480",
            ]
        )
    )
    assert rc == 0
    loaded = load_artifact(out_acoustic)
    assert [(u.timing.text, u.timing.start_ms, u.timing.end_ms) for u in loaded.effective_units] == [
        ("D", 1000, 1160),
        ("4", 1160, 1320),
        ("DJ", 1320, 1720),
        ("の", 1720, 1800),
        ("一員", 1880, 2200),
    ]
    rec_meta = loaded.to_transcript().metadata["recovery"]
    assert rec_meta["policy"]["max_anchor_shift_ms"] == 480
    assert rec_meta["summary"]["revised_anchor_count"] == 1
    cues, _ = load_review(out_review)
    assert len(cues) == 1
    assert "D4DJ" in cues[0].text


@pytest.mark.parametrize(
    "case, metadata, explicit_speech, expected_reason",
    [
        ("no_metadata", None, None, "speech-evidence-unavailable"),
        (
            "abstained",
            {"refinement": {"abstained": True, "speech_intervals_ms": [[950, 2250]]}},
            None,
            "speech-evidence-unavailable",
        ),
        ("empty_intervals", {"refinement": {"speech_intervals_ms": []}}, None, "speech-absent-in-window"),
        ("null_intervals", {"refinement": {"speech_intervals_ms": None}}, None, "speech-evidence-unavailable"),
        (
            "malformed_negative",
            {"refinement": {"speech_intervals_ms": [[-10, 2250]]}},
            None,
            "speech-evidence-unavailable",
        ),
        (
            "malformed_zero_len",
            {"refinement": {"speech_intervals_ms": [[1500, 1500]]}},
            None,
            "speech-evidence-unavailable",
        ),
        (
            "malformed_inverted",
            {"refinement": {"speech_intervals_ms": [[1600, 1500]]}},
            None,
            "speech-evidence-unavailable",
        ),
        (
            "malformed_bool",
            {"refinement": {"speech_intervals_ms": [[True, 2250]]}},
            None,
            "speech-evidence-unavailable",
        ),
        ("malformed_explicit", None, ((-10, 2250),), "speech-evidence-unavailable"),
        ("empty_explicit", None, (), "speech-absent-in-window"),
    ],
)
@pytest.mark.parametrize("require_speech_flag", [True, False])
def test_anchor_gap_abstains_without_valid_speech_evidence_regardless_of_policy_flag(
    tmp_path: Path,
    case: str,
    metadata: dict | None,
    explicit_speech: tuple[tuple[int, int], ...] | None,
    expected_reason: str,
    require_speech_flag: bool,
) -> None:
    """Anchor-revision path must abstain without valid speech evidence even on zero waveform or policy flag disabled."""
    waveform = np.zeros(128000, dtype=np.float32)
    raw = (
        RawTiming("span-0/timing-0", "D", 1.00, 1.16),
        RawTiming("span-0/timing-1", "4", 1.16, 1.72),
        RawTiming("span-0/timing-2", "DJ", 1.72, 1.72),
        RawTiming("span-0/timing-3", "の", 1.72, 1.80),
        RawTiming("span-0/timing-4", "一員", 1.88, 2.20),
    )
    art = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[
            TimedUnit("D", 1000, 1160),
            TimedUnit("4", 1160, 1720),
            TimedUnit("の", 1720, 1800),
            TimedUnit("一員", 1880, 2200),
        ],
        links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",), ("span-0/timing-4",)),
        span_text="D4DJの一員",
        duration_samples=128000,
        metadata=metadata,
    )

    def plausible_aligner(_w, _sr, _text, _lang):
        return (
            LocalTimedUnit("D", 0.0, 0.16),
            LocalTimedUnit("4", 0.16, 0.32),
            LocalTimedUnit("DJ", 0.32, 0.72),
            LocalTimedUnit("の", 0.72, 0.80),
            LocalTimedUnit("一員", 0.80, 1.20),
        )

    called = False

    def guarded_aligner(*args):
        nonlocal called
        called = True
        return plausible_aligner(*args)

    rec = recover_artifact(
        art,
        waveform,
        guarded_aligner,
        policy=RecoveryPolicy(
            context_tokens=1,
            max_anchor_shift_ms=480,
            require_speech_when_available=require_speech_flag,
        ),
        speech_intervals_ms=explicit_speech,
    )
    assert not called, f"{case} (flag={require_speech_flag}) must screen out before aligner"
    assert rec.effective_units == art.effective_units
    audit = rec.to_transcript().metadata["recovery"]
    assert audit["summary"]["accepted_raw_units"] == 0
    assert audit["summary"]["revised_anchor_count"] == 0
    assert audit["groups"][0]["reason"] == expected_reason


@pytest.mark.parametrize(
    "case, speech_ms, returned, expected_reason",
    [
        (
            "window_speech_absent",
            [[500, 900], [2300, 2600]],
            None,
            "speech-absent-in-window",
        ),
        (
            "recovered_token_speech_absent",
            [[1000, 1320], [1720, 2200]],
            (
                LocalTimedUnit("D", 0.0, 0.16),
                LocalTimedUnit("4", 0.16, 0.32),
                LocalTimedUnit("DJ", 0.32, 0.72),  # [1320, 1720] has 0ms speech overlap
                LocalTimedUnit("の", 0.72, 0.80),
                LocalTimedUnit("一員", 0.80, 1.20),
            ),
            "recovered-token-speech-absent",
        ),
        (
            "revised_left_anchor_speech_absent",
            [[1000, 1160], [1320, 2200]],
            (
                LocalTimedUnit("D", 0.0, 0.16),
                LocalTimedUnit("4", 0.16, 0.32),  # [1160, 1320] has 0ms speech overlap
                LocalTimedUnit("DJ", 0.32, 0.72),
                LocalTimedUnit("の", 0.72, 0.80),
                LocalTimedUnit("一員", 0.80, 1.20),
            ),
            "revised-anchor-speech-absent",
        ),
        (
            "revised_right_anchor_speech_absent",
            [[1000, 1800], [2120, 2500]],
            (
                LocalTimedUnit("D", 0.0, 0.16),
                LocalTimedUnit("4", 0.16, 0.72),
                LocalTimedUnit("DJ", 0.72, 0.80),  # [1720, 1800] has speech
                LocalTimedUnit("の", 0.80, 1.12),  # [1800, 2120] has 0ms speech overlap
                LocalTimedUnit("一員", 1.12, 1.44),
            ),
            "revised-anchor-speech-absent",
        ),
    ],
)
def test_anchor_gap_enforces_speech_overlap_when_require_speech_flag_disabled(
    tmp_path: Path,
    case: str,
    speech_ms: list[list[int]],
    returned: tuple[LocalTimedUnit, ...] | None,
    expected_reason: str,
) -> None:
    """Disabling legacy require_speech_when_available must NOT disable speech checks on anchor revision."""
    waveform = np.zeros(128000, dtype=np.float32)
    if case == "revised_right_anchor_speech_absent":
        raw = (
            RawTiming("span-0/timing-0", "D", 1.00, 1.16),
            RawTiming("span-0/timing-1", "4", 1.16, 1.72),
            RawTiming("span-0/timing-2", "DJ", 1.72, 1.72),
            RawTiming("span-0/timing-3", "の", 1.72, 2.12),
            RawTiming("span-0/timing-4", "一員", 2.12, 2.44),
        )
        eff = [
            TimedUnit("D", 1000, 1160),
            TimedUnit("4", 1160, 1720),
            TimedUnit("の", 1720, 2120),
            TimedUnit("一員", 2120, 2440),
        ]
    else:
        raw = (
            RawTiming("span-0/timing-0", "D", 1.00, 1.16),
            RawTiming("span-0/timing-1", "4", 1.16, 1.72),
            RawTiming("span-0/timing-2", "DJ", 1.72, 1.72),
            RawTiming("span-0/timing-3", "の", 1.72, 1.80),
            RawTiming("span-0/timing-4", "一員", 1.88, 2.20),
        )
        eff = [
            TimedUnit("D", 1000, 1160),
            TimedUnit("4", 1160, 1720),
            TimedUnit("の", 1720, 1800),
            TimedUnit("一員", 1880, 2200),
        ]
    art = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=eff,
        links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",), ("span-0/timing-4",)),
        span_text="D4DJの一員",
        duration_samples=128000,
        metadata={"refinement": {"speech_intervals_ms": speech_ms}},
    )

    def aligner(*_args):
        if returned is None:
            pytest.fail("window_speech_absent must screen out before aligner")
        return returned

    rec = recover_artifact(
        art,
        waveform,
        aligner,
        policy=RecoveryPolicy(
            context_tokens=1,
            max_anchor_shift_ms=480,
            require_speech_when_available=False,
        ),
    )
    assert rec.effective_units == art.effective_units
    audit = rec.to_transcript().metadata["recovery"]
    assert audit["summary"]["accepted_raw_units"] == 0
    assert audit["summary"]["revised_anchor_count"] == 0
    assert audit["groups"][0]["reason"] == expected_reason


def test_ordinary_round5_recovery_keeps_optional_speech_behavior_unchanged(tmp_path: Path) -> None:
    """Standard Round 5 recovery still works without speech metadata or with require_speech_when_available=False."""
    waveform = np.zeros(80000, dtype=np.float32)
    raw = (
        RawTiming("span-0/timing-0", "びっくり", 0.5, 0.8),
        RawTiming("span-0/timing-1", "なんか", 1.2, 1.2),
        RawTiming("span-0/timing-2", "ごめん", 2.0, 2.4),
    )
    # No speech metadata at all.
    art_no_speech = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[TimedUnit("びっくり", 500, 800), TimedUnit("ごめん", 2000, 2400)],
        links=(("span-0/timing-0",), ("span-0/timing-2",)),
        metadata=None,
    )
    # Speech metadata present, but gap [800, 2000] has no speech; legacy flag disabled.
    art_disabled = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=[TimedUnit("びっくり", 500, 800), TimedUnit("ごめん", 2000, 2400)],
        links=(("span-0/timing-0",), ("span-0/timing-2",)),
        metadata={"refinement": {"speech_intervals_ms": [[500, 800], [2000, 2400]]}},
    )
    ret = (
        LocalTimedUnit("びっくり", 0.0, 0.3),
        LocalTimedUnit("なんか", 0.6, 0.9),
        LocalTimedUnit("ごめん", 1.5, 1.9),
    )

    rec1 = recover_artifact(art_no_speech, waveform, lambda *_: ret, policy=RecoveryPolicy(context_tokens=1))
    assert [u.id for u in rec1.effective_units] == ["unit-0", "recovered:span-0/timing-1", "unit-1"]

    rec2 = recover_artifact(
        art_disabled,
        waveform,
        lambda *_: ret,
        policy=RecoveryPolicy(context_tokens=1, require_speech_when_available=False),
    )
    assert [u.id for u in rec2.effective_units] == ["unit-0", "recovered:span-0/timing-1", "unit-1"]


@pytest.mark.parametrize(
    "side, anchor_pred_s, max_shift, tol, expected_accept, expected_reason",
    [
        # Left anchor original [1160, 1720] in window starting at 1000ms (local [0.16, 0.72]).
        # Exact reproduction: outer +160ms (>80), inner -80ms (<=80), tol=240 -> MUST REJECT!
        ("left", (0.32, 0.64), 80, 240, False, "anchor-shift-over-limit"),
        # Exact boundary: outer +80ms == 80, inner -80ms == 80 -> ACCEPT!
        ("left", (0.24, 0.64), 80, 240, True, None),
        # Outer boundary +1ms over shift limit (+81ms > 80) -> REJECT!
        ("left", (0.241, 0.64), 80, 240, False, "anchor-shift-over-limit"),
        # Inner boundary +1ms over shift limit (-81ms > 80) -> REJECT!
        ("left", (0.24, 0.639), 80, 240, False, "anchor-shift-over-limit"),
        # Outward move (-40ms) within shift limit and tol -> MUST REJECT (no clipping)!
        ("left", (0.12, 0.64), 80, 240, False, "anchor-revision-out-of-bounds"),
        # Stricter anchor_tolerance_ms (40 < 80): outer +60ms (>40, <=80) -> REJECT outer tolerance!
        ("left", (0.22, 0.64), 80, 40, False, "anchor-outer-boundary-drift-over-tolerance"),
        # Right anchor mirror: original [1720, 2280] in window starting at 1000ms (local [0.72, 1.28]).
        # Mirror reproduction: inner +80ms (<=80), outer -160ms (>80), tol=240 -> MUST REJECT!
        ("right", (0.80, 1.12), 80, 240, False, "anchor-shift-over-limit"),
        # Exact boundary mirror: inner +80ms == 80, outer -80ms == 80 -> ACCEPT!
        ("right", (0.80, 1.20), 80, 240, True, None),
        # Outer boundary +1ms over shift limit (-81ms > 80) -> REJECT!
        ("right", (0.80, 1.199), 80, 240, False, "anchor-shift-over-limit"),
        # Inner boundary +1ms over shift limit (+81ms > 80) -> REJECT!
        ("right", (0.801, 1.20), 80, 240, False, "anchor-shift-over-limit"),
        # Outward move (+40ms) within shift limit and tol -> MUST REJECT (no clipping)!
        ("right", (0.80, 1.32), 80, 240, False, "anchor-revision-out-of-bounds"),
        # Stricter anchor_tolerance_ms (40 < 80): outer -60ms (>40, <=80) -> REJECT outer tolerance!
        ("right", (0.80, 1.22), 80, 40, False, "anchor-outer-boundary-drift-over-tolerance"),
    ],
)
def test_anchor_gap_enforces_max_anchor_shift_on_both_endpoints_left_and_right(
    tmp_path: Path,
    side: str,
    anchor_pred_s: tuple[float, float],
    max_shift: int,
    tol: int,
    expected_accept: bool,
    expected_reason: str | None,
) -> None:
    """Enforce max_anchor_shift_ms on BOTH endpoints of revised left/right anchors, with exact bounds & no clipping."""
    waveform = np.zeros(128000, dtype=np.float32)
    if side == "left":
        # Window [1000, 2200]: D[1000,1160], 4[1160,1720], DJ(0), の[1720,1800], 一員[1880,2200]
        raw = (
            RawTiming("span-0/timing-0", "D", 1.00, 1.16),
            RawTiming("span-0/timing-1", "4", 1.16, 1.72),
            RawTiming("span-0/timing-2", "DJ", 1.72, 1.72),
            RawTiming("span-0/timing-3", "の", 1.72, 1.80),
            RawTiming("span-0/timing-4", "一員", 1.88, 2.20),
        )
        eff = [
            TimedUnit("D", 1000, 1160),
            TimedUnit("4", 1160, 1720),
            TimedUnit("の", 1720, 1800),
            TimedUnit("一員", 1880, 2200),
        ]
        # Place DJ from anchor_pred_s[1] to 0.72 (>=80ms since anchor_pred_s[1] <= 0.64).
        # Keep outer context D non-overlapping even when anchor_pred_s[0] moves outward (< 0.16).
        d_end = min(0.16, anchor_pred_s[0])
        returned = (
            LocalTimedUnit("D", 0.0, d_end),
            LocalTimedUnit("4", anchor_pred_s[0], anchor_pred_s[1]),
            LocalTimedUnit("DJ", anchor_pred_s[1], 0.72),
            LocalTimedUnit("の", 0.72, 0.80),
            LocalTimedUnit("一員", 0.88, 1.20),
        )
    else:
        # Window [1000, 2500]: D[1000,1160], 4[1160,1720], DJ(0), の[1720,2280], 一員[2280,2500]
        raw = (
            RawTiming("span-0/timing-0", "D", 1.00, 1.16),
            RawTiming("span-0/timing-1", "4", 1.16, 1.72),
            RawTiming("span-0/timing-2", "DJ", 1.72, 1.72),
            RawTiming("span-0/timing-3", "の", 1.72, 2.28),
            RawTiming("span-0/timing-4", "一員", 2.28, 2.50),
        )
        eff = [
            TimedUnit("D", 1000, 1160),
            TimedUnit("4", 1160, 1720),
            TimedUnit("の", 1720, 2280),
            TimedUnit("一員", 2280, 2500),
        ]
        # Place DJ from 0.72 to anchor_pred_s[0] (>=80ms since anchor_pred_s[0] >= 0.80).
        # Keep outer context 一員 non-overlapping even when anchor_pred_s[1] moves outward (> 1.28).
        next_start = max(1.28, anchor_pred_s[1])
        returned = (
            LocalTimedUnit("D", 0.0, 0.16),
            LocalTimedUnit("4", 0.16, 0.72),
            LocalTimedUnit("DJ", 0.72, anchor_pred_s[0]),
            LocalTimedUnit("の", anchor_pred_s[0], anchor_pred_s[1]),
            LocalTimedUnit("一員", next_start, 1.50),
        )

    art = _qwen_artifact(
        tmp_path,
        raw_units=raw,
        effective=eff,
        links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-0/timing-3",), ("span-0/timing-4",)),
        span_text="D4DJの一員",
        duration_samples=128000,
        metadata={"refinement": {"speech_intervals_ms": [[950, 2550]]}},
    )
    rec = recover_artifact(
        art,
        waveform,
        lambda *_: returned,
        policy=RecoveryPolicy(
            context_tokens=1,
            max_anchor_shift_ms=max_shift,
            anchor_tolerance_ms=tol,
        ),
    )
    audit = rec.to_transcript().metadata["recovery"]
    if expected_accept:
        assert audit["summary"]["accepted_raw_units"] == 1
        assert audit["summary"]["revised_anchor_count"] == 1
        rev = audit["revised_anchors"][0]
        assert rev["role"] == side
        assert rev["after_ms"] == [round((1.0 + anchor_pred_s[0]) * 1000), round((1.0 + anchor_pred_s[1]) * 1000)]
    else:
        assert rec.effective_units == art.effective_units
        assert audit["summary"]["accepted_raw_units"] == 0
        assert audit["summary"]["revised_anchor_count"] == 0
        assert audit["groups"][0]["reason"] == expected_reason


def _two_span_edge_artifact(
    tmp_path: Path,
    *,
    span0_units: tuple[RawTiming, ...],
    span1_units: tuple[RawTiming, ...],
    effective: list[TimedUnit],
    links: tuple[tuple[str, ...], ...],
    split_sample: int = 32000,
    total_samples: int = 80000,
    span0_text: str | None = None,
    span1_text: str | None = None,
    metadata: dict | None = None,
    contiguous: bool = True,
) -> AcousticArtifact:
    timeline = AudioTimeline(16000, total_samples)
    audio = AudioSource("source-1", "audio-1", tmp_path / "audio.wav", timeline)
    s0_end = split_sample
    s1_start = split_sample if contiguous else split_sample + 1600
    w0 = AudioWindow("audio-1", SampleRange(0, s0_end), SampleRange(0, s0_end))
    w1 = AudioWindow("audio-1", SampleRange(s1_start, total_samples), SampleRange(s1_start, total_samples))
    t0 = span0_text if span0_text is not None else "".join(u.text for u in span0_units)
    t1 = span1_text if span1_text is not None else "".join(u.text for u in span1_units)
    sp0 = RawSpan("span-0", t0, "Japanese", "model-input", "word", span0_units, window=w0, cut_reason="vad-pause")
    sp1 = RawSpan("span-1", t1, "Japanese", "model-input", "word", span1_units, window=w1, cut_reason="source-end")
    cfg = AppConfig(engine="qwen3-asr")
    cfg.inference.device = "cpu"
    plan = resolve_execution_plan(cfg, tmp_path)
    transcript = Transcript(
        "qwen3-asr-1.7b",
        "Japanese",
        t0 + t1,
        effective,
        metadata if metadata is not None else {"alignment": "qwen"},
    )
    return AcousticArtifact.from_result(audio, transcript, EvidenceBundle((sp0, sp1), links), plan=plan, device="cpu")


def test_edge_anchor_revision_policy_validation_and_default_disabled(tmp_path: Path) -> None:
    assert RecoveryPolicy().edge_anchor_revision is False
    with pytest.raises(ValueError, match="edge_anchor_revision"):
        RecoveryPolicy(edge_anchor_revision=True)
    with pytest.raises(ValueError, match="edge_anchor_revision"):
        RecoveryPolicy(context_tokens=1, max_anchor_shift_ms=0, edge_anchor_revision=True)
    with pytest.raises(ValueError, match="edge_anchor_revision"):
        RecoveryPolicy(context_tokens=1, max_anchor_shift_ms=80, edge_anchor_revision=1)  # type: ignore[arg-type]

    # Default R6 policy (edge_anchor_revision=False) leaves edge groups screened out unchanged.
    waveform = np.zeros(80000, dtype=np.float32)
    art = _two_span_edge_artifact(
        tmp_path,
        span0_units=(
            RawTiming("span-0/timing-0", "な", 1.304, 1.384),
            RawTiming("span-0/timing-1", "ん", 1.384, 1.464),
            RawTiming("span-0/timing-2", "だろう", 1.464, 1.784),
        ),
        span1_units=(
            RawTiming("span-1/timing-0", "一", 0.0, 0.0),
            RawTiming("span-1/timing-1", "つ", 0.0, 0.32),
            RawTiming("span-1/timing-2", "に", 0.32, 0.48),
            RawTiming("span-1/timing-3", "なれ", 0.48, 0.64),
        ),
        effective=[
            TimedUnit("な", 1304, 1384),
            TimedUnit("ん", 1384, 1464),
            TimedUnit("だろう", 1464, 1784),
            TimedUnit("つ", 2000, 2320),
            TimedUnit("に", 2320, 2480),
            TimedUnit("なれ", 2480, 2640),
        ],
        links=(
            ("span-0/timing-0",),
            ("span-0/timing-1",),
            ("span-0/timing-2",),
            ("span-1/timing-1",),
            ("span-1/timing-2",),
            ("span-1/timing-3",),
        ),
        split_sample=32000,
        metadata={"refinement": {"speech_intervals_ms": [[1250, 1950], [2050, 2700]]}},
    )
    rec = recover_artifact(
        art,
        waveform,
        lambda *_: pytest.fail("edge_anchor_revision=False must not align edge groups"),
        policy=RecoveryPolicy(context_tokens=3, max_anchor_shift_ms=480),
    )
    assert rec.effective_units == art.effective_units
    audit = rec.to_transcript().metadata["recovery"]
    assert audit["summary"]["attempted_groups"] == 0
    assert audit["groups"][0]["reason"] == "edge-no-bracket-anchors"


@pytest.mark.parametrize("side", ["head", "tail"])
def test_edge_anchor_revision_head_and_tail_success_with_real_grid_phase(tmp_path: Path, side: str) -> None:
    """Recover owning-core head/tail edge token with strict inward owning anchor revision and exact phase offsets."""
    waveform = np.arange(80000, dtype=np.float32) / 80000.0
    if side == "head":
        # Mirrors MC span-8 (24 mod 80) + span-9 (0 mod 80): split at 2000ms (32000 samples).
        # Window [1304, 2640] has 24ms phase offset relative to span-1; Nagisa retry separates 'な、ん、...'.
        art = _two_span_edge_artifact(
            tmp_path,
            span0_units=(
                RawTiming("span-0/timing-0", "な", 1.304, 1.384),
                RawTiming("span-0/timing-1", "ん", 1.384, 1.464),
                RawTiming("span-0/timing-2", "だろう", 1.464, 1.784),
            ),
            span1_units=(
                RawTiming("span-1/timing-0", "一", 0.0, 0.0),
                RawTiming("span-1/timing-1", "つ", 0.0, 0.32),
                RawTiming("span-1/timing-2", "に", 0.32, 0.48),
                RawTiming("span-1/timing-3", "なれ", 0.48, 0.64),
            ),
            effective=[
                TimedUnit("な", 1304, 1384),
                TimedUnit("ん", 1384, 1464),
                TimedUnit("だろう", 1464, 1784),
                TimedUnit("つ", 2000, 2320),
                TimedUnit("に", 2320, 2480),
                TimedUnit("なれ", 2480, 2640),
            ],
            links=(
                ("span-0/timing-0",),
                ("span-0/timing-1",),
                ("span-0/timing-2",),
                ("span-1/timing-1",),
                ("span-1/timing-2",),
                ("span-1/timing-3",),
            ),
            split_sample=32000,
            metadata={"refinement": {"speech_intervals_ms": [[1250, 1950], [2050, 2700]]}},
        )
        calls: list[tuple[int, str]] = []

        def fake_aligner(local_wave: np.ndarray, sr: int, text: str, lang: str) -> tuple[LocalTimedUnit, ...]:
            assert sr == 16000 and lang == "Japanese"
            calls.append((len(local_wave), text))
            if text == "んだろう一つに":
                # step=1 collapses 'ん' -> proceeds to step=2
                return (
                    LocalTimedUnit("ん", 0.0, 0.0),
                    LocalTimedUnit("だろう", 0.08, 0.40),
                    LocalTimedUnit("一", 0.64, 0.72),
                    LocalTimedUnit("つ", 0.72, 0.88),
                    LocalTimedUnit("に", 0.88, 1.12),
                )
            if text == "なんだろう一つになれ":
                # Nagisa merges な+ん -> なん, triggers separator retry
                return (
                    LocalTimedUnit("なん", 0.0, 0.16),
                    LocalTimedUnit("だろう", 0.16, 0.48),
                    LocalTimedUnit("一", 0.72, 0.80),
                    LocalTimedUnit("つ", 0.80, 0.96),
                    LocalTimedUnit("に", 0.96, 1.20),
                    LocalTimedUnit("なれ", 1.20, 1.36),
                )
            assert text == "な、ん、だろう、一、つ、に、なれ"
            expected_wave = waveform[round(1.304 * 16000) : round(2.640 * 16000)]
            assert np.array_equal(local_wave, expected_wave)
            return (
                LocalTimedUnit("な", 0.0, 0.08),
                LocalTimedUnit("ん", 0.08, 0.16),
                LocalTimedUnit("だろう", 0.16, 0.48),
                LocalTimedUnit("一", 0.72, 0.80),  # [2024, 2104] (on 24 mod 80 grid, NO clamping to 2000!)
                LocalTimedUnit("つ", 0.80, 0.96),  # [2104, 2264] (subinterval, delta [+104, -56])
                LocalTimedUnit("に", 0.96, 1.20),  # [2264, 2504] (drift <= 56ms)
                LocalTimedUnit("なれ", 1.20, 1.28),  # [2504, 2584] (drift <= 56ms)
            )

        rec = recover_artifact(
            art,
            waveform,
            fake_aligner,
            policy=RecoveryPolicy(context_tokens=2, max_anchor_shift_ms=480, edge_anchor_revision=True),
        )
        assert len(calls) == 3
        assert [u.id for u in rec.effective_units] == [
            "unit-0",
            "unit-1",
            "unit-2",
            "recovered:span-1/timing-0",
            "unit-3",
            "unit-4",
            "unit-5",
        ]
        # Exact model-returned times preserved on 24 mod 80 grid without clamping.
        assert rec.effective_units[3].timing == TimedUnit("一", 2024, 2104, None)
        assert rec.effective_units[4].timing == TimedUnit("つ", 2104, 2264, None)
        # All other units byte-identical.
        assert rec.effective_units[0] == art.effective_units[0]
        assert rec.effective_units[1] == art.effective_units[1]
        assert rec.effective_units[2] == art.effective_units[2]
        assert rec.effective_units[5] == art.effective_units[4]
        assert rec.effective_units[6] == art.effective_units[5]
        audit = rec.to_transcript().metadata["recovery"]
        assert audit["summary"]["edge_anchor_accepted_groups"] == 1
        assert audit["summary"]["edge_anchor_accepted_raw_units"] == 1
        assert audit["summary"]["revised_anchor_count"] == 1
        assert audit["revised_anchors"][0]["effective_id"] == "unit-3"
        assert audit["revised_anchors"][0]["before_ms"] == [2000, 2320]
        assert audit["revised_anchors"][0]["after_ms"] == [2104, 2264]
        assert {(i.code, i.target) for i in rec.issues} == {("invalid-interval", "span-1/timing-0")}
    else:
        # Tail mirror: span-0 [0, 2000] (0 mod 80), span-1 [2000, 5000] (24 mod 80 via start 2.024).
        art = _two_span_edge_artifact(
            tmp_path,
            span0_units=(
                RawTiming("span-0/timing-0", "ちょっと", 1.20, 1.44),
                RawTiming("span-0/timing-1", "待っ", 1.44, 1.92),
                RawTiming("span-0/timing-2", "て", 1.92, 1.92),
            ),
            span1_units=(
                RawTiming("span-1/timing-0", "次", 0.24, 0.48),
                RawTiming("span-1/timing-1", "へ", 0.48, 0.64),
            ),
            effective=[
                TimedUnit("ちょっと", 1200, 1440),
                TimedUnit("待っ", 1440, 1920),
                TimedUnit("次", 2240, 2480),
                TimedUnit("へ", 2480, 2640),
            ],
            links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-1/timing-0",), ("span-1/timing-1",)),
            split_sample=32000,
            metadata={"refinement": {"speech_intervals_ms": [[1150, 2000], [2200, 2700]]}},
        )

        def fake_tail_aligner(local_wave: np.ndarray, sr: int, text: str, lang: str) -> tuple[LocalTimedUnit, ...]:
            assert text == "ちょっと待って次へ"
            expected_wave = waveform[round(1.20 * 16000) : round(2.64 * 16000)]
            assert np.array_equal(local_wave, expected_wave)
            return (
                LocalTimedUnit("ちょっと", 0.0, 0.24),
                LocalTimedUnit("待っ", 0.24, 0.56),  # [1440, 1760] (delta [0, -160])
                LocalTimedUnit("て", 0.56, 0.72),  # [1760, 1920] (strictly in span-0 core [0, 2000])
                LocalTimedUnit("次", 1.04, 1.28),
                LocalTimedUnit("へ", 1.28, 1.44),
            )

        rec = recover_artifact(
            art,
            waveform,
            fake_tail_aligner,
            policy=RecoveryPolicy(context_tokens=1, max_anchor_shift_ms=480, edge_anchor_revision=True),
        )
        assert [u.id for u in rec.effective_units] == [
            "unit-0",
            "unit-1",
            "recovered:span-0/timing-2",
            "unit-2",
            "unit-3",
        ]
        assert rec.effective_units[1].timing == TimedUnit("待っ", 1440, 1760, None)
        assert rec.effective_units[2].timing == TimedUnit("て", 1760, 1920, None)
        assert rec.effective_units[3] == art.effective_units[2]
        assert {(i.code, i.target) for i in rec.issues} == {("invalid-interval", "span-0/timing-2")}

    # Portable serialization roundtrip validates cleanly.
    from simpleasr.artifacts import artifact_from_dict

    assert artifact_from_dict(rec.to_dict()) == rec


def test_edge_anchor_revision_rejects_ownership_violations_and_artifact_contract(tmp_path: Path) -> None:
    """Reject cross-core ownership violations, cross-anchor revision, non-contiguous cores, and skipped tokens."""
    waveform = np.zeros(80000, dtype=np.float32)
    art = _two_span_edge_artifact(
        tmp_path,
        span0_units=(
            RawTiming("span-0/timing-0", "た", 1.36, 1.52),
            RawTiming("span-0/timing-1", "です", 1.52, 1.84),
        ),
        span1_units=(
            RawTiming("span-1/timing-0", "一", 0.0, 0.0),
            RawTiming("span-1/timing-1", "つ", 0.0, 0.32),
            RawTiming("span-1/timing-2", "に", 0.32, 0.48),
        ),
        effective=[
            TimedUnit("た", 1360, 1520),
            TimedUnit("です", 1520, 1840),
            TimedUnit("つ", 2000, 2320),
            TimedUnit("に", 2320, 2480),
        ],
        links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-1/timing-1",), ("span-1/timing-2",)),
        split_sample=32000,
        metadata={"refinement": {"speech_intervals_ms": [[1300, 2550]]}},
    )
    policy = RecoveryPolicy(context_tokens=1, max_anchor_shift_ms=480, edge_anchor_revision=True)

    # 1. Recovered token crosses into adjoining span-0 core ([1920, 2080] starts < 2000ms) -> REJECT, no clamping!
    rec_cross_core = recover_artifact(
        art,
        waveform,
        lambda *_: (
            LocalTimedUnit("た", 0.0, 0.16),
            LocalTimedUnit("です", 0.16, 0.48),
            LocalTimedUnit("一", 0.56, 0.72),  # [1920, 2080] -> 1920 < 2000 owning core!
            LocalTimedUnit("つ", 0.72, 0.96),
            LocalTimedUnit("に", 0.96, 1.12),
        ),
        policy=policy,
    )
    assert rec_cross_core.effective_units == art.effective_units
    assert rec_cross_core.to_transcript().metadata["recovery"]["groups"][0]["reason"] == (
        "recovered-token-outside-owning-core"
    )

    # 2. Cross-span anchor shifts > 240ms (trying to revise cross-span anchor instead of owning) -> REJECT!
    rec_cross_rev = recover_artifact(
        art,
        waveform,
        lambda *_: (
            LocalTimedUnit("た", 0.0, 0.16),
            LocalTimedUnit("です", 0.16, 0.24),  # [1520, 1600], -240ms? make it -260ms -> [1520, 1580]
            LocalTimedUnit("一", 0.64, 0.72),
            LocalTimedUnit("つ", 0.72, 0.96),
            LocalTimedUnit("に", 0.96, 1.12),
        ),
        policy=RecoveryPolicy(
            context_tokens=1, max_anchor_shift_ms=480, anchor_tolerance_ms=160, edge_anchor_revision=True
        ),
    )
    assert rec_cross_rev.effective_units == art.effective_units
    assert rec_cross_rev.to_transcript().metadata["recovery"]["groups"][0]["reason"] == (
        "cross-anchor-drift-over-tolerance"
    )

    # 3. AcousticArtifact.with_recovered_units contract guards:
    u0, u1, u2, u3 = art.effective_units
    valid_new = EffectiveUnit("recovered:span-1/timing-0", TimedUnit("一", 2000, 2080), ("span-1/timing-0",), "word")
    valid_rev_own = EffectiveUnit(u2.id, TimedUnit("つ", 2080, 2320), u2.raw_ids, "word")
    # 3a. Default allow_cross_span_edge=False still rejects cross-span bracketing!
    with pytest.raises(ValueError, match="contiguous same-span"):
        art.with_recovered_units(
            (u0, u1, valid_new, valid_rev_own, u3),
            {"ok": True},
            revised_anchor_ids=frozenset({u2.id}),
        )
    # 3b. allow_cross_span_edge=True rejects revising cross-span anchor u1!
    rev_cross = EffectiveUnit(u1.id, TimedUnit("です", 1520, 1760), u1.raw_ids, "word")
    with pytest.raises(ValueError):
        art.with_recovered_units(
            (u0, rev_cross, valid_new, valid_rev_own, u3),
            {"ok": True},
            revised_anchor_ids=frozenset({u1.id, u2.id}),
            allow_cross_span_edge=True,
        )
    # 3c. allow_cross_span_edge=True rejects edge recovered unit outside owning core!
    out_of_core_new = EffectiveUnit(
        "recovered:span-1/timing-0", TimedUnit("一", 1920, 2080), ("span-1/timing-0",), "word"
    )
    with pytest.raises(ValueError, match="outside its owning span|outside its source span"):
        art.with_recovered_units(
            (u0, u1, out_of_core_new, valid_rev_own, u3),
            {"ok": True},
            revised_anchor_ids=frozenset({u2.id}),
            allow_cross_span_edge=True,
        )


@pytest.mark.parametrize(
    "meta, expected_reason",
    [
        (None, "speech-evidence-unavailable"),
        ({"refinement": {"abstained": True, "speech_intervals_ms": [[1300, 2550]]}}, "speech-evidence-unavailable"),
        ({"refinement": {"speech_intervals_ms": "invalid"}}, "speech-evidence-unavailable"),
        ({"refinement": {"speech_intervals_ms": []}}, "speech-absent-in-edge-envelope"),
        ({"refinement": {"speech_intervals_ms": [[1300, 1950]]}}, "speech-absent-in-edge-envelope"),
        ({"refinement": {"speech_intervals_ms": [[1300, 1950], [2160, 2550]]}}, "recovered-token-speech-absent"),
        ({"refinement": {"speech_intervals_ms": [[1300, 2100]]}}, "revised-anchor-speech-absent"),
    ],
)
def test_edge_anchor_revision_requires_valid_speech_regardless_of_optional_flag(
    tmp_path: Path, meta: dict | None, expected_reason: str
) -> None:
    waveform = np.zeros(80000, dtype=np.float32)
    art = _two_span_edge_artifact(
        tmp_path,
        span0_units=(
            RawTiming("span-0/timing-0", "た", 1.36, 1.52),
            RawTiming("span-0/timing-1", "です", 1.52, 1.84),
        ),
        span1_units=(
            RawTiming("span-1/timing-0", "一", 0.0, 0.0),
            RawTiming("span-1/timing-1", "つ", 0.0, 0.32),
            RawTiming("span-1/timing-2", "に", 0.32, 0.48),
        ),
        effective=[
            TimedUnit("た", 1360, 1520),
            TimedUnit("です", 1520, 1840),
            TimedUnit("つ", 2000, 2320),
            TimedUnit("に", 2320, 2480),
        ],
        links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-1/timing-1",), ("span-1/timing-2",)),
        split_sample=32000,
        metadata=meta,
    )

    def aligner(*_args):
        if expected_reason in ("speech-evidence-unavailable", "speech-absent-in-edge-envelope"):
            pytest.fail(f"{expected_reason} must screen out before aligner")
        return (
            LocalTimedUnit("た", 0.0, 0.16),
            LocalTimedUnit("です", 0.16, 0.48),
            LocalTimedUnit("一", 0.64, 0.76),  # [2000, 2120]
            LocalTimedUnit("つ", 0.76, 0.96),  # [2120, 2320]
            LocalTimedUnit("に", 0.96, 1.12),
        )

    rec = recover_artifact(
        art,
        waveform,
        aligner,
        policy=RecoveryPolicy(
            context_tokens=1,
            max_anchor_shift_ms=480,
            require_speech_when_available=False,
            edge_anchor_revision=True,
        ),
    )
    assert rec.effective_units == art.effective_units
    audit = rec.to_transcript().metadata["recovery"]
    assert audit["summary"]["accepted_raw_units"] == 0
    assert audit["groups"][0]["reason"] == expected_reason


def test_edge_anchor_revision_screens_out_multi_token_tail_without_speech_for_all_tokens(tmp_path: Path) -> None:
    """Mirrors MC span-0 tail ('あれ','あれ'): VAD ends at 1998ms, revised anchor leaves <80ms VAD -> impossible."""
    waveform = np.zeros(80000, dtype=np.float32)
    art = _two_span_edge_artifact(
        tmp_path,
        span0_units=(
            RawTiming("span-0/timing-0", "バグ", 1.76, 1.84),
            RawTiming("span-0/timing-1", "ね", 1.84, 2.00),
            RawTiming("span-0/timing-2", "あれ", 2.00, 2.00),
            RawTiming("span-0/timing-3", "あれ", 2.00, 2.00),
        ),
        span1_units=(
            RawTiming("span-1/timing-0", "びっくり", 0.50, 0.74),
            RawTiming("span-1/timing-1", "びっくり", 0.80, 1.04),
        ),
        effective=[
            TimedUnit("バグ", 1760, 1840),
            TimedUnit("ね", 1840, 2000),
            TimedUnit("びっくり", 3500, 3740),
            TimedUnit("びっくり", 3800, 4040),
        ],
        links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-1/timing-0",), ("span-1/timing-1",)),
        split_sample=48000,  # core [0, 3000]
        metadata={"refinement": {"speech_intervals_ms": [[1700, 1998], [3450, 4100]]}},
    )
    rec = recover_artifact(
        art,
        waveform,
        lambda *_: pytest.fail("speech-infeasible multi-token edge group must screen out before aligner"),
        policy=RecoveryPolicy(context_tokens=2, max_anchor_shift_ms=480, edge_anchor_revision=True),
    )
    assert rec.effective_units == art.effective_units
    assert rec.to_transcript().metadata["recovery"]["groups"][0]["reason"] == "speech-absent-in-edge-envelope"


@pytest.mark.parametrize(
    "case, pred_own, pred_omitted, pred_extra, max_shift, tol, expected_accept, expected_reason",
    [
        # Head owning anchor 'つ' orig [2000, 2560] in window [1360, 2720] (local [0.64, 1.20]).
        # Outer endpoint -160ms (>80), inner +80ms (<=80) -> REJECT anchor-shift-over-limit!
        ("outer_over_shift", (0.72, 1.04), (0.64, 0.72), (1.20, 1.36), 80, 240, False, "anchor-shift-over-limit"),
        # Exact boundary: inner +80ms == 80, outer -80ms == 80 -> ACCEPT!
        ("exact_bounds", (0.72, 1.12), (0.64, 0.72), (1.20, 1.36), 80, 240, True, None),
        # Outer endpoint -60ms (> tol=40, <= max_shift=80) -> REJECT outer tolerance!
        (
            "outer_over_tol",
            (0.72, 1.14),
            (0.64, 0.72),
            (1.20, 1.36),
            80,
            40,
            False,
            "anchor-outer-boundary-drift-over-tolerance",
        ),
        # Outward expansion past orig_end (+80ms) -> REJECT (no clipping)!
        ("outward_expand", (0.72, 1.28), (0.64, 0.72), (1.28, 1.36), 480, 240, False, "anchor-revision-out-of-bounds"),
        # Out-of-window last token (+24ms past 2720) -> REJECT, no clamping!
        (
            "out_of_window",
            (0.72, 1.12),
            (0.64, 0.72),
            (1.20, 1.384),
            480,
            240,
            False,
            "invalid-or-out-of-window-interval",
        ),
        # Recovered token < 80ms -> REJECT!
        ("omitted_too_short", (0.70, 1.12), (0.64, 0.70), (1.20, 1.36), 480, 240, False, "recovered-token-too-short"),
        # Revised anchor < 80ms (delta=[+460,-40] <= 480ms, dur=60ms < 80ms) -> REJECT!
        ("revised_too_short", (1.10, 1.16), (0.64, 1.10), (1.20, 1.36), 480, 240, False, "revised-anchor-too-short"),
        # Zero-duration / fabricated time check -> REJECT!
        (
            "zero_duration",
            (0.72, 1.12),
            (0.64, 0.64),
            (1.20, 1.36),
            480,
            240,
            False,
            "invalid-or-out-of-window-interval",
        ),
    ],
)
def test_edge_anchor_revision_bounds_no_clamping_and_no_fabricated_times(
    tmp_path: Path,
    case: str,
    pred_own: tuple[float, float],
    pred_omitted: tuple[float, float],
    pred_extra: tuple[float, float],
    max_shift: int,
    tol: int,
    expected_accept: bool,
    expected_reason: str | None,
) -> None:
    waveform = np.zeros(80000, dtype=np.float32)
    art = _two_span_edge_artifact(
        tmp_path,
        span0_units=(
            RawTiming("span-0/timing-0", "た", 1.36, 1.52),
            RawTiming("span-0/timing-1", "です", 1.52, 1.84),
        ),
        span1_units=(
            RawTiming("span-1/timing-0", "一", 0.0, 0.0),
            RawTiming("span-1/timing-1", "つ", 0.0, 0.56),
            RawTiming("span-1/timing-2", "に", 0.56, 0.72),
        ),
        effective=[
            TimedUnit("た", 1360, 1520),
            TimedUnit("です", 1520, 1840),
            TimedUnit("つ", 2000, 2560),
            TimedUnit("に", 2560, 2720),
        ],
        links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-1/timing-1",), ("span-1/timing-2",)),
        split_sample=32000,
        metadata={"refinement": {"speech_intervals_ms": [[1300, 2800]]}},
    )
    returned = (
        LocalTimedUnit("た", 0.0, 0.16),
        LocalTimedUnit("です", 0.16, 0.48),
        LocalTimedUnit("一", pred_omitted[0], pred_omitted[1]),
        LocalTimedUnit("つ", pred_own[0], pred_own[1]),
        LocalTimedUnit("に", pred_extra[0], pred_extra[1]),
    )
    rec = recover_artifact(
        art,
        waveform,
        lambda *_: returned,
        policy=RecoveryPolicy(
            context_tokens=1,
            max_anchor_shift_ms=max_shift,
            anchor_tolerance_ms=tol,
            edge_anchor_revision=True,
        ),
    )
    audit = rec.to_transcript().metadata["recovery"]
    if expected_accept:
        assert audit["summary"]["edge_anchor_accepted_raw_units"] == 1
        assert audit["summary"]["revised_anchor_count"] == 1
    else:
        assert rec.effective_units == art.effective_units
        assert audit["summary"]["accepted_raw_units"] == 0
        assert audit["groups"][0]["reason"] == expected_reason


def test_edge_anchor_revision_screening_blocks_missing_inward_or_skipped_cross_tokens(tmp_path: Path) -> None:
    """Missing extra inward anchor (radio span-4 tail) and adjacent unprojected token (MC span-7/8) screen out."""
    waveform = np.zeros(80000, dtype=np.float32)
    # 1. Missing extra inward anchor (only 1 owning anchor)
    art_no_inward = _two_span_edge_artifact(
        tmp_path,
        span0_units=(
            RawTiming("span-0/timing-0", "君", 1.20, 1.84),
            RawTiming("span-0/timing-1", "たち", 1.84, 1.84),
        ),
        span1_units=(
            RawTiming("span-1/timing-0", "って", 0.16, 0.32),
            RawTiming("span-1/timing-1", "こう", 0.32, 0.48),
        ),
        effective=[TimedUnit("君", 1200, 1840), TimedUnit("って", 2160, 2320), TimedUnit("こう", 2320, 2480)],
        links=(("span-0/timing-0",), ("span-1/timing-0",), ("span-1/timing-1",)),
        split_sample=32000,
        metadata={"refinement": {"speech_intervals_ms": [[1100, 2600]]}},
    )
    rec1 = recover_artifact(
        art_no_inward,
        waveform,
        lambda *_: pytest.fail("must screen out without extra inward anchor"),
        policy=RecoveryPolicy(context_tokens=2, max_anchor_shift_ms=480, edge_anchor_revision=True),
    )
    assert rec1.to_transcript().metadata["recovery"]["groups"][0]["reason"] == "no-extra-inward-owning-anchor"

    # 2. Adjacent unprojected token on adjoining span blocks cross-core context
    art_skipped = _two_span_edge_artifact(
        tmp_path,
        span0_units=(
            RawTiming("span-0/timing-0", "嬉しい", 1.20, 1.60),
            RawTiming("span-0/timing-1", "です", 1.60, 1.60),
        ),
        span1_units=(
            RawTiming("span-1/timing-0", "ああ", 0.0, 0.0),
            RawTiming("span-1/timing-1", "次", 0.0, 0.32),
            RawTiming("span-1/timing-2", "へ", 0.32, 0.48),
        ),
        effective=[TimedUnit("嬉しい", 1200, 1600), TimedUnit("次", 2000, 2320), TimedUnit("へ", 2320, 2480)],
        links=(("span-0/timing-0",), ("span-1/timing-1",), ("span-1/timing-2",)),
        split_sample=32000,
        metadata={"refinement": {"speech_intervals_ms": [[1100, 2600]]}},
    )
    rec2 = recover_artifact(
        art_skipped,
        waveform,
        lambda *_: pytest.fail("adjacent unprojected tokens must screen out"),
        policy=RecoveryPolicy(context_tokens=2, max_anchor_shift_ms=480, edge_anchor_revision=True),
    )
    reasons = {g["omitted_raw_ids"][0]: g["reason"] for g in rec2.to_transcript().metadata["recovery"]["groups"]}
    assert reasons["span-1/timing-0"] == "no-contiguous-cross-span-anchor"


def test_edge_anchor_revision_protects_prior_r5_r6_and_symmetric_conflict_abstention(tmp_path: Path) -> None:
    """Protect all Phase 1 (R5) & Phase 2 (R6) references/revisions and abstain on Phase 3 self-conflicts."""
    waveform = np.zeros(96000, dtype=np.float32)

    # 1. Phase 1 (R5) recovers between unit-3 ('に') and unit-4 ('なれ') referencing unit-2 ('つ') as context;
    # Phase 3 tries to revise unit-2 -> REJECT!
    art_r5_ctx_conflict = _two_span_edge_artifact(
        tmp_path,
        span0_units=(
            RawTiming("span-0/timing-0", "た", 1.36, 1.52),
            RawTiming("span-0/timing-1", "です", 1.52, 1.84),
        ),
        span1_units=(
            RawTiming("span-1/timing-0", "一", 0.0, 0.0),  # Phase 3 edge (wants to revise 'つ' unit-2)
            RawTiming("span-1/timing-1", "つ", 0.0, 0.32),  # unit-2 (used as R5 left context!)
            RawTiming("span-1/timing-2", "に", 0.32, 0.48),  # unit-3
            RawTiming("span-1/timing-3", "も", 0.72, 0.72),  # Phase 1 R5 gap [2480, 2880]
            RawTiming("span-1/timing-4", "なれ", 0.88, 1.12),  # unit-4
            RawTiming("span-1/timing-5", "て", 1.12, 1.28),  # unit-5
        ),
        effective=[
            TimedUnit("た", 1360, 1520),
            TimedUnit("です", 1520, 1840),
            TimedUnit("つ", 2000, 2320),
            TimedUnit("に", 2320, 2480),
            TimedUnit("なれ", 2880, 3120),
            TimedUnit("て", 3120, 3280),
        ],
        links=(
            ("span-0/timing-0",),
            ("span-0/timing-1",),
            ("span-1/timing-1",),
            ("span-1/timing-2",),
            ("span-1/timing-4",),
            ("span-1/timing-5",),
        ),
        split_sample=32000,
        total_samples=96000,
        metadata={"refinement": {"speech_intervals_ms": [[1300, 3400]]}},
    )

    def aligner_r5_conflict(_w, _sr, text: str, _lang: str):
        if text == "にもなれ":
            # Force R5 context retry k=1 so 'つ' (unit-2) becomes a referenced R5 anchor!
            return (
                LocalTimedUnit("に", 0.0, 0.16),
                LocalTimedUnit("も", 0.24, 0.24),
                LocalTimedUnit("なれ", 0.40, 0.64),
            )
        if text == "つにもなれて":
            return (
                LocalTimedUnit("つ", 0.0, 0.32),
                LocalTimedUnit("に", 0.32, 0.48),
                LocalTimedUnit("も", 0.64, 0.80),
                LocalTimedUnit("なれ", 0.88, 1.12),
                LocalTimedUnit("て", 1.12, 1.28),
            )
        assert text == "たです一つに"
        return (
            LocalTimedUnit("た", 0.0, 0.16),
            LocalTimedUnit("です", 0.16, 0.48),
            LocalTimedUnit("一", 0.64, 0.72),
            LocalTimedUnit("つ", 0.72, 0.96),
            LocalTimedUnit("に", 0.96, 1.12),
        )

    rec_p = recover_artifact(
        art_r5_ctx_conflict,
        waveform,
        aligner_r5_conflict,
        policy=RecoveryPolicy(context_tokens=1, max_anchor_shift_ms=480, edge_anchor_revision=True),
    )
    assert [u.id for u in rec_p.effective_units if u.id.startswith("recovered:")] == ["recovered:span-1/timing-3"]
    assert next(u for u in rec_p.effective_units if u.id == "unit-2").timing == TimedUnit("つ", 2000, 2320)
    audit_p = rec_p.to_transcript().metadata["recovery"]
    assert audit_p["summary"]["edge_anchor_conflict_rejected_groups"] == 1
    edge_g = next(g for g in audit_p["groups"] if g["omitted_raw_ids"] == ["span-1/timing-0"])
    assert edge_g["reason"] == "anchor-conflict-with-prior-recovery"
    assert edge_g["conflict_anchor_effective_ids"] == ["unit-2"]

    # 2. Symmetric abstention between two Phase 3 edge groups on opposite ends of a 2-anchor middle span!
    # span-0 ends with [た, です]; span-1 = [一(0), つ, に, て(0)]; span-2 starts with [次, へ].
    # Edge 1 (span-1 head) revises 'つ' and references 'に'; Edge 2 (span-1 tail) revises 'に' and references 'つ'!
    timeline = AudioTimeline(16000, 96000)
    audio = AudioSource("source-1", "audio-1", tmp_path / "audio.wav", timeline)
    sp0 = RawSpan(
        "span-0",
        "たです",
        "Japanese",
        "model-input",
        "word",
        (RawTiming("span-0/timing-0", "た", 1.36, 1.52), RawTiming("span-0/timing-1", "です", 1.52, 1.84)),
        window=AudioWindow("audio-1", SampleRange(0, 32000), SampleRange(0, 32000)),
        cut_reason="vad-pause",
    )
    sp1 = RawSpan(
        "span-1",
        "一つにて",
        "Japanese",
        "model-input",
        "word",
        (
            RawTiming("span-1/timing-0", "一", 0.0, 0.0),
            RawTiming("span-1/timing-1", "つ", 0.0, 0.40),
            RawTiming("span-1/timing-2", "に", 0.40, 0.80),
            RawTiming("span-1/timing-3", "て", 0.80, 0.80),
        ),
        window=AudioWindow("audio-1", SampleRange(32000, 48000), SampleRange(32000, 48000)),
        cut_reason="vad-pause",
    )
    sp2 = RawSpan(
        "span-2",
        "次へ",
        "Japanese",
        "model-input",
        "word",
        (RawTiming("span-2/timing-0", "次", 0.16, 0.40), RawTiming("span-2/timing-1", "へ", 0.40, 0.64)),
        window=AudioWindow("audio-1", SampleRange(48000, 96000), SampleRange(48000, 96000)),
        cut_reason="source-end",
    )
    cfg = AppConfig(engine="qwen3-asr")
    cfg.inference.device = "cpu"
    plan = resolve_execution_plan(cfg, tmp_path)
    art_sym = AcousticArtifact.from_result(
        audio,
        Transcript(
            "qwen3-asr-1.7b",
            "Japanese",
            "たです一つにて次へ",
            [
                TimedUnit("た", 1360, 1520),
                TimedUnit("です", 1520, 1840),
                TimedUnit("つ", 2000, 2400),
                TimedUnit("に", 2400, 2800),
                TimedUnit("次", 3160, 3400),
                TimedUnit("へ", 3400, 3640),
            ],
            {"refinement": {"speech_intervals_ms": [[1300, 3700]]}},
        ),
        EvidenceBundle(
            (sp0, sp1, sp2),
            (
                ("span-0/timing-0",),
                ("span-0/timing-1",),
                ("span-1/timing-1",),
                ("span-1/timing-2",),
                ("span-2/timing-0",),
                ("span-2/timing-1",),
            ),
        ),
        plan=plan,
        device="cpu",
    )

    def aligner_sym(_w, _sr, text: str, _lang: str):
        if text == "たです一つに":
            # Revises 'つ' [2000,2400] -> [2160,2400], references 'に'
            return (
                LocalTimedUnit("た", 0.0, 0.16),
                LocalTimedUnit("です", 0.16, 0.48),
                LocalTimedUnit("一", 0.64, 0.80),
                LocalTimedUnit("つ", 0.80, 1.04),
                LocalTimedUnit("に", 1.04, 1.44),
            )
        assert text == "つにて次へ"
        # Revises 'に' [2400,2800] -> [2400,2640], references 'つ'
        return (
            LocalTimedUnit("つ", 0.0, 0.40),
            LocalTimedUnit("に", 0.40, 0.64),
            LocalTimedUnit("て", 0.64, 0.80),
            LocalTimedUnit("次", 1.16, 1.40),
            LocalTimedUnit("へ", 1.40, 1.64),
        )

    rec_sym = recover_artifact(
        art_sym,
        waveform,
        aligner_sym,
        policy=RecoveryPolicy(context_tokens=1, max_anchor_shift_ms=480, edge_anchor_revision=True),
    )
    assert rec_sym.effective_units == art_sym.effective_units
    audit_sym = rec_sym.to_transcript().metadata["recovery"]
    assert audit_sym["summary"]["accepted_raw_units"] == 0
    assert audit_sym["summary"]["edge_anchor_conflict_rejected_groups"] == 2
    assert all(g["reason"] == "conflicting-edge-anchor-revision" for g in audit_sym["groups"])


def test_cli_recover_artifact_edge_anchor_revision_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parser = cli.build_parser()
    parsed_default = parser.parse_args(
        [
            "recover-artifact",
            "in.acoustic.json",
            "--media",
            "in.wav",
            "--acoustic-json",
            "out.acoustic.json",
            "-o",
            "out.ass",
        ]
    )
    assert parsed_default.edge_anchor_revision is False

    parsed_enabled = parser.parse_args(
        [
            "recover-artifact",
            "in.acoustic.json",
            "--media",
            "in.wav",
            "--acoustic-json",
            "out.acoustic.json",
            "-o",
            "out.ass",
            "--context-tokens",
            "3",
            "--max-anchor-shift-ms",
            "480",
            "--edge-anchor-revision",
        ]
    )
    assert parsed_enabled.edge_anchor_revision is True

    # Verify cli.run forwards edge_anchor_revision=True to replay_recovery.
    captured: dict[str, object] = {}

    def fake_replay_recovery(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return 1, {"accepted_raw_units": 1, "accepted_groups": 1, "attempted_groups": 1, "revised_anchor_count": 1}

    monkeypatch.setattr("simpleasr.pipeline.replay_recovery", fake_replay_recovery)
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text("{}", encoding="utf-8")
    parsed_run = parser.parse_args(
        [
            "recover-artifact",
            str(tmp_path / "in.acoustic.json"),
            "--media",
            str(tmp_path / "in.wav"),
            "--acoustic-json",
            str(tmp_path / "out.acoustic.json"),
            "-o",
            str(tmp_path / "out.ass"),
            "-c",
            str(cfg_path),
            "--context-tokens",
            "3",
            "--max-anchor-shift-ms",
            "480",
            "--edge-anchor-revision",
        ]
    )
    assert cli.run(parsed_run) == 0
    assert captured["kwargs"]["edge_anchor_revision"] is True


def test_edge_anchor_revision_tail_both_endpoint_bounds_and_r6_revised_reference_conflict(tmp_path: Path) -> None:
    """Verify tail-side both-endpoint bounds and rejection when an edge group references a Phase 2 revised anchor."""
    waveform = np.zeros(96000, dtype=np.float32)
    # 1. Tail both-endpoint bounds: '待っ' orig [1440, 2000] in window [1200, 2640] (local [0.24, 0.80]).
    art_tail = _two_span_edge_artifact(
        tmp_path,
        span0_units=(
            RawTiming("span-0/timing-0", "ちょっと", 1.20, 1.44),
            RawTiming("span-0/timing-1", "待っ", 1.44, 2.00),
            RawTiming("span-0/timing-2", "て", 2.00, 2.00),
        ),
        span1_units=(
            RawTiming("span-1/timing-0", "次", 0.24, 0.48),
            RawTiming("span-1/timing-1", "へ", 0.48, 0.64),
        ),
        effective=[
            TimedUnit("ちょっと", 1200, 1440),
            TimedUnit("待っ", 1440, 2000),
            TimedUnit("次", 2240, 2480),
            TimedUnit("へ", 2480, 2640),
        ],
        links=(("span-0/timing-0",), ("span-0/timing-1",), ("span-1/timing-0",), ("span-1/timing-1",)),
        split_sample=32000,
        total_samples=96000,
        metadata={"refinement": {"speech_intervals_ms": [[1150, 2700]]}},
    )
    # Outer +160ms (>80), inner -80ms (<=80) -> REJECT anchor-shift-over-limit!
    rec_bad_outer = recover_artifact(
        art_tail,
        waveform,
        lambda *_: (
            LocalTimedUnit("ちょっと", 0.0, 0.24),
            LocalTimedUnit("待っ", 0.40, 0.72),
            LocalTimedUnit("て", 0.72, 0.80),
            LocalTimedUnit("次", 1.04, 1.28),
            LocalTimedUnit("へ", 1.28, 1.44),
        ),
        policy=RecoveryPolicy(
            context_tokens=1, max_anchor_shift_ms=80, anchor_tolerance_ms=240, edge_anchor_revision=True
        ),
    )
    assert rec_bad_outer.effective_units == art_tail.effective_units
    assert rec_bad_outer.to_transcript().metadata["recovery"]["groups"][0]["reason"] == "anchor-shift-over-limit"

    # Outer +80ms == 80, inner -80ms == 80 -> ACCEPT!
    rec_ok = recover_artifact(
        art_tail,
        waveform,
        lambda *_: (
            LocalTimedUnit("ちょっと", 0.0, 0.24),
            LocalTimedUnit("待っ", 0.32, 0.72),
            LocalTimedUnit("て", 0.72, 0.80),
            LocalTimedUnit("次", 1.04, 1.28),
            LocalTimedUnit("へ", 1.28, 1.44),
        ),
        policy=RecoveryPolicy(
            context_tokens=1, max_anchor_shift_ms=80, anchor_tolerance_ms=240, edge_anchor_revision=True
        ),
    )
    assert [u.id for u in rec_ok.effective_units if u.id.startswith("recovered:")] == ["recovered:span-0/timing-2"]
    assert rec_ok.effective_units[1].timing == TimedUnit("待っ", 1520, 1920, None)

    # 2. Edge group referencing a Phase 2 (R6) revised anchor must abstain (anchor-conflict-with-prior-recovery).
    art_r6_conflict = _two_span_edge_artifact(
        tmp_path,
        span0_units=(
            RawTiming("span-0/timing-0", "D", 0.60, 0.80),
            RawTiming("span-0/timing-1", "4", 0.80, 1.36),  # unit-1: revised by Phase 2!
            RawTiming("span-0/timing-2", "DJ", 1.36, 1.36),  # Phase 2 anchor-gap
            RawTiming("span-0/timing-3", "の", 1.36, 1.52),  # unit-2: referenced by Phase 2 AND Phase 3 cross!
            RawTiming("span-0/timing-4", "一員", 1.52, 1.84),  # unit-3: Phase 3 cross imm
        ),
        span1_units=(
            RawTiming("span-1/timing-0", "一", 0.0, 0.0),  # Phase 3 edge
            RawTiming("span-1/timing-1", "つ", 0.0, 0.32),  # unit-4: owning imm
            RawTiming("span-1/timing-2", "に", 0.32, 0.48),  # unit-5: owning extra
        ),
        effective=[
            TimedUnit("D", 600, 800),
            TimedUnit("4", 800, 1360),
            TimedUnit("の", 1360, 1520),
            TimedUnit("一員", 1520, 1840),
            TimedUnit("つ", 2000, 2320),
            TimedUnit("に", 2320, 2480),
        ],
        links=(
            ("span-0/timing-0",),
            ("span-0/timing-1",),
            ("span-0/timing-3",),
            ("span-0/timing-4",),
            ("span-1/timing-1",),
            ("span-1/timing-2",),
        ),
        split_sample=32000,
        total_samples=96000,
        metadata={"refinement": {"speech_intervals_ms": [[550, 2550]]}},
    )

    # Wait: let Phase 2 revise unit-2 ('の') [1360, 1520] -> [1440, 1520] while Phase 3 uses 'の' as cross ctx!
    def r6_edge_aligner(_w, _sr, text: str, _lang: str):
        if text == "D 4 DJの一員":
            # Phase 2 revises 'の' [1360, 1520] -> [1440, 1520] (right anchor of DJ)
            return (
                LocalTimedUnit("D", 0.0, 0.20),
                LocalTimedUnit("4", 0.20, 0.76),
                LocalTimedUnit("DJ", 0.76, 0.84),
                LocalTimedUnit("の", 0.84, 0.92),
                LocalTimedUnit("一員", 0.92, 1.24),
            )
        assert text == "の一員一つに"
        return (
            LocalTimedUnit("の", 0.0, 0.16),
            LocalTimedUnit("一員", 0.16, 0.48),
            LocalTimedUnit("一", 0.64, 0.72),
            LocalTimedUnit("つ", 0.72, 0.96),
            LocalTimedUnit("に", 0.96, 1.12),
        )

    rec_r6c = recover_artifact(
        art_r6_conflict,
        waveform,
        r6_edge_aligner,
        policy=RecoveryPolicy(context_tokens=1, max_anchor_shift_ms=480, edge_anchor_revision=True),
    )
    assert [u.id for u in rec_r6c.effective_units if u.id.startswith("recovered:")] == ["recovered:span-0/timing-2"]
    assert next(u for u in rec_r6c.effective_units if u.id == "unit-2").timing == TimedUnit("の", 1440, 1520, None)
    assert next(u for u in rec_r6c.effective_units if u.id == "unit-4").timing == TimedUnit("つ", 2000, 2320, None)
    edge_rec = next(
        g for g in rec_r6c.to_transcript().metadata["recovery"]["groups"] if g["omitted_raw_ids"] == ["span-1/timing-0"]
    )
    assert edge_rec["reason"] == "anchor-conflict-with-prior-recovery"
    assert edge_rec["conflict_anchor_effective_ids"] == ["unit-2"]
