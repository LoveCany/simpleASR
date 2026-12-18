import numpy as np

from simpleasr.chunking import plan_legacy_chunks
from simpleasr.staged import LocalTimedUnit, assemble_legacy, run_staged
from simpleasr.timeline import AudioTimeline


def test_staged_execution_retains_raw_evidence_and_projects_legacy_output() -> None:
    wave = np.ones(32000, dtype=np.float32)
    plan = plan_legacy_chunks(
        "source", AudioTimeline(16000, len(wave)), wave, [(wave[:16000], 0), (wave[16000:], 1)], 180
    )
    events = []

    def recognize(chunk):
        events.append("recognition")
        return ("word", "Japanese") if chunk is plan.chunks[0] else ("", "Japanese")

    def align(span):
        assert span.chunk is plan.chunks[0]
        assert span.text == "word"
        events.append("alignment")
        return (LocalTimedUnit("word", 0.1, 0.9), LocalTimedUnit("unresolved", 0.9, 0.9))

    results = run_staged(
        plan,
        activate_recognition=lambda: events.append("activate-asr"),
        recognize=recognize,
        activate_alignment=lambda: events.append("activate-aligner"),
        align=align,
        after_chunk=lambda: None,
        stage_prefix="test",
    )
    assert events == ["activate-asr", "recognition", "recognition", "activate-aligner", "alignment"]
    assert results[0].units[-1] == LocalTimedUnit("unresolved", 0.9, 0.9)
    assert results[1].recognized.chunk is plan.chunks[1]
    assert results[1].units == ()
    text, language, units = assemble_legacy(results)
    assert text == "word"
    assert language == "Japanese"
    assert [(unit.text, unit.start_ms, unit.end_ms) for unit in units] == [("word", 100, 900)]
