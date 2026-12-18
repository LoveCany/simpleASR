from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest

from simpleasr import pipeline
from simpleasr.adapters import create_adapter, create_adapter_for_plan
from simpleasr.config import ENGINE_NAMES, AppConfig
from simpleasr.download import ENDPOINT, REPOSITORIES, download_models
from simpleasr.engines import ENGINE_REGISTRY, MODEL_SPECS
from simpleasr.execution import resolve_execution_plan


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_plan_preserves_routes_and_required_models(engine, tmp_path) -> None:
    config = AppConfig(engine=engine)
    plan = resolve_execution_plan(config, tmp_path)
    assert plan.capability is ENGINE_REGISTRY[engine]
    assert plan.requested_device == "auto"
    assert tuple(model.name for model in plan.models) == plan.capability.models
    for model in plan.models:
        assert model.path == tmp_path / "models" / MODEL_SPECS[model.name].directory
    if engine == "qwen3-asr":
        assert plan.stages == ("chunk-plan", "recognition", "alignment", "assembly")
        assert plan.chunking == "legacy-low-energy"
        assert plan.language == "Japanese"
        assert not plan.native_vad_enabled
        assert plan.staged_gpu
        assert plan.capability.max_window_s == 180
        assert plan.capability.external_alignment
        assert plan.capability.timing_coordinates == "model-input"
        assert plan.precision_for("cpu") == "float32"
        assert plan.precision_for("cuda:0") == "bfloat16"
        assert "vad" in plan.inactive_options
    else:
        assert plan.stages == ("native-recognition-timing", "assembly")
        assert plan.chunking == "native"
        assert plan.language == "ja"
        assert plan.native_vad_enabled
        assert not plan.staged_gpu
        assert plan.capability.max_window_s is None
        assert plan.capability.native_timing == "word"
        assert plan.capability.timing_coordinates == "normalized-audio"
        assert plan.precision_for("cpu") == "int8"
        assert plan.precision_for("cuda:0") == "float16"
        assert "alignment" in plan.inactive_options
    assert not plan.ignored_options
    assert not plan.capability.speaker_turns
    with pytest.raises(ValueError, match="unresolved"):
        plan.precision_for("auto")


def test_plan_is_snapshot_and_uses_config_relative_model_paths(tmp_path) -> None:
    config = AppConfig(engine="qwen3-asr")
    config.models.qwen3_asr = "custom/asr"
    config.models.qwen3_aligner = str(tmp_path / "absolute")
    config.inference.context = "names"
    config.alignment.max_window_s = 90
    plan = resolve_execution_plan(config, tmp_path)
    config.models.qwen3_asr = "changed"
    config.inference.context = "changed"
    config.alignment.max_window_s = 60
    snapshot = plan.config
    snapshot.inference.context = "also changed"
    assert plan.model("qwen3-asr").path == tmp_path / "custom" / "asr"
    assert plan.model("qwen3-aligner").path == tmp_path / "absolute"
    assert plan.config.inference.context == "names"
    assert plan.config.alignment.max_window_s == 90
    with pytest.raises(ValueError, match="not in"):
        plan.model("faster-whisper-v2")


@pytest.mark.parametrize(
    "engine, section, key, value, message",
    [
        ("qwen3-asr", "alignment", "enabled", False, "alignment.enabled"),
        ("qwen3-asr", "alignment", "max_window_s", 176, "must not exceed"),
        ("qwen3-asr", "alignment", "max_window_s", float("nan"), "max_window_s"),
        ("qwen3-asr", "alignment", "boundary_search_s", -1, "boundary_search_s"),
        ("qwen3-asr", "alignment", "energy_window_ms", 0, "energy_window_ms"),
        ("qwen3-asr", "qwen", "max_new_tokens", True, "max_new_tokens"),
        ("qwen3-asr", "qwen", "max_inference_batch_size", 1.5, "max_inference_batch_size"),
        ("qwen3-asr", "qwen", "staged_gpu", "false", "staged_gpu"),
        ("qwen3-asr", "inference", "precision", "int8", "precision"),
        ("qwen3-asr", "inference", "language", "Thai", "ForcedAligner"),
        ("qwen3-asr", "inference", "language", None, "explicit"),
        ("faster-whisper-v2", "inference", "language", "yue", "language"),
        ("faster-whisper-v3", "inference", "language", "unknown", "language"),
        ("faster-whisper-v3", "inference", "device", "cuda:-1", "device"),
        ("faster-whisper-v3", "inference", "device", "mps", "device"),
        ("faster-whisper-v3", "inference", "beam_size", False, "beam_size"),
        ("faster-whisper-v3", "inference", "context", [], "context"),
        ("faster-whisper-v3", "inference", "condition_on_previous_text", "false", "condition_on_previous_text"),
        ("faster-whisper-v3", "vad", "threshold", 1.1, "threshold"),
        ("faster-whisper-v3", "vad", "min_speech_ms", -1, "min_speech_ms"),
        ("faster-whisper-v3", "vad", "enabled", 1, "vad.enabled"),
        ("faster-whisper-v3", "whisper", "repetition_penalty", 0, "repetition_penalty"),
        ("faster-whisper-v3", "models", "faster_whisper_v3", "", "models.faster_whisper_v3"),
    ],
)
def test_invalid_plan_rejected_before_model_loading(
    engine, section, key, value, message, tmp_path, monkeypatch
) -> None:
    config = AppConfig(engine=engine)
    setattr(getattr(config, section), key, value)

    def unexpected(*args, **kwargs):
        pytest.fail("invalid config reached a model or media loader")

    monkeypatch.setattr(pipeline, "create_adapter_for_plan", unexpected)
    monkeypatch.setattr(pipeline, "open_media", unexpected)
    with pytest.raises(ValueError, match=message):
        pipeline.transcribe_to_ass(tmp_path / "missing", tmp_path / "out.ass", config, tmp_path)
    assert not (tmp_path / "out.ass").exists()


def test_inactive_overrides_are_reported_but_do_not_change_route(tmp_path, monkeypatch, caplog) -> None:
    import simpleasr.adapters.qwen as qwen

    config = AppConfig(engine="qwen3-asr")
    config.vad.threshold = 0.35
    config.inference.beam_size = 9
    config.whisper.repetition_penalty = 1.2
    plan = resolve_execution_plan(config, tmp_path)
    assert set(plan.ignored_options) == {"vad.threshold", "inference.beam_size", "whisper.repetition_penalty"}
    fake = object()
    monkeypatch.setattr(qwen, "Qwen3ASRAdapter", lambda *args, **kwargs: fake)
    assert create_adapter_for_plan(plan) is fake
    for option in plan.ignored_options:
        assert option in caplog.text
    config.engine = "faster-whisper-v3"
    config.alignment.enabled = False
    config.qwen.staged_gpu = False
    config.vad.enabled = False
    config.inference.max_segment_s = 15
    plan = resolve_execution_plan(config, tmp_path)
    assert set(plan.ignored_options) == {
        "alignment.enabled",
        "qwen.staged_gpu",
        "vad.threshold",
        "inference.max_segment_s",
    }
    assert not plan.native_vad_enabled
    assert not plan.staged_gpu


def test_legacy_optional_whisper_settings_and_qwen_cpu_precision(tmp_path) -> None:
    config = AppConfig()
    config.inference.language = None
    config.whisper.hallucination_silence_s = None
    assert resolve_execution_plan(config, tmp_path).language is None
    config.engine = "qwen3-asr"
    config.inference.language = "ja"
    config.inference.precision = "float16"
    config.inference.device = "cpu"
    plan = resolve_execution_plan(config, tmp_path)
    assert plan.cpu_precision == "float32"
    assert plan.cuda_precision == "float16"
    assert any("CPU uses float32" in item for item in plan.ignored_options)


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_factory_dispatches_only_selected_adapter(engine, tmp_path, monkeypatch) -> None:
    from simpleasr.adapters import qwen, whisper

    config = AppConfig(engine=engine)
    calls = []
    monkeypatch.setattr(qwen, "Qwen3ASRAdapter", lambda plan, **kwargs: calls.append(plan) or "qwen")
    monkeypatch.setattr(whisper, "FasterWhisperAdapter", lambda version, plan: calls.append(plan) or version)
    expected = "qwen" if engine == "qwen3-asr" else engine[-2:]
    assert create_adapter(config, tmp_path) == expected
    assert len(calls) == 1
    assert calls[0].capability.name == engine


def test_planning_and_cli_import_never_load_heavy_backends(tmp_path) -> None:
    code = """
import sys
from pathlib import Path
class Block:
    def find_spec(self, fullname, path=None, target=None):
        blocked = {
            "torch", "faster_whisper", "qwen_asr", "ctranslate2",
            "numpy", "transformers", "huggingface_hub",
        }
        if fullname.split(".")[0] in blocked:
            raise AssertionError("Unexpected import: " + fullname)
sys.meta_path.insert(0, Block())
from simpleasr.cli import build_parser
from simpleasr.config import AppConfig, ENGINE_NAMES
from simpleasr.execution import resolve_execution_plan
from simpleasr.adapters import create_adapter
for engine in ENGINE_NAMES:
    args = build_parser().parse_args(["transcribe", "audio.wav", "--engine", engine])
    resolve_execution_plan(AppConfig(engine=args.engine), Path("."))
assert "simpleasr.adapters.qwen" not in sys.modules
assert "simpleasr.adapters.whisper" not in sys.modules
bad = AppConfig(engine="qwen3-asr")
bad.alignment.enabled = False
try:
    create_adapter(bad, Path("."))
except ValueError:
    pass
else:
    raise AssertionError("invalid config accepted")
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("selection", (*REPOSITORIES, "all"))
def test_download_inventory_stays_consistent_with_plan(selection, tmp_path, monkeypatch) -> None:
    calls = []
    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=lambda **kw: calls.append(kw))
    )
    result = download_models(tmp_path, selection, "test-revision")
    expected = (
        tuple(REPOSITORIES)
        if selection == "all"
        else (ENGINE_REGISTRY[selection].models if selection in ENGINE_REGISTRY else (selection,))
    )
    assert result == [tmp_path / MODEL_SPECS[name].directory for name in expected]
    assert [call["repo_id"] for call in calls] == [MODEL_SPECS[name].repository for name in expected]
    assert all(call["endpoint"] == ENDPOINT == "https://huggingface.co" for call in calls)
    assert all(call["revision"] == "test-revision" for call in calls)


@pytest.mark.parametrize(
    "device, precision, expected, aligner_device",
    [
        ("cpu", "auto", "float32", "cpu"),
        ("cuda:2", "auto", "bfloat16", "cpu"),
        ("cuda:1", "float16", "float16", "cpu"),
    ],
)
def test_qwen_factory_consumes_validated_plan_and_preserves_model_options(
    tmp_path, monkeypatch, device, precision, expected, aligner_device
) -> None:
    config = AppConfig(engine="qwen3-asr")
    config.inference.device = device
    config.inference.precision = precision
    config.qwen.max_new_tokens = 333
    config.qwen.max_inference_batch_size = 2
    config.models.qwen3_asr = "local/asr"
    config.models.qwen3_aligner = "local/align"
    plan = resolve_execution_plan(config, tmp_path)
    for model in plan.models:
        model.path.mkdir(parents=True)
        (model.path / "fake").write_bytes(b"x")
    config.qwen.max_new_tokens = 999
    config.models.qwen3_asr = "other"
    calls = []
    dtype = SimpleNamespace(float32="float32", float16="float16", bfloat16="bfloat16")

    def load(*args, **kwargs):
        calls.append((args, kwargs))
        return object()

    monkeypatch.setitem(sys.modules, "torch", dtype)
    monkeypatch.setitem(sys.modules, "qwen_asr", SimpleNamespace(Qwen3ASRModel=SimpleNamespace(from_pretrained=load)))
    utils = SimpleNamespace(
        MAX_FORCE_ALIGN_INPUT_SECONDS=180, SAMPLE_RATE=16000, normalize_audios=None, split_audio_into_chunks=None
    )
    monkeypatch.setitem(sys.modules, "qwen_asr.inference.utils", utils)
    adapter = create_adapter_for_plan(plan)
    assert adapter.plan is plan
    assert adapter.language == "Japanese"
    assert calls == [
        (
            (str(tmp_path / "local" / "asr"),),
            {
                "dtype": expected,
                "device_map": device,
                "max_inference_batch_size": 2,
                "max_new_tokens": 333,
                "forced_aligner": str(tmp_path / "local" / "align"),
                "forced_aligner_kwargs": {"dtype": expected, "device_map": aligner_device},
                "local_files_only": True,
            },
        )
    ]
    # A changed installed runtime may have a stricter limit than our static catalog.
    utils.MAX_FORCE_ALIGN_INPUT_SECONDS = 120
    with pytest.raises(ValueError, match="must not exceed"):
        create_adapter_for_plan(plan)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "device, precision, runtime, index, compute",
    [
        ("cpu", "auto", "cpu", 0, "int8"),
        ("cuda:3", "auto", "cuda", 3, "float16"),
        ("cuda", "int8_float16", "cuda", 0, "int8_float16"),
    ],
)
def test_whisper_factory_consumes_validated_precision_and_path(
    tmp_path, monkeypatch, device, precision, runtime, index, compute
):
    from simpleasr.adapters import whisper

    config = AppConfig(engine="faster-whisper-v2")
    config.inference.device = device
    config.inference.precision = precision
    config.models.faster_whisper_v2 = "custom"
    plan = resolve_execution_plan(config, tmp_path)
    path = plan.models[0].path
    path.mkdir()
    (path / "fake").write_bytes(b"x")
    calls = []
    monkeypatch.setitem(
        sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=lambda *a, **kw: calls.append((a, kw)))
    )
    monkeypatch.setattr(whisper, "configure_cuda_dlls", lambda: [])
    adapter = create_adapter_for_plan(plan)
    assert adapter.plan is plan
    assert calls == [
        (
            (str(path),),
            {
                "device": runtime,
                "device_index": index,
                "compute_type": compute,
                "local_files_only": True,
            },
        )
    ]
