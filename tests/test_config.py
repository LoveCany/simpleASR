import json
from pathlib import Path

import pytest

from simpleasr.config import AppConfig, load_config, resolve_path


def test_legacy_partial_config_retains_defaults_and_relative_paths(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"engine": "qwen3-asr", "models": {"qwen3_asr": "weights/asr"}, "vad": {"threshold": 0.35}}),
        encoding="utf-8",
    )
    config, base = load_config(path)
    assert config.engine == "qwen3-asr"
    assert config.inference == AppConfig().inference
    assert config.alignment == AppConfig().alignment
    assert config.vad.threshold == 0.35
    assert config.vad.speech_pad_ms == 300
    assert resolve_path(config.models.qwen3_asr, base) == tmp_path / "weights" / "asr"
    absolute = tmp_path / "other"
    assert resolve_path(str(absolute), base / "subdir") == absolute


@pytest.mark.parametrize(
    "raw, message",
    [
        ({"invalid": {}}, "retired configuration schema"),
        ({"vad": {"invalid": 3}}, "unknown vad keys"),
        ({"inference": []}, "must be a JSON object"),
        ({"engine": "unknown"}, "engine must be one of"),
        ({"qwen": {"max_new_tokens": 0}}, "at least 1"),
        ({"qwen": {"max_inference_batch_size": 0}}, "at least 1"),
        ({"qwen": {"staged_gpu": "true"}}, "true or false"),
    ],
)
def test_legacy_config_validation_contract(tmp_path: Path, raw, message) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path)
