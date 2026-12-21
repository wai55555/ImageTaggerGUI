"""Tests for the Mexes PixAI Tagger v1.0 FP16 option."""
from __future__ import annotations

import json
from pathlib import Path

from tagger_engine import core as engine_core
from tagger_engine.registry import discover_models

import app_settings
import constants

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
CURRENT_ID = "pixai-tagger-v1.0"
MEXES_ID = "pixai-tagger-v1.0-mexes-fp16"


def _config(model_id: str) -> dict:
    return json.loads(
        (MODELS / model_id / "model_config.json").read_text(encoding="utf-8"))


def test_mexes_option_config_and_batch_cap():
    cfg = _config(MEXES_ID)
    current = _config(CURRENT_ID)
    assert cfg["model_id"] != CURRENT_ID
    assert cfg["manual_download"] is True
    assert cfg["inference"]["resampling"] == "bicubic"
    assert cfg["network"]["files"] == {"model_fp16.onnx": "", "config.json": ""}
    assert cfg["network"]["hash_verified_file"] == "model_fp16.onnx"
    note = cfg["network"]["_note"]
    assert "models/pixai-tagger-v1.0-mexes-fp16/" in note
    assert "Mexes/pixai-tagger-v1.0-onnx-fp32-fp16-int8" in note
    assert "max_batch" in note
    assert cfg["tags_csv"] == current["tags_csv"]
    assert cfg["ui"] == current["ui"]
    assert cfg["inference"]["output_name"] == "prediction"

    built = engine_core.build_inference_config(cfg)
    assert built.unsupported_reason is None
    caps = dict(built.max_batch)
    assert caps == {"gpu": 4, "cpu": 1}
    gpu_auto = engine_core.resolve_batch_workers(
        provider_class="gpu", input_size=1008, batch_setting=0,
        workers_setting=0, logical_cores=20, max_batch=caps["gpu"])
    gpu_explicit = engine_core.resolve_batch_workers(
        provider_class="gpu", input_size=1008, batch_setting=16,
        workers_setting=0, logical_cores=20, max_batch=caps["gpu"])
    cpu_auto = engine_core.resolve_batch_workers(
        provider_class="cpu", input_size=1008, batch_setting=0,
        workers_setting=0, logical_cores=20, max_batch=caps["cpu"])
    assert gpu_auto[0] == 4
    assert gpu_explicit[0] == 4
    assert cpu_auto[0] == 1


def test_noaione_path_config_default_and_batch_unchanged():
    current = _config(CURRENT_ID)
    assert current["inference"]["resampling"] == "bilinear"
    assert "max_batch" not in current["inference"]
    assert current["network"]["hash_verified_file"] == "model.onnx"

    built = engine_core.build_inference_config(current)
    assert built.max_batch == ()
    batch, _ = engine_core.resolve_batch_workers(
        provider_class="gpu", input_size=1008, batch_setting=0,
        workers_setting=0, logical_cores=20, max_batch=None)
    assert batch == 4
    explicit, _ = engine_core.resolve_batch_workers(
        provider_class="gpu", input_size=1008, batch_setting=16,
        workers_setting=0, logical_cores=20, max_batch=None)
    assert explicit == 16

    default_config = app_settings.get_default_config()
    assert default_config.get("Model", "model_id") == CURRENT_ID
    assert app_settings.load_settings(default_config).model.model_id == CURRENT_ID


def test_mexes_option_keeps_existing_display_order():
    ids = [entry.model_id for entry in discover_models(
        constants.model_roots(), constants.pixai_model_dir())]
    assert ids[0] == CURRENT_ID
    existing_order = [
        "pixai-tagger-v1.0",
        "pixai-tagger-v0.9",
        "wd_eva02_large_v3",
        "oppaioracle_v1_1",
        "camie_tagger_v2",
        "cl_tagger_1_02",
        "wd14_convnextv2",
        "wd_eva02_2026_canary",
        "florence2_base_ft",
    ]
    assert [model_id for model_id in ids if model_id in existing_order] == existing_order


def test_mexes_manual_download_gate(monkeypatch, tmp_path):
    import json

    user_root = tmp_path / "models"
    resource_root = tmp_path / "resource_models"
    model_dir = user_root / MEXES_ID
    model_dir.mkdir(parents=True)
    resource_root.mkdir()
    monkeypatch.setattr(constants, "MODELS_DIR", user_root)
    monkeypatch.setattr(constants, "MODELS_RESOURCE_DIR", resource_root)
    monkeypatch.setattr(constants, "MODEL_PATH", user_root / "pixai-tagger-v0.9" / "model.onnx")
    (model_dir / "model_config.json").write_text(
        json.dumps(_config(MEXES_ID)), encoding="utf-8")

    ids = [entry.model_id for entry in discover_models(
        constants.model_roots(), constants.pixai_model_dir())]
    assert MEXES_ID not in ids

    (model_dir / "model_fp16.onnx").write_bytes(b"x")
    ids = [entry.model_id for entry in discover_models(
        constants.model_roots(), constants.pixai_model_dir())]
    assert MEXES_ID not in ids

    (model_dir / "config.json").write_bytes(b"{}")
    ids = [entry.model_id for entry in discover_models(
        constants.model_roots(), constants.pixai_model_dir())]
    assert MEXES_ID in ids
