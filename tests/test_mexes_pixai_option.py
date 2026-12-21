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
    assert cfg["inference"]["resampling"] == "bicubic"
    assert cfg["network"]["files"]["model_fp16.onnx"] == (
        "https://huggingface.co/Mexes/"
        "pixai-tagger-v1.0-onnx-fp32-fp16-int8/resolve/main/model_fp16.onnx")
    assert cfg["network"]["hash_verified_file"] == "model_fp16.onnx"
    assert "config.json" in cfg["network"]["files"]
    assert cfg["tags_csv"] == current["tags_csv"]
    assert cfg["ui"] == current["ui"]
    assert cfg["inference"]["output_name"] == "prediction"

    built = engine_core.build_inference_config(cfg)
    assert built.unsupported_reason is None
    caps = dict(built.max_batch)
    assert caps == {"gpu": 2, "cpu": 1}
    gpu_auto = engine_core.resolve_batch_workers(
        provider_class="gpu", input_size=1008, batch_setting=0,
        workers_setting=0, logical_cores=20, max_batch=caps["gpu"])
    gpu_explicit = engine_core.resolve_batch_workers(
        provider_class="gpu", input_size=1008, batch_setting=16,
        workers_setting=0, logical_cores=20, max_batch=caps["gpu"])
    cpu_auto = engine_core.resolve_batch_workers(
        provider_class="cpu", input_size=1008, batch_setting=0,
        workers_setting=0, logical_cores=20, max_batch=caps["cpu"])
    assert gpu_auto[0] <= 2
    assert gpu_explicit[0] == 2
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
    assert MEXES_ID in ids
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
    assert ids.index(MEXES_ID) > ids.index("florence2_base_ft")
