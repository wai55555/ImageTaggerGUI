"""Tests for the Haruka Tagger Large bundled model option."""
from __future__ import annotations

import json
from pathlib import Path

from tagger_engine.core import model_default_threshold
from tagger_engine.registry import discover_models

import app_settings
import constants

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


def _config(model_id: str) -> dict:
    return json.loads(
        (MODELS / model_id / "model_config.json").read_text(encoding="utf-8"))


def test_haruka_large_config_matches_upstream_layout():
    cfg = _config("haruka_tagger_large")
    base = _config("haruka_tagger")
    assert cfg["model_id"] == "haruka_tagger_large"
    assert cfg["model_type"] == "tagger"
    assert cfg["network"]["files"] == {
        "haruka-tagger.onnx": (
            "https://huggingface.co/KaraKaraWitch/haruka-tagger-large/"
            "resolve/main/haruka-tagger.onnx"),
        "haruka-tagger_metadata.json": (
            "https://huggingface.co/KaraKaraWitch/haruka-tagger-large/"
            "resolve/main/haruka-tagger_metadata.json"),
    }
    assert cfg["network"]["hash_verified_file"] == "haruka-tagger.onnx"
    assert cfg["tags_csv"] == base["tags_csv"]
    assert cfg["inference"] == base["inference"]
    assert cfg["ui"]["categories"] == base["ui"]["categories"]


def test_haruka_large_thresholds_follow_upstream_card():
    ui = _config("haruka_tagger_large")["ui"]
    expected = {
        "general": 0.35,
        "character": 0.35,
        "copyright": 0.35,
        "artist": 0.25,
        "year": 0.25,
        "rating": 0.50,
    }
    for category in ui["categories"]:
        assert model_default_threshold(ui, category) == expected[category]


def test_haruka_large_is_discoverable_without_changing_default():
    ids = [entry.model_id for entry in discover_models(
        constants.model_roots(), constants.pixai_model_dir())]
    assert "haruka_tagger_large" in ids
    assert ids[0] == "pixai-tagger-v1.0"
    assert app_settings.get_default_config().get("Model", "model_id") == "pixai-tagger-v1.0"
