"""Regression tests for bundled model default thresholds."""
from __future__ import annotations

import json
from pathlib import Path

from tagger_engine.core import model_default_threshold

ROOT = Path(__file__).resolve().parent.parent


def _ui(model_id: str) -> dict:
    data = json.loads(
        (ROOT / "models" / model_id / "model_config.json").read_text(encoding="utf-8"))
    return data["ui"]


def test_haruka_thresholds_use_upstream_values():
    ui = _ui("haruka_tagger")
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


def test_single_threshold_models_use_upstream_values():
    cases = {
        "camie_tagger_v2": 0.492,
        "cl_tagger_v2_01a": 0.55,
        "oppaioracle_v1_1": 0.799,
    }
    for model_id, expected in cases.items():
        ui = _ui(model_id)
        for category in ui["categories"]:
            assert model_default_threshold(ui, category) == expected, (model_id, category)


def test_cl_tagger_thresholds_preserve_unrecommended_categories():
    ui = _ui("cl_tagger_1_02")
    expected = {
        "general": 0.55,
        "character": 0.60,
        "copyright": 0.60,
        "artist": 0.60,
        "meta": 0.55,
        "model": 0.55,
        "rating": 0.50,
        "quality": 0.50,
    }
    for category in ui["categories"]:
        assert model_default_threshold(ui, category) == expected[category]
