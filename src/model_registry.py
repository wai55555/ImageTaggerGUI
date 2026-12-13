"""互換シム（正本は tagger_engine.registry。基底パスはアプリ設定から注入する）。"""

from __future__ import annotations


import sys as _sys
from pathlib import Path as _Path

_ROOT = str(_Path(__file__).resolve().parent.parent)
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)




__all__ = [
    "DEFAULT_CHARACTER_THRESHOLD",
    "_MODEL_DISPLAY_ORDER",
    "_PIXAI_CONFIG",
    "_PIXAI_MODEL_ID",
    "ModelEntry",
    "ModelType",
    "_pixai_entry",
    "config_mapping",
    "discover_models",
    "get_model_entry",
    "pixai_fallback_entry",
    "primary_onnx_file_name",
]

from pathlib import Path

import constants
from tagger_engine import registry as _registry
from tagger_engine.registry import (
    _MODEL_DISPLAY_ORDER,
    _PIXAI_CONFIG,
    _PIXAI_MODEL_ID,
    DEFAULT_CHARACTER_THRESHOLD,
    ModelEntry,
    ModelType,
    config_mapping,
    primary_onnx_file_name,
)
from utils import write_debug_log as _app_write_debug_log

_registry.set_log_fn(_app_write_debug_log)


def _roots():
    return [constants.MODELS_DIR, constants.MODELS_RESOURCE_DIR]


def _pixai_dir() -> Path:
    return constants.MODEL_PATH.parent


def discover_models():
    return _registry.discover_models(_roots(), _pixai_dir())


def get_model_entry(model_id: str):
    return _registry.get_model_entry(model_id, _roots(), _pixai_dir())


def _pixai_entry():
    return _registry._pixai_entry(_pixai_dir())


def pixai_fallback_entry():
    return _registry.pixai_fallback_entry(_pixai_dir())
