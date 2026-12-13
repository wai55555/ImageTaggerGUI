"""tagger-engine: ONNX tagger engine extracted as an independent package.

Qt 非依存。利用側が触るのはこのモジュールの公開名だけを想定する
（内部モジュールの直接参照は利用側に要求しない）。

公開API:
- ``build_tagger``: モデルIDと置き場からタガーを構築する（失敗は例外か非対応理由）
- ``run_tagging``: 一括タグ付け（前処理プール＋バッチ推論、入出力はフック経由）
- ``PipelineHooks`` / ``PipelineResult`` / ``ItemStatus`` / ``EngineItemContext``
- ``OnnxTagger`` / ``InferenceConfig`` / ``build_inference_config``
- ``load_selected_tags`` / ``discover_labels_csv`` / ``filter_tags_by_solo_rule``
- ``resolve_batch_workers`` / ``seed_thresholds_limits`` / ``auto_batch_value`` / ``auto_workers_value``
- ``classify_provider`` / ``make_session`` / ``resolve_providers`` / ``preload_gpu_dlls``
- ``discover_models`` / ``get_model_entry`` / ``primary_onnx_file_name`` / ``ModelEntry``
- 版情報: ``__version__`` / ``engine_version()`` / ``ort_version()`` / ``preprocess_version()``
- 実効値: タガー属性 ``effective_provider`` / ``input_batch_dim`` / ``unsupported_reason``
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import core as _core
from .core import (
    DEFAULT_TAG_OUTPUT_CAP,
    InferenceConfig,
    OnnxTagger,
    PreparedItem,
    TagCategory,
    TagMeta,
    TagPrediction,
    TagResult,
    _normalize_onnx_threads,
    auto_batch_value,
    auto_workers_value,
    build_inference_config,
    discover_labels_csv,
    filter_tags_by_solo_rule,
    flatten_alpha_to_rgb,
    load_selected_tags,
    make_cpu_session_options,
    model_default_limit,
    model_default_threshold,
    normalize_hidden_onnx_value,
    resampling_filter,
    resolve_batch_workers,
    seed_thresholds_limits,
)
from .pipeline import (
    EngineItemContext,
    ItemStatus,
    PipelineHooks,
    PipelineResult,
    run_tagging,
)
from .providers import (
    GPU_PROVIDER_NAMES,
    classify_provider,
    make_session,
    preload_gpu_dlls,
    resolve_providers,
    set_default_base_dir,
)
from .providers import (
    set_log_fn as providers_set_log_fn,
)
from .registry import (
    DEFAULT_CHARACTER_THRESHOLD,
    ModelEntry,
    discover_models,
    get_model_entry,
    pixai_fallback_entry,
    primary_onnx_file_name,
)

__version__ = "0.1.0"

# 前処理（読込・EXIF・合成・resize・正規化）の意味論の版。テンソルの
# 並びや補間・背景色の扱いを変えたら上げる（分離キーの材料として公開する）。
PREPROCESS_VERSION = "1"


def engine_version() -> str:
    return __version__


def preprocess_version() -> str:
    return PREPROCESS_VERSION


def ort_version() -> str:
    try:
        import onnxruntime
        return str(getattr(onnxruntime, "__version__", "unknown"))
    except Exception:
        return "unknown"


__all__ = [
    "DEFAULT_CHARACTER_THRESHOLD",
    "DEFAULT_TAG_OUTPUT_CAP",
    "GPU_PROVIDER_NAMES",
    "PREPROCESS_VERSION",
    "BuildResult",
    "EngineItemContext",
    "InferenceConfig",
    "ItemStatus",
    "ModelEntry",
    "OnnxTagger",
    "PipelineHooks",
    "PipelineResult",
    "PreparedItem",
    "TagCategory",
    "TagMeta",
    "TagPrediction",
    "TagResult",
    "__version__",
    "auto_batch_value",
    "auto_workers_value",
    "build_inference_config",
    "build_tagger",
    "classify_provider",
    "discover_labels_csv",
    "discover_models",
    "engine_version",
    "filter_tags_by_solo_rule",
    "flatten_alpha_to_rgb",
    "get_model_entry",
    "load_selected_tags",
    "make_cpu_session_options",
    "make_session",
    "model_default_limit",
    "model_default_threshold",
    "normalize_hidden_onnx_value",
    "ort_version",
    "pixai_fallback_entry",
    "preload_gpu_dlls",
    "preprocess_version",
    "primary_onnx_file_name",
    "resampling_filter",
    "resolve_batch_workers",
    "resolve_providers",
    "run_tagging",
    "seed_thresholds_limits",
    "tagger_identity",
]


@dataclass
class BuildResult:
    """ビルダーの戻り値。構築失敗は例外ではなく理由として返す。"""
    tagger: OnnxTagger | None
    entry: ModelEntry | None
    reason: str | None = None
    model_path: Path | None = None


def tagger_identity(tagger) -> dict[str, Any]:
    """分離キーとして使える材料を返す（等価類の定義は利用側の責務）。"""
    return {
        "engine_version": engine_version(),
        "ort_version": ort_version(),
        "preprocess_version": preprocess_version(),
        "effective_provider": str(getattr(tagger, "effective_provider", "") or ""),
        "providers": list(getattr(tagger, "session_providers", []) or []),
        "input_batch_dim": getattr(tagger, "input_batch_dim", None),
        "unsupported_reason": getattr(tagger, "unsupported_reason", None),
        "tag_count": len(getattr(tagger, "tags", []) or []),
        "input_size": int(getattr(getattr(tagger, "inference_config", None), "input_size", 0) or 0),
    }


def set_log_fn(fn) -> None:
    """エンジン全体のデバッグログ先を注入する（アプリ側の初期化で呼ぶ）。"""
    _core.set_log_fn(fn)
    providers_set_log_fn(fn)
    from . import registry as _registry
    _registry.set_log_fn(fn)


def build_tagger(
    model_id: str,
    models_root,
    *,
    device: str = "cpu",
    onnx_threads: int = 0,
    resource_root=None,
    fallback_model_path=None,
    get_string=None,
) -> BuildResult:
    """モデルIDと置き場からタガーを構築する。

    解決規則はアプリ本体の従来どおり: PixAI v0.9 疑似エントリ、
    未知IDは fallback_model_path（あれば）への後退、それ以外は
    レジストリのマニフェストに従う。構築失敗は例外にせず理由で返す
    （モデルファイル欠落・タグCSV欠落も理由として返し、呼び出し側を止めない）。
    """
    models_root = Path(models_root)
    roots = [models_root]
    if resource_root is not None:
        roots.append(Path(resource_root))
    pixai_model_dir = models_root / "pixai-tagger-v0.9"
    try:
        entry = get_model_entry(model_id, roots, pixai_model_dir)
        tags_csv_path = None
        if entry is not None and entry.model_id == "pixai-tagger-v0.9":
            model_path = pixai_model_dir / "model.onnx"
            inference_config = InferenceConfig()
        elif entry is None:
            if fallback_model_path is None:
                return BuildResult(tagger=None, entry=None, reason=f"unknown model_id: {model_id}")
            model_path = Path(fallback_model_path)
            inference_config = InferenceConfig()
        else:
            model_path = entry.model_dir / primary_onnx_file_name(entry)
            inference_config = build_inference_config(entry.config)
            from .registry import config_mapping as _cm
            tags_file_name = _cm(entry.config, "tags_csv").get("file_name")
            if tags_file_name:
                tags_csv_path = entry.model_dir / tags_file_name
        tagger = OnnxTagger(
            model_path=model_path,
            tags_csv=tags_csv_path,
            get_string=get_string,
            inference_config=inference_config,
            intra_op_num_threads=_normalize_onnx_threads(onnx_threads),
            onnx_device=device,
        )
        return BuildResult(tagger=tagger, entry=entry, reason=getattr(tagger, "unsupported_reason", None), model_path=model_path)
    except Exception as e:
        return BuildResult(tagger=None, entry=None, reason=f"{type(e).__name__}: {e}")
