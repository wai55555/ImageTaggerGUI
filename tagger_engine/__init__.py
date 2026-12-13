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
- ``prepare_runtime`` / ``prepare_failure_reason``: ORT を import する前に呼ぶ
  差し替えブートストラップ（DirectML コア含む）。``make_session`` / ``build_tagger``
  は未ロード時に内部でこれを呼ぶため、通常は意識しなくてよい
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
    thresholds_limits_for_tagger,
)
from .pipeline import (
    EngineItemContext,
    ItemStatus,
    PipelineHooks,
    PipelineResult,
    TaggingResults,
    collect_tag_results,
    run_tagging,
)
from .providers import (
    GPU_PROVIDER_NAMES,
    classify_provider,
    last_runtime_fallback_reason,
    make_session,
    preload_gpu_dlls,
    prepare_failure_reason,
    prepare_runtime,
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
    """インストール済み onnxruntime の版。import せずに引く（差し替え前の公開APIでも安全）。"""
    from .providers import _installed_ort_version

    return _installed_ort_version() or "unknown"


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
    "TaggingResults",
    "__version__",
    "auto_batch_value",
    "auto_workers_value",
    "build_inference_config",
    "build_tagger",
    "classify_provider",
    "collect_tag_results",
    "discover_labels_csv",
    "discover_models",
    "engine_version",
    "filter_tags_by_solo_rule",
    "flatten_alpha_to_rgb",
    "get_model_entry",
    "last_runtime_fallback_reason",
    "load_selected_tags",
    "make_cpu_session_options",
    "make_session",
    "model_default_limit",
    "model_default_threshold",
    "normalize_hidden_onnx_value",
    "ort_version",
    "pixai_fallback_entry",
    "preload_gpu_dlls",
    "prepare_failure_reason",
    "prepare_runtime",
    "preprocess_version",
    "primary_onnx_file_name",
    "resampling_filter",
    "resolve_batch_workers",
    "resolve_providers",
    "run_tagging",
    "seed_thresholds_limits",
    "set_default_base_dir",
    "set_log_fn",
    "tagger_identity",
    "thresholds_limits_for_tagger",
]


@dataclass
class BuildResult:
    """ビルダーの戻り値。構築失敗は例外ではなく理由として返す。

    kind は機械可読な種別: "ok"（構築成功・対応）/ "missing"（モデル
    ファイル欠落）/ "unknown_model"（未知IDで後退先なし）/
    "unsupported"（構築できたが非対応、tagger は非None）/ "error"（その他）。
    reason は表示用の詳細文字列。
    """
    tagger: OnnxTagger | None
    entry: ModelEntry | None
    reason: str | None = None
    model_path: Path | None = None
    kind: str = "error"


def tagger_identity(tagger) -> dict[str, Any]:
    """分離キーとして使える材料を返す（等価類の定義は利用側の責務）。

    ``weights_partial_fingerprint`` is a partial fingerprint over the file size
    and the first/last 1 MiB, not a full-file hash. When it cannot be read it is
    ``"unavailable"`` rather than an empty string.
    """
    import hashlib as _hashlib
    tags = list(getattr(tagger, "tags", []) or [])
    tags_fingerprint = _hashlib.sha256(
        "\n".join(f"{getattr(t, 'name', '')}\t{int(getattr(t, 'category', 0) or 0)}" for t in tags)
        .encode("utf-8")).hexdigest()[:16] if tags else ""
    weights_partial_fingerprint = "unavailable"
    _mp = getattr(tagger, "model_path", None)
    if _mp is not None:
        try:
            _p = Path(_mp)
            if _p.is_file():
                _h = _hashlib.sha256()
                _size = _p.stat().st_size
                _h.update(str(_size).encode())
                with _p.open("rb") as _f:
                    _h.update(_f.read(1024 * 1024))
                    if _size > 1024 * 1024:
                        _f.seek(max(0, _size - 1024 * 1024))
                        _h.update(_f.read(1024 * 1024))
                weights_partial_fingerprint = _h.hexdigest()[:16]
        except OSError:
            weights_partial_fingerprint = "unavailable"
    _cfg = getattr(tagger, "inference_config", None)
    preprocess = {
        "input_size": int(getattr(_cfg, "input_size", 0) or 0),
        "layout": str(getattr(_cfg, "layout", "") or ""),
        "channel_order": str(getattr(_cfg, "channel_order", "") or ""),
        "rescale_to_unit": bool(getattr(_cfg, "rescale_to_unit", True)),
        "pad_color_rgb": list(getattr(_cfg, "pad_color_rgb", ()) or ()),
        "alpha_background_rgb": (list(_cfg.alpha_background_rgb)
                                  if getattr(_cfg, "alpha_background_rgb", None) is not None else None),
        "normalize_mean": (list(_cfg.normalize_mean)
                            if getattr(_cfg, "normalize_mean", None) is not None else None),
        "normalize_std": (list(_cfg.normalize_std)
                           if getattr(_cfg, "normalize_std", None) is not None else None),
        "extra_inputs": list(getattr(_cfg, "extra_inputs", ()) or ()),
        "output_name_hint": str(getattr(_cfg, "output_name_hint", "") or ""),
        "output_activation": str(getattr(_cfg, "output_activation", "") or ""),
        "resampling": str(getattr(_cfg, "resampling", "") or ""),
    } if _cfg is not None else {}
    return {
        "model_id": str(getattr(tagger, "model_id", "") or ""),
        "weights_partial_fingerprint": weights_partial_fingerprint,
        "weights_fingerprint": weights_partial_fingerprint,
        "preprocess": preprocess,
        "engine_version": engine_version(),
        "ort_version": ort_version(),
        "preprocess_version": preprocess_version(),
        "effective_provider": str(getattr(tagger, "effective_provider", "") or ""),
        "providers": list(getattr(tagger, "session_providers", []) or []),
        "input_batch_dim": getattr(tagger, "input_batch_dim", None),
        "unsupported_reason": getattr(tagger, "unsupported_reason", None),
        "tag_count": len(tags),
        "tags_fingerprint": tags_fingerprint,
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
    base_dir=None,
) -> BuildResult:
    """モデルIDと置き場からタガーを構築する。

    解決規則はアプリ本体の従来どおり: PixAI v0.9 疑似エントリ、
    未知IDは fallback_model_path（あれば）への後退、それ以外は
    レジストリのマニフェストに従う。entry の model_dir を正とし、
    タグCSV探索も同じ基準（モデルファイルの親）で行う。旧配置の
    PixAI（models_root 配下に無い）は fallback_model_path があればそちらを使う。
    captioner エントリはタガーとして構築せず unsupported で返す。
    構築失敗は例外にせず kind/reason で返す（呼び出し側を止めない）。
    """
    models_root = Path(models_root)
    roots = [models_root]
    if resource_root is not None:
        roots.append(Path(resource_root))
    pixai_model_dir = models_root / "pixai-tagger-v0.9"
    try:
        entry = get_model_entry(model_id, roots, pixai_model_dir, include_missing_pixai=True)
        tags_csv_path = None
        if entry is not None and entry.model_type != "tagger":
            return BuildResult(tagger=None, entry=entry,
                               reason=f"model_type={entry.model_type} is not a tagger",
                               kind="unsupported")
        if entry is not None and entry.model_id == "pixai-tagger-v0.9":
            model_path = pixai_model_dir / "model.onnx"
            if not model_path.is_file() and fallback_model_path is not None \
                    and Path(fallback_model_path).is_file():
                model_path = Path(fallback_model_path)
            inference_config = InferenceConfig()
        elif entry is None:
            if fallback_model_path is None:
                return BuildResult(tagger=None, entry=None,
                                   reason=f"unknown model_id: {model_id}",
                                   kind="unknown_model")
            model_path = Path(fallback_model_path)
            inference_config = InferenceConfig()
        else:
            onnx_name = primary_onnx_file_name(entry)
            from .providers import _is_safe_filename
            if not _is_safe_filename(onnx_name):
                return BuildResult(tagger=None, entry=entry,
                                   reason=f"unsafe model file name: {onnx_name!r}",
                                   kind="error")
            model_path = entry.model_dir / onnx_name
            inference_config = build_inference_config(entry.config)
            from .registry import config_mapping as _cm
            tags_file_name = _cm(entry.config, "tags_csv").get("file_name")
            if tags_file_name:
                if not _is_safe_filename(tags_file_name):
                    return BuildResult(tagger=None, entry=entry,
                                       reason=f"unsafe tags file name: {tags_file_name!r}",
                                       kind="error")
                tags_csv_path = entry.model_dir / tags_file_name
        if not model_path.is_file():
            return BuildResult(tagger=None, entry=entry,
                               reason=f"model file not found: {model_path}",
                               model_path=model_path, kind="missing")
        tagger = OnnxTagger(
            model_path=model_path,
            tags_csv=tags_csv_path,
            get_string=get_string,
            inference_config=inference_config,
            intra_op_num_threads=_normalize_onnx_threads(onnx_threads),
            onnx_device=device,
            base_dir=Path(base_dir) if base_dir is not None else None,
        )
        try:
            tagger.model_id = model_id
        except Exception:
            pass
        reason = getattr(tagger, "unsupported_reason", None)
        return BuildResult(tagger=tagger, entry=entry, reason=reason,
                           model_path=model_path,
                           kind="unsupported" if reason else "ok")
    except FileNotFoundError as e:
        return BuildResult(tagger=None, entry=None, reason=f"{type(e).__name__}: {e}", kind="missing")
    except Exception as e:
        return BuildResult(tagger=None, entry=None, reason=f"{type(e).__name__}: {e}", kind="error")
