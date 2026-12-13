"""ImageTaggerGUI 側のタガーアダプタ（正本は tagger_engine パッケージ）。

エンジン（tagger_engine）の公開APIを使い、アプリ側の責務
（既存 .txt の扱い・ASK・書込・Undo 用 FileChange 収集・設定からの構築）
だけをここに残す。旧来の名前は薄い再輸出として互換を保つ。
"""
from __future__ import annotations

import configparser
import os
import sys
import traceback
from collections.abc import Callable, Sequence
from enum import Enum, auto
from pathlib import Path
from time import perf_counter
from typing import Any

# tagger_engine はリポジトリ直下のパッケージ。src/ から実行されても
# 見つかるよう、リポジトリルートをパスへ足す（凍結時は spec の pathex が効く）。
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import constants
from constants import BASE_DIR

CONFIG_PATH = BASE_DIR / "config.ini"
LOG_FILE_PATH = BASE_DIR / "debug_log.txt"

import tagger_engine
from tagger_engine import core as _engine_core
from tagger_engine import pipeline as _engine_pipeline
from tagger_engine.core import (
    _FALLBACK_LIMITS,
    _FALLBACK_THRESHOLDS,
    AUTO_BATCH_GRID,
    AUTO_BATCH_TABLE,
    AUTO_WORKER_GRID,
    AUTO_WORKER_TABLE,
    CATEGORY_NAME_TO_ENUM,
    DEFAULT_ALPHA_BACKGROUND_RGB,
    DEFAULT_TAG_OUTPUT_CAP,
    TAGS_CSV_COLUMN_COUNTS,
    InferenceConfig,
    OnnxTagger,
    PreparedItem,
    TagCategory,
    TagMeta,
    TagPrediction,
    TagResult,
    _first_missing_indices,
    _formula_batch,
    _formula_workers,
    _get_string,
    _is_blank_csv_row,
    _load_selected_tags_pixai6col,
    _load_selected_tags_simple3col,
    _normalize_np_chw,
    _normalize_onnx_threads,
    _sigmoid,
    _snap_down_to_grid,
    _tensor_bytes_estimate,
    _validated_numeric_keys,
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
from tagger_engine.pipeline import (
    EngineItemContext,
    PipelineHooks,
    PipelineResult,
    _pipeline_compatible,
    _run_serial,
    _TaggingPipeline,
    run_tagging,
)
from tagger_engine.providers import classify_provider
from tagger_engine.registry import config_mapping
from tagger_engine.text_io import long_path_str

# Attribute compatibility goes through module __getattr__/__setattr__ below:
# a patch on this shim's ``ort``/``np``/``Image``/``log_dbg`` must reach the engine.
_COMPAT_ATTRS = ("ort", "np", "Image", "ImageOps", "log_dbg")
# Keep the names for __all__, but resolve their values lazily through
# __getattribute__ so importing this shim does not load onnxruntime.
ort = None
np = None
Image = None
ImageOps = None
log_dbg = None


def __getattr__(self_or_name, name=None):
    # Module subclass calls __getattr__(self, name); plain calls use one arg.
    attr = name if name is not None else self_or_name
    if attr in _COMPAT_ATTRS:
        return getattr(_engine_core, attr)
    raise AttributeError(attr)


def __getattribute__(self, name):
    if name in _COMPAT_ATTRS:
        return getattr(_engine_core, name)
    return object.__getattribute__(self, name)


def __setattr__(self, name, value):
    if name in _COMPAT_ATTRS:
        setattr(_engine_core, name, value)
        globals()[name] = value
    else:
        object.__setattr__(self, name, value)


if _engine_core is not None:
    sys.modules[__name__].__class__ = type(
        "TaggingCoreShimModule", (type(sys.modules[__name__]),),
        {"__setattr__": __setattr__, "__getattr__": __getattr__,
         "__getattribute__": __getattribute__})

__all__ = [
    "AUTO_BATCH_GRID",
    "AUTO_BATCH_TABLE",
    "AUTO_WORKER_GRID",
    "AUTO_WORKER_TABLE",
    "CATEGORY_NAME_TO_ENUM",
    "CONFIG_PATH",
    "DEFAULT_ALPHA_BACKGROUND_RGB",
    "DEFAULT_TAG_OUTPUT_CAP",
    "LOG_FILE_PATH",
    "TAGS_CSV_COLUMN_COUNTS",
    "_FALLBACK_LIMITS",
    "_FALLBACK_THRESHOLDS",
    "_INFERENCE_ACTIVATIONS",
    "_INFERENCE_CHANNEL_ORDERS",
    "_INFERENCE_LAYOUTS",
    "_NORMALIZE_VECTOR_LENGTH",
    "_REPO_ROOT",
    "EngineItemContext",
    "Image",
    "ImageOps",
    "InferenceConfig",
    "OnnxTagger",
    "PipelineHooks",
    "PipelineResult",
    "PreparedItem",
    "TagCategory",
    "TagMeta",
    "TagPrediction",
    "TagResult",
    "TargetMode",
    "_TaggingPipeline",
    "__all__",
    "_engine_core",
    "_engine_pipeline",
    "_first_missing_indices",
    "_formula_batch",
    "_formula_workers",
    "_get_string",
    "_is_blank_csv_row",
    "_load_selected_tags_pixai6col",
    "_load_selected_tags_simple3col",
    "_normalize_np_chw",
    "_normalize_onnx_threads",
    "_pipeline_compatible",
    "_run_serial",
    "_sigmoid",
    "_snap_down_to_grid",
    "_tensor_bytes_estimate",
    "_validated_numeric_keys",
    "_write_tag_outcome",
    "auto_batch_value",
    "auto_workers_value",
    "build_inference_config",
    "classify_provider",
    "config_mapping",
    "discover_labels_csv",
    "filter_tags_by_solo_rule",
    "filter_target_images",
    "flatten_alpha_to_rgb",
    "format_tags",
    "get_image_paths_recursive",
    "load_selected_tags",
    "log_dbg",
    "long_path_str",
    "main",
    "make_cpu_session_options",
    "merge_tags",
    "model_default_limit",
    "model_default_threshold",
    "normalize_hidden_onnx_value",
    "np",
    "parse_existing_file_mode",
    "parse_target_mode",
    "process_image_loop",
    "resampling_filter",
    "resolve_batch_workers",
    "run_tagging",
    "seed_thresholds_limits",
    "setup_tagger_from_settings",
]


from utils import GetString


from utils import log_dbg as _app_log_dbg

tagger_engine.set_log_fn(_app_log_dbg)
log_dbg = _app_log_dbg

from app_settings import AppSettings, load_settings
from batch_runner import ItemContext, ItemOutcome, is_ask_target, run_batch
from batch_types import ExistingFileMode, FileChange, OverwriteDecision
from text_io import atomic_write_text, read_text
from text_io import is_file as text_is_file

EXISTING_FILE_MODE_MAP: dict[str, ExistingFileMode] = {
    "ASK": ExistingFileMode.ASK,
    "OVERWRITE": ExistingFileMode.OVERWRITE,
    "SKIP": ExistingFileMode.SKIP,
    "APPEND": ExistingFileMode.APPEND,
}


def parse_existing_file_mode(raw: str, get_string: GetString | None = None) -> ExistingFileMode:
    """config.ini の文字列を ExistingFileMode に変換する。不正値は ASK にフォールバック
    し、警告をデバッグログに残す（spec.md 5.2節）。"""
    mode = EXISTING_FILE_MODE_MAP.get(str(raw).strip().upper())
    if mode is None:
        _get_string_internal = get_string if get_string else _get_string
        _engine_core.log_dbg(_get_string_internal("TaggerCore", "Invalid_Existing_Mode_Debug", raw=raw))
        return ExistingFileMode.ASK
    return mode


def merge_tags(existing_tags: list[str], generated_tags: list[str]) -> list[str]:
    """既存タグを先頭に保持し、含まれていない生成タグだけを末尾に追加する（spec.md 3.1節）。

    - 重複判定は大文字小文字を無視した完全一致
    - 既存タグ同士の重複や表記ゆれ（`long hair` vs `long_hair`）は正規化しない
    - 純粋関数。呼び出し側は戻り値が existing_tags と等しいかで書き込み要否を判断する
    """
    seen = {tag.lower() for tag in existing_tags}
    appended: list[str] = []
    for tag in generated_tags:
        key = tag.lower()
        if key in seen:
            continue
        seen.add(key)          # 生成タグ側の重複も1回だけ採用する
        appended.append(tag)
    return existing_tags + appended


def get_image_paths_recursive(base_dir: Path) -> list[Path]:
    # 拡張子の定義は constants.IMAGE_EXTENSIONS が唯一。ここでローカルに
    # 再定義すると、対応拡張子を増やしたときに走査側だけ取り残される。
    image_paths: list[Path] = []
    for ext in constants.IMAGE_EXTENSIONS:
        image_paths.extend(base_dir.rglob(f"*{ext}"))
    return sorted(image_paths)

def format_tags(tag_results: TagResult, convert_underscore: bool) -> str:
    # Output order: artist, copyright, character, <series tags>, general, style, meta, rating.
    # "character, <series>, general" is kept exactly as before, so models that only
    # emit general + character tags (which was every model until per-category limits
    # were added) produce byte-identical output. The other categories only appear
    # when the user raises their max-count above 0 in the per-category dialog.
    by_category: dict[TagCategory, list[TagPrediction]] = {}
    for pred in tag_results.tags:
        by_category.setdefault(TagCategory(pred.category), []).append(pred)

    def _emit(preds: list[TagPrediction]) -> list[str]:
        names: list[str] = []
        for pred in sorted(preds, key=lambda p: p.score, reverse=True):
            name = pred.name.replace("_", " ") if convert_underscore else pred.name
            names.append(name)
        return names

    output_tags: list[str] = []
    output_tags += _emit(by_category.get(TagCategory.ARTIST, []))
    output_tags += _emit(by_category.get(TagCategory.COPYRIGHT, []))
    output_tags += _emit(by_category.get(TagCategory.CHARACTER, []))
    for series_tag in tag_results.series_tags:
        output_tags.append(series_tag.replace("_", " ") if convert_underscore else series_tag)
    output_tags += _emit(by_category.get(TagCategory.GENERAL, []))
    output_tags += _emit(by_category.get(TagCategory.STYLE, []))
    output_tags += _emit(by_category.get(TagCategory.META, []))
    output_tags += _emit(by_category.get(TagCategory.MODEL, []))
    output_tags += _emit(by_category.get(TagCategory.QUALITY, []))
    output_tags += _emit(by_category.get(TagCategory.YEAR, []))
    output_tags += _emit(by_category.get(TagCategory.RATING, []))
    return ", ".join(output_tags)

_INFERENCE_ACTIVATIONS = ("sigmoid", "none")
_INFERENCE_LAYOUTS = ("nchw", "nhwc")
_INFERENCE_CHANNEL_ORDERS = ("rgb", "bgr")
_NORMALIZE_VECTOR_LENGTH = 3


def setup_tagger_from_settings(app_settings: AppSettings, get_string: GetString | None) -> tuple[OnnxTagger | None, dict[str, Any]]:
    """Initializes the tagger and extracts settings from the AppSettings object.

    モデル解決と構築はエンジンの公開API（build_tagger）に委ね、ここでは
    アプリ設定からの閾値・上限の遮断シードと settings_dict の組み立てだけを行う。
    """
    _get_string_internal = get_string if get_string else _get_string
    try:
        import model_registry  # local import to avoid a hard import-time dependency for callers that never tag

        model_id = app_settings.model.model_id
        entry = model_registry.get_model_entry(model_id)

        # Per-category thresholds / limits.
        #
        # EVERY category is seeded as "blocked" (threshold above any possible score,
        # limit 0) and only the categories this model declares in ui.categories are then
        # given the user's settings. Leaving a category out of these dicts is NOT safe:
        # infer_batch_prepared() falls back to the general threshold for an unlisted
        # category and treats a missing limit as unbounded, and filter_tags_by_solo_rule()
        # now passes non-general/character predictions straight through - so an undeclared
        # category would silently reach the output file with no user-visible control.
        ui_cfg = config_mapping(entry.config, "ui") if entry is not None else {}
        model_categories: list[str] = list(ui_cfg.get("categories", ["general", "character"]))
        declared: set[TagCategory] = set()
        _user_thresholds: dict[str, float] = {}
        _user_limits: dict[str, int] = {}
        for name in model_categories:
            cat = CATEGORY_NAME_TO_ENUM.get(name)
            if cat is None:
                _engine_core.log_dbg(f"setup_tagger_from_settings: model '{model_id}' declares unknown category {name!r}; ignoring.")
                continue
            declared.add(cat)
            _user_thresholds[name] = float(getattr(app_settings.thresholds, name, app_settings.thresholds.general))
            _user_limits[name] = int(getattr(app_settings.limits, name, 0))
        # 遮断シードの正本はエンジン側（未宣言カテゴリはここで落とす）。
        from tagger_engine.core import thresholds_limits_for_tagger
        tag_thresholds, max_tags_per_category = thresholds_limits_for_tagger(
            ui_cfg, _user_thresholds, _user_limits)

        if entry is not None and entry.model_id == "pixai-tagger-v0.9":
            # 旧配置（pixai-tagger-v0.9-onnx/）の既存ユーザーの後退先として
            # constants.MODEL_PATH（移行判定込み）を渡す。
            fallback_path = constants.MODEL_PATH
        else:
            fallback_path = BASE_DIR / app_settings.paths.model_dir / app_settings.paths.model_filename
        built = tagger_engine.build_tagger(
            model_id,
            constants.MODELS_DIR,
            device=app_settings.behavior.onnx_device,
            onnx_threads=app_settings.behavior.onnx_threads,
            resource_root=constants.MODELS_RESOURCE_DIR,
            fallback_model_path=fallback_path,
            get_string=_get_string_internal,
            base_dir=constants.WRITABLE_BASE_DIR,
        )
        if built.tagger is None:
            _engine_core.log_dbg(f"Error during Tagger initialization: {built.reason}")
            return None, {}
        tagger = built.tagger
        model_path = built.model_path

        settings_dict: dict[str, Any] = {
            'INPUT_DIR': Path(app_settings.paths.input_dir),
            'MODEL_PATH': model_path,
            'TAG_THRESHOLDS': tag_thresholds,
            'MAX_TAGS_PER_CATEGORY': max_tags_per_category,
            'ENABLE_SOLO_LIMIT': app_settings.behavior.enable_solo_character_limit,
            'CONVERT_UNDERSCORE': app_settings.behavior.convert_underscore_to_space,
            'EXISTING_FILE_MODE': parse_existing_file_mode(app_settings.behavior.existing_file_mode, _get_string_internal),
            # パイプライン用の隠し設定。共通の正規化関数を通し、旧形式の
            # settings_dict（キー欠落）はループ側で 0（自動）として読む。
            'ONNX_BATCH_SIZE': normalize_hidden_onnx_value(getattr(app_settings.behavior, "onnx_batch_size", 0), 64),
            'ONNX_PREPROCESS_WORKERS': normalize_hidden_onnx_value(getattr(app_settings.behavior, "onnx_preprocess_workers", 0), 16),
            'ONNX_THREADS': _normalize_onnx_threads(getattr(app_settings.behavior, "onnx_threads", 0)),
        }

        # Surface a model_config.json whose ui.categories does not cover what its tag file
        # actually contains: those tags are blocked above (limit 0), so without this log
        # the omission would be invisible.
        undeclared = {TagCategory(t.category) for t in tagger.tags} - declared
        if undeclared:
            _engine_core.log_dbg(f"setup_tagger_from_settings: model '{model_id}' has tags in "
                    f"{sorted(c.name for c in undeclared)} but does not declare them in "
                    f"ui.categories - those tags will not be emitted.")

        return tagger, settings_dict
    except Exception as e:
        _engine_core.log_dbg(f"Error during Tagger initialization: {type(e).__name__}: {e}")
        _engine_core.log_dbg(f"Traceback: {traceback.format_exc()}")
        return None, {}


def _write_tag_outcome(
    *,
    results,
    tagger,
    settings,
    output_path,
    existed: bool,
    decision,
    mode: ExistingFileMode,
    current_index_str: str,
    relative_path,
    core_log_gui,
    _get_string_internal,
    on_written=None,
) -> ItemOutcome:
    """推論結果1件分の書込側処理（直列経路とパイプライン経路で共有）。

    空結果・全カテゴリ上限0の扱い、solo判定、整形、APPEND/OVERWRITE の分岐、
    既存内容の読込、原子書込、FileChange 生成までをここに集約する。
    呼び出し側は推論結果と適格判定の文脈だけを渡し、複製実装を持たない。
    """
    # 追記かどうかは「既存があり、かつモードか ASK の決定が APPEND」で決まる
    # （新規ファイルに対しては常に False。現行どおり）。
    will_append = existed and (
        mode is ExistingFileMode.APPEND
        or decision is OverwriteDecision.APPEND)

    if not results or not results[0].tags:
        # REQ-A8: 全カテゴリの上限が 0 のときは hard_cap=0 で結果が必ず空になる。
        # これを推論失敗として数えると「失敗分のみ」モードで同じ画像を無限に
        # 再試行してしまうため、上限0による空は「成功（タグ無し）」として扱う。
        # 判別はループ側が保持している設定値だけで行い、推論後処理の外部
        # シグネチャは変えない。
        limits = settings.get('MAX_TAGS_PER_CATEGORY') or {}
        limits_all_zero = bool(limits) and all(int(limit) == 0 for limit in limits.values())
        if not limits_all_zero:
            _engine_core.log_dbg(_get_string_internal("TaggerCore", "Tag_Acquisition_Failed", current_index_str=current_index_str, relative_path=str(relative_path)))
            core_log_gui(_get_string_internal("TaggerCore", "Tag_Acquisition_Failed_Short", current_index_str=current_index_str, relative_path_name=relative_path.name), "orange")
            return ItemOutcome.error()
        _engine_core.log_dbg(f"tags: all per-category limits are 0 for {relative_path}; treating the empty "
                f"result as success (no tags) rather than a failure.")
        tag_result = results[0] if results else TagResult()
    else:
        tag_result = results[0]

    final_tags, all_series_tags = filter_tags_by_solo_rule(
        tag_result, tagger, settings['ENABLE_SOLO_LIMIT']
    )
    tag_result.tags = final_tags
    tag_result.series_tags = tuple(sorted(all_series_tags))

    formatted_tags = format_tags(tag_result, settings['CONVERT_UNDERSCORE'])

    previous_content: str | None = None
    added_tags: tuple[str, ...] = ()
    if will_append:
        try:
            # REQ-B2 / REQ-B4: 長パス変換を通し、BOM 付きでも先頭タグを別タグ扱いしない。
            previous_content = read_text(output_path, encoding='utf-8-sig')
        except Exception as e:
            # 既存内容が読めないファイルは触らずスキップする（spec.md 3.3節）
            _engine_core.log_dbg(f"append: 既存ファイルの読み込みに失敗したためスキップします {output_path.name}: {type(e).__name__}: {e}")
            core_log_gui(_get_string_internal("TaggerCore", "Save_Failed_Short", current_index_str=current_index_str, output_path_name=output_path.name), "red")
            return ItemOutcome.error()
        existing_tags = [t.strip() for t in previous_content.split(",") if t.strip()]
        generated_tags = [t.strip() for t in formatted_tags.split(",") if t.strip()]
        merged = merge_tags(existing_tags, generated_tags)
        if merged == existing_tags:
            # 追加できる新規タグが無い場合は mtime も変えない（spec.md 3.3節）
            # ルーチン結果なので GUI へは出さず debug log のみ（issue #10）。
            _engine_core.log_dbg(_get_string_internal("TaggerCore", "Log_No_New_Tags", current_index_str=current_index_str, file_name=output_path.name))
            return ItemOutcome.unchanged()
        added_tags = tuple(merged[len(existing_tags):])
        new_content = ", ".join(merged)
    else:
        # 新規作成（previous_content=None）または上書き
        # REQ-B2: 存在判定も長パス変換を通す。素の is_file() が 260 文字超で
        # False になると、既存ファイルを「新規」と誤認して previous_content を
        # 読まずに上書きし、undo で原本ごと削除してしまう。
        if Path(long_path_str(output_path)).is_file():
            try:
                # REQ-B2 / REQ-B4: APPEND 分岐と同じく長パス変換と BOM 除去を通す。
                previous_content = read_text(output_path, encoding='utf-8-sig')
            except Exception as e:
                # 既存だが読めないファイル（非UTF-8等）はここで previous_content=None
                # のまま書くと「元は存在しなかった」と undo に誤認され、undo で
                # ファイルごと削除して原本を復元不能に破壊する（PR#16 レビュー指摘）。
                # APPEND 分岐と同様、触らずスキップする。
                _engine_core.log_dbg(f"overwrite: 既存ファイルの読み込みに失敗したためスキップします {output_path.name}: {type(e).__name__}: {e}")
                core_log_gui(_get_string_internal("TaggerCore", "Save_Failed_Short", current_index_str=current_index_str, output_path_name=output_path.name), "red")
                return ItemOutcome.error()
        new_content = formatted_tags
        if previous_content is not None and new_content == previous_content:
            # REQ-C7: OVERWRITE でも内容が同じなら書かない。毎回書くと mtime が
            # 更新され、no-op の Undo エントリが履歴（最大50件）を消費する。
            # APPEND 分岐と Florence（および VLM）と同じ形に揃える。
            _engine_core.log_dbg(_get_string_internal("TaggerCore", "Log_No_New_Tags", current_index_str=current_index_str, file_name=output_path.name))
            return ItemOutcome.unchanged()

    try:
        # REQ-2.3: 一時ファイル + os.replace で原子的に書く（REQ-2.7 の (iii) 段）。
        # 現行の直接書きも fsync していないため耐久性は据え置き、原子性だけを得る
        # （計測: 0.10 → 0.33 ms/ファイル、fsync を足すと +7 ms/ファイル）。
        atomic_write_text(output_path, new_content, fsync=False, verify=False)
    except Exception as e:
        _engine_core.log_dbg(_get_string_internal("TaggerCore", "Save_Failed", current_index_str=current_index_str, relative_path=str(relative_path), type_e_name=type(e).__name__, e=str(e)))
        core_log_gui(_get_string_internal("TaggerCore", "Save_Failed_Short", current_index_str=current_index_str, output_path_name=output_path.name), "red")
        return ItemOutcome.error()

    change = FileChange(
        path=output_path, previous_content=previous_content,
        new_content=new_content, was_append=will_append, added_tags=added_tags)
    if on_written is not None:
        # ログより先に呼び出し側へ確定させる（ログ例外で Undo を失わない）。
        on_written(change)
    # 個々の追記／出力成功は debug log のみ。件数は末尾サマリで GUI へ（issue #10）。
    if will_append:
        _engine_core.log_dbg(_get_string_internal("TaggerCore", "Log_Appended", current_index_str=current_index_str, count=len(added_tags), file_name=output_path.name))
    else:
        _engine_core.log_dbg(_get_string_internal("TaggerCore", "Tag_Output_Success", current_index_str=current_index_str, output_path_name=output_path.name))
    _engine_core.log_dbg(_get_string_internal("TaggerCore", "Tagging_Result_Output", current_index_str=current_index_str, output_path_name=output_path.name))
    return ItemOutcome.written(change)



def process_image_loop(
    tagger: OnnxTagger,
    settings: dict[str, Any],
    image_paths: list[Path],
    decision_resolver: Callable[[Path], OverwriteDecision] | None,
    log_gui: Callable[[str, str], None] | None,
    stop_checker: Callable[[], bool] | None,
    get_string: GetString | None,
    progress_cb: Callable[[int, int], None] | None = None,
    failed_paths: list[Path] | None = None,
    changes_out: list[FileChange] | None = None,
    stats: dict[str, Any] | None = None,
    force_legacy: bool = False,
) -> list[FileChange]:
    """設定に従って画像へタグを付け、既存 .txt の扱いを EXISTING_FILE_MODE で分岐する。

    `decision_resolver` は ASK モードのときだけ呼ばれる（spec.md 1.2節）。ASK 以外の
    モードでは、既存ファイル検出時にワーカースレッドから GUI への往復は一切発生しない。

    戻り値: 実際に書き換えたファイルの FileChange リスト。呼び出し側はこれを1つの
    Undo エントリ（CompositeUndoAction）にまとめる（design.md 4.4節）。

    `progress_cb(done, total)` は全体で最大 constants.PROGRESS_SIGNAL_BUDGET 回
    ＋最後の N/N（完了）だけ呼ぶ。REQ-C4: 発行は各アイテムの処理が終わってから
    （処理前ではない）。

    `changes_out` を渡すと、書き込みごとに FileChange がそこへも積まれる。致命的例外で
    ループが中断しても、ワーカーが処理済み分の Undo 情報を emit できるようにするため
    （REQ-C1）。

    REQ-3.1: 反復・進捗・停止・既存ファイル判定・失敗収集・サマリ集計・FileChange 収集は
    `batch_runner.run_batch()` に集約し、ここは「1 枚生成して書く」処理だけを持つ。
    """

    def core_log_gui(message: str, color: str = "black") -> None:
        if log_gui:
            log_gui(message, color)

    _get_string_internal = get_string if get_string else _get_string
    mode: ExistingFileMode = settings.get('EXISTING_FILE_MODE', ExistingFileMode.ASK)

    # 計測フック（既定では使わない）。キーの初期化はループ側の責務とし、値は秒。
    # legacy（直列）経路では eligibility/preprocess は未計測（0）として残す。
    if stats is not None:
        stats.setdefault('eligibility_s', 0.0)
        stats.setdefault('load_s', 0.0)
        stats.setdefault('preprocess_worker_s', 0.0)
        stats.setdefault('preprocess_wall_s', 0.0)
        stats.setdefault('inference_s', 0.0)
        stats.setdefault('postprocess_s', 0.0)
        stats.setdefault('write_s', 0.0)
        stats.setdefault('halved', False)
        stats.setdefault('inference_errors', 0)
        stats.setdefault('final_cap', 1)

    def index_str(context: ItemContext) -> str:
        return f"[{context.index+1}/{context.total}]"

    def on_item_start(context: ItemContext) -> None:
        # REQ-3.7: 相対パス計算は各ループ側に残す。入力ディレクトリ外のパスでは
        # 現行どおり relative_to の例外になり、既存ファイル判定より前に評価される。
        context.relative_path = context.image_path.relative_to(settings['INPUT_DIR'])

    def on_existing_skip(context: ItemContext) -> None:
        _engine_core.log_dbg(_get_string_internal(
            "TaggerCore", "Tag_Output_Skipped_Existing_File",
            current_index_str=index_str(context), relative_path=str(context.relative_path)))

    def on_duplicate_skip(context: ItemContext) -> None:
        # REQ-C5: 同じ .txt を共有する画像（a.png と a.jpg 等）。黙って処理済みに
        # しないよう、理由をユーザーに見える形で出す。
        _engine_core.log_dbg(f"tagging: {context.image_path} shares {context.output_path.name} with an "
                f"earlier image in this batch; skipping it.")
        core_log_gui(_get_string_internal(
            "TaggerCore", "Tag_Skipped_Duplicate_Output",
            current_index_str=index_str(context), output_path_name=context.output_path.name), "orange")

    def on_stop() -> None:
        core_log_gui(_get_string_internal("TaggerCore", "Tagging_Process_Aborted_By_User"), "red")
        _engine_core.log_dbg(_get_string_internal("TaggerCore", "Tagging_Process_Aborted_By_User_Debug"))

    def process_item(context: ItemContext) -> ItemOutcome:
        image_path = context.image_path
        output_path = context.output_path
        relative_path = context.relative_path
        current_index_str = index_str(context)
        # ルーチンの「処理中」表示は GUI へ流さず debug log のみ（issue #10）。GUI は progress_cb 経由。
        _engine_core.log_dbg(_get_string_internal("TaggerCore", "Processing_Image", current_index_str=current_index_str, relative_path=str(relative_path)))

        _load_start = perf_counter()
        try:
            # REQ-B2: 読み取りも書き込みと同じ正本の長パス変換を通す（260文字超・UNC）。
            with _engine_core.Image.open(long_path_str(image_path)) as opened_image:
                # REQ-A5: VLM 経路と同じく EXIF Orientation を適用してから推論する
                # （横向きのまま推論して黙って精度が落ちるのを防ぐ）。alpha は
                # exif_transpose 後も保持されるので、モデル側の合成にそのまま渡せる。
                image = _engine_core.ImageOps.exif_transpose(opened_image)
        except Exception as e:
            _engine_core.log_dbg(_get_string_internal("TaggerCore", "Image_Load_Failed", current_index_str=current_index_str, relative_path=str(relative_path), type_e_name=type(e).__name__, e=str(e)))
            core_log_gui(_get_string_internal("TaggerCore", "Image_Load_Failed_Short", current_index_str=current_index_str, relative_path_name=relative_path.name), "red")
            if stats is not None:
                stats['load_s'] = float(stats.get('load_s', 0.0)) + (perf_counter() - _load_start)
            return ItemOutcome.error()
        if stats is not None:
            stats['load_s'] = float(stats.get('load_s', 0.0)) + (perf_counter() - _load_start)

        _infer_start = perf_counter()
        try:
            results = tagger.infer_batch(
                images=[image],
                thresholds=settings['TAG_THRESHOLDS'],
                max_tags=settings['MAX_TAGS_PER_CATEGORY'],
            )
        except Exception as e:
            _engine_core.log_dbg(_get_string_internal("TaggerCore", "Tag_Inference_Failed", current_index_str=current_index_str, relative_path=str(relative_path), type_e_name=type(e).__name__, e=str(e)))
            core_log_gui(_get_string_internal("TaggerCore", "Tag_Inference_Failed_Short", current_index_str=current_index_str, relative_path_name=relative_path.name), "red")
            if stats is not None:
                stats['inference_s'] = float(stats.get('inference_s', 0.0)) + (perf_counter() - _infer_start)
                stats['inference_errors'] = int(stats.get('inference_errors', 0)) + 1
            return ItemOutcome.error()
        if stats is not None:
            stats['inference_s'] = float(stats.get('inference_s', 0.0)) + (perf_counter() - _infer_start)

        _write_start = perf_counter()
        try:
            return _write_tag_outcome(
                results=results, tagger=tagger, settings=settings,
                output_path=output_path, existed=context.existed,
                decision=context.decision, mode=context.mode,
                current_index_str=current_index_str, relative_path=relative_path,
                core_log_gui=core_log_gui, _get_string_internal=_get_string_internal,
            )
        finally:
            if stats is not None:
                stats['write_s'] = float(stats.get('write_s', 0.0)) + (perf_counter() - _write_start)

    _unsupported_reason = getattr(tagger, "unsupported_reason", None)
    _fixed_dim = getattr(tagger, "input_batch_dim", None)
    if stats is not None:
        if _unsupported_reason:
            stats['final_cap'] = 0
        elif isinstance(_fixed_dim, int) and not isinstance(_fixed_dim, bool) and _fixed_dim > 0:
            stats['final_cap'] = _fixed_dim
    if _unsupported_reason or (not force_legacy and _pipeline_compatible(tagger)):
        def _mode_str(m) -> str:
            return {ExistingFileMode.ASK: "ask", ExistingFileMode.OVERWRITE: "overwrite",
                    ExistingFileMode.SKIP: "skip", ExistingFileMode.APPEND: "append"}[m]

        def _decision_str(d):
            if d is None:
                return None
            return {OverwriteDecision.SKIP: "skip", OverwriteDecision.OVERWRITE: "overwrite",
                    OverwriteDecision.APPEND: "append"}[d]

        def _decision_enum(s):
            if s is None:
                return None
            return {"skip": OverwriteDecision.SKIP, "overwrite": OverwriteDecision.OVERWRITE,
                    "append": OverwriteDecision.APPEND}[s]

        def _adapter_write(ctx, tag_result, account):
            outcome = _write_tag_outcome(
                results=[tag_result], tagger=tagger, settings=settings,
                output_path=ctx.output_path, existed=ctx.existed,
                decision=_decision_enum(ctx.decision), mode=mode,
                current_index_str=index_str(ctx),
                relative_path=ctx.relative_path, core_log_gui=core_log_gui,
                _get_string_internal=_get_string_internal,
                on_written=account,
            )
            return outcome.kind, outcome.change

        _hooks = PipelineHooks(
            output_path_for=lambda path: Path(os.path.splitext(str(path))[0] + ".txt"),
            relative_path_for=lambda path: path.relative_to(settings['INPUT_DIR']),
            exists_fn=text_is_file,
            write_fn=_adapter_write,
            mode=_mode_str(mode),
            ask_target_fn=lambda p: is_ask_target(p, mode, decision_resolver),
            resolve_ask_fn=(lambda p: _decision_str(decision_resolver(p))) if decision_resolver else None,
            log_fn=core_log_gui,
            localize=_get_string_internal,
            on_accounted=(lambda change: changes_out.append(change)) if changes_out is not None else None,
        )
        _pipe_result = run_tagging(
            tagger, image_paths,
            thresholds=settings.get('TAG_THRESHOLDS'),
            max_tags=settings.get('MAX_TAGS_PER_CATEGORY'),
            batch_setting=settings.get('ONNX_BATCH_SIZE', 0),
            workers_setting=settings.get('ONNX_PREPROCESS_WORKERS', 0),
            onnx_threads_setting=settings.get('ONNX_THREADS', 0),
            hooks=_hooks,
            progress_cb=progress_cb, stop_checker=stop_checker,
            failed_paths=failed_paths, stats=stats,
            unsupported_reason=str(_unsupported_reason) if _unsupported_reason else None,
        )
        core_log_gui(_get_string_internal(
            "TaggerCore", "Batch_Summary",
            written=_pipe_result.written, appended=_pipe_result.appended, skipped=_pipe_result.skipped,
            unchanged=_pipe_result.unchanged, errors=_pipe_result.errors, total=_pipe_result.total), "blue")
        return _pipe_result.changes

    result = run_batch(
        image_paths,
        mode=mode,
        output_path_for=lambda path: Path(os.path.splitext(str(path))[0] + ".txt"),
        process_item=process_item,
        decision_resolver=decision_resolver,
        stop_checker=stop_checker,
        progress_cb=progress_cb,
        failed_paths=failed_paths,
        on_item_start=on_item_start,
        on_existing_skip=on_existing_skip,
        on_duplicate_skip=on_duplicate_skip,
        on_stop=on_stop,
        # REQ-C4: 進捗は各アイテムの処理が終わってから発行する（現行の「処理前」から
        # 意図的に変更。§2.3）。停止チェックの順序自体は変えない。
        progress_after_item=True,
        changes_out=changes_out,
    )
    core_log_gui(_get_string_internal(
        "TaggerCore", "Batch_Summary",
        written=result.written, appended=result.appended, skipped=result.skipped,
        unchanged=result.unchanged, errors=result.errors, total=result.total), "blue")
    return result.changes


def main(decision_resolver: Callable[[Path], OverwriteDecision] | None = None, log_gui: Callable[[str, str], None] | None = None, stop_checker: Callable[[], bool] | None = None, get_string: GetString | None = None):
    start_time = perf_counter()
    
    def core_log_gui(message: str, color: str = "black") -> None:
        if log_gui:
            log_gui(message, color)

    _get_string_internal = get_string if get_string else _get_string
    _engine_core.log_dbg(_get_string_internal("TaggerCore", "Info_Tagging_Core_Main_Start"))

    try:
        assert CONFIG_PATH.is_file(), _get_string_internal("TaggerCore", "Config_File_NotFound", CONFIG_PATH=str(CONFIG_PATH))
        # REQ-D1(b): `load_settings` へ渡すパーサは補間なしに揃える（`%` を含む
        # パスが InterpolationSyntaxError にならないように）。
        config = configparser.ConfigParser(interpolation=None)
        config.read(CONFIG_PATH, encoding='utf-8')
    except Exception as e:
        _engine_core.log_dbg(_get_string_internal("TaggerCore", "Fatal_Error_Config_Load_Failed", type_e_name=type(e).__name__, e=str(e)))
        core_log_gui(_get_string_internal("TaggerCore", "Fatal_Error_Config_Load_Failed_GUI"), "red")
        return

    app_settings = load_settings(config)

    tagger, settings_dict = setup_tagger_from_settings(app_settings, _get_string_internal)
    if not tagger or not settings_dict:
        core_log_gui(_get_string_internal("TaggerCore", "Error_Tagger_Init_Failed_GUI"), "red")
        return

    # 実効provider表示と非対応理由の表示・未検証化（ワーカー経路と同じ扱い）。
    try:
        _on_gpu = (tagger.session.get_providers() or [""])[0] == "CUDAExecutionProvider"
    except Exception:
        _on_gpu = False
    core_log_gui(_get_string_internal(
        "Workers", "TaggerThreadWorker_Provider_Gpu" if _on_gpu else "TaggerThreadWorker_Provider_Cpu"),
        "green" if _on_gpu else "black")
    _unsupported_reason = getattr(tagger, "unsupported_reason", None)
    if _unsupported_reason:
        core_log_gui(str(_unsupported_reason), "orange")
        try:
            from app_settings import update_model_verification_status
            update_model_verification_status(app_settings.model.model_id, False, _get_string_internal)
        except Exception as e:
            _engine_core.log_dbg(f"main: model unverified update failed: {e}")

    image_paths = get_image_paths_recursive(settings_dict['INPUT_DIR'])
    if not image_paths:
        _engine_core.log_dbg(_get_string_internal("TaggerCore", "Warning_No_Image_Files_Found_In_Dir", INPUT_DIR=str(settings_dict['INPUT_DIR'])))
        core_log_gui(_get_string_internal("TaggerCore", "Warning_No_Image_Files_Found_GUI"), "orange")
        return

    core_log_gui(_get_string_internal("TaggerCore", "Total_Image_Files_Found", count=len(image_paths)), "blue")
    
    try:
        process_image_loop(tagger, settings_dict, image_paths, decision_resolver, log_gui, stop_checker, _get_string_internal)
    finally:
        # 実行中に後発非対応化された場合の理由表示・未検証化（致命的例外時も含む）。
        # 推論未実施で非対応化しなかった場合は行わない。
        _late_reason = getattr(tagger, "unsupported_reason", None)
        if _late_reason and not _unsupported_reason:
            core_log_gui(str(_late_reason), "orange")
            try:
                from app_settings import update_model_verification_status
                update_model_verification_status(app_settings.model.model_id, False, _get_string_internal)
            except Exception as e:
                _engine_core.log_dbg(f"main: late unsupported unverified update failed: {e}")

    end_time = perf_counter()
    _engine_core.log_dbg(_get_string_internal("TaggerCore", "Total_Processing_Time", time=f"{end_time - start_time:.2f}"))
    core_log_gui(_get_string_internal("TaggerCore", "Tagging_Process_Complete"), "green")

if __name__ == "__main__":
    main()


class TargetMode(Enum):
    """タグ付け対象の選択方針。"""
    ALL = auto()          # 全画像
    UNPROCESSED = auto()  # .txt が存在しない画像のみ
    FAILED = auto()       # 失敗リストとの積集合
    SELECTED = auto()     # 選択中の1件のみ


TARGET_MODE_MAP: dict[str, TargetMode] = {
    "ALL": TargetMode.ALL,
    "UNPROCESSED": TargetMode.UNPROCESSED,
    "FAILED": TargetMode.FAILED,
    "SELECTED": TargetMode.SELECTED,
}


def parse_target_mode(raw: str, get_string: GetString | None = None) -> TargetMode:
    """文字列を TargetMode に変換する。不正値は ALL にフォールバックする。"""
    mode = TARGET_MODE_MAP.get(str(raw).strip().upper())
    if mode is None:
        _get_string_internal = get_string if get_string else _get_string
        _engine_core.log_dbg(_get_string_internal("TaggerCore", "Invalid_Target_Mode_Debug", raw=raw))
        return TargetMode.ALL
    return mode


def filter_target_images(
    paths: Sequence[Path],
    mode: TargetMode,
    failed_paths: Sequence[Path] = (),
    selected: Path | None = None,
) -> list[Path]:
    """TargetMode に従って対象画像を絞り込む純粋関数。

    - ALL: そのまま返す。
    - UNPROCESSED: `.txt` が存在しないものだけ返す（空ファイルも処理済み扱い）。
    - FAILED: failed_paths との積集合を入力順で返す。
    - SELECTED: selected が入力内にあれば `[selected]`、なければ `[]`。
    """
    if mode is TargetMode.UNPROCESSED:
        return [p for p in paths if not p.with_suffix(".txt").is_file()]
    if mode is TargetMode.FAILED:
        failed_set = set(failed_paths)
        return [p for p in paths if p in failed_set]
    if mode is TargetMode.SELECTED:
        if selected is not None and selected in paths:
            return [selected]
        return []
    return list(paths)
