import os
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path

# 表示名。ウィンドウタイトル・spec の exe 名・エラーダイアログ等の単一ソース。
# リポジトリ slug（update_checker.REPO）や keyring のサービス名（vlm_secrets._SERVICE）は
# 意図的にここから導出しない——表示名の変更に自動追従させてはいけない識別子
# （変えるなら vlm_secrets の旧サービス名フォールバックのような互換処理が要る）。
APP_NAME = "ImageTaggerGUI"

# Single source of truth for the app version (was previously duplicated as
# `__version__` at the top of image_tagger_gui.py). Lives here, not there,
# because main_window.py needs to read it too (for the update-notification
# check) and image_tagger_gui.py imports main_window at module level - the
# reverse import would be circular.
APP_VERSION = "2.2.0"
APP_COMPANY = "wai55555"
APP_COPYRIGHT = "Copyright (c) 2026 wai55555"


def _project_root_for_source() -> Path:
    """Return the repository/application root when source files live under ``src``.

    Frozen builds continue to use the executable directory.  Keeping this resolution in
    one place prevents moving Python modules into ``src`` from accidentally moving the
    user's config, language files, and model directories with them.
    """
    source_dir = Path(__file__).resolve().parent
    return source_dir.parent if source_dir.name.lower() == "src" else source_dir


def get_resource_dir() -> Path:
    """
    Determines the resource directory, handling PyInstaller's _internal folder.
    """
    if getattr(sys, "frozen", False):
        # For bundled apps, resources like icons might be in _internal
        exe_dir = Path(sys.executable).parent
        internal_dir = exe_dir / "_internal"
        return internal_dir if internal_dir.is_dir() else exe_dir
    return _project_root_for_source()

# --- Path Constants ---
APP_DIR_NAME = "ImageTaggerGUI"
BASE_DIR = Path(sys.executable).parent if getattr(sys, "frozen", False) else _project_root_for_source()

# RESOURCE_DIR is where bundled, non-user-editable resources are located.
# This handles PyInstaller's `_internal` folder structure.
RESOURCE_DIR = get_resource_dir()

# LANG_DIR is where user-editable translation files are located.
# It should be next to the executable.
LANG_DIR = BASE_DIR / "lang"
# When frozen, the bundled copy lives under _internal/. _seed_bundled_dir() copies it out
# to LANG_DIR on startup; this stays as the fallback if that copy could not be made.
LANG_RESOURCE_DIR = RESOURCE_DIR / "lang"

# --- 書き込み可能なユーザーデータ置き場（REQ-9.4 / U-5） -------------------------
#
# 既定は exe 隣（zip 配布）。exe 隣が書き込み不可（Program Files 配下など）の
# ときだけ、設定・ログ・VLM JSON・gpu_runtime/ をユーザー領域へ回す。
# models/ は容量が大きく再 DL も高価なので回さない（DL 時に明示エラーにする）。


def _user_data_dir() -> Path:
    """OS ごとのユーザー領域（移行はしない。新規作成のみ）。"""
    local = os.environ.get("LOCALAPPDATA")
    if local:
        return Path(local) / APP_DIR_NAME
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg) / APP_DIR_NAME
    return Path.home() / ".local" / "share" / APP_DIR_NAME


def _is_writable(directory: Path) -> bool:
    probe = directory / f".write_probe_{os.getpid()}"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe.write_text("", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False
    finally:
        try:
            if probe.exists():
                probe.unlink()
        except OSError:
            pass


WRITABLE_BASE_DIR = BASE_DIR if _is_writable(BASE_DIR) else _user_data_dir()
# 設定・ログ・VLM JSON の置き場が exe 隣から退避されたか（起動ログ・About 用）。
PATHS_REDIRECTED = WRITABLE_BASE_DIR != BASE_DIR

# User-facing paths are relative to WRITABLE_BASE_DIR（exe 隣が書けるなら同じ場所）
CONFIG_PATH = WRITABLE_BASE_DIR / "config.ini"
LOG_FILE_PATH = WRITABLE_BASE_DIR / "debug_log.txt"

# --- Model-related constants ---
MODEL_SIZE_BYTES = 1271365853
# Directory for additional (non-PixAI) tagger/captioner models, one subdirectory per model_id.
# app_settings.Paths.model_dir/model_filename remain PixAI-only legacy fields (design.md 6.9節).
# MODELS_DIR is user-writable (next to the exe) - downloaded model.onnx files land here.
MODELS_DIR = BASE_DIR / "models"
# When frozen, the hand-authored model_config.json files are bundled under RESOURCE_DIR
# (_internal/), separate from the user-writable MODELS_DIR. Non-frozen: same directory.
MODELS_RESOURCE_DIR = RESOURCE_DIR / "models"


def _log_seed_failure(src: Path, dest: Path, error: Exception) -> None:
    """同梱ファイルのシード失敗を debug log に残す（REQ-B5）。

    constants は起動時に import されるため、utils の import が循環しないよう遅延 import
    する（utils は constants の BASE_DIR を読むだけで、この時点では既に定義済み）。
    ログ自体の失敗でシードを止めてはならないので例外は握り潰す。
    """
    try:
        from utils import write_debug_log
        write_debug_log(
            f"bundled seed: failed to copy {src} -> {dest}: {type(error).__name__}: {error}"
        )
    except Exception as log_error:
        # REQ-8C.3: 握り潰さず最低限は残す（ここで再帰しないよう print は使わない）。
        print(f"bundled seed: could not log the failure ({log_error!r})")


def _seed_bundled_dir(resource_dir: Path, dest_root: Path) -> None:
    """Copy bundled files out of `_internal/` into the user-visible directory next to
    the executable.

    PyInstaller puts bundled data under `_internal/`, which users are not expected to
    open. Both models/ and lang/ are meant to be user-visible - models/ is where people
    drop manually-downloaded model files and where downloads land, and lang/ is
    documented as user-editable - so the shipped copies have to end up there.

    Only files that do not already exist are copied, so a user's edits and the multi-GB
    downloaded model.onnx are never touched. No-op when not frozen (both paths resolve
    to the same directory).
    """
    if resource_dir.resolve() == dest_root.resolve():
        return
    if not resource_dir.is_dir():
        return
    for src in resource_dir.rglob("*"):
        if not src.is_file():
            continue
        dest = dest_root / src.relative_to(resource_dir)
        if dest.exists():
            continue
        # REQ-B5: 1ファイルの失敗で残り全部（および別ディレクトリ lang/ のシード）を
        # 打ち切らない。毎起動同じ場所で止まり続けるのを防ぐため、ファイル単位で隔離する。
        # コピー方式（.part + os.replace の原子性）は変えない。
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Copy to a sibling temp file and rename into place: os.replace() is atomic on the
            # same volume, so an interrupted startup can never leave a truncated file behind.
            # A partial file would otherwise satisfy the `dest.exists()` check above forever.
            tmp = dest.with_name(dest.name + ".part")
            try:
                shutil.copy2(src, tmp)
                os.replace(tmp, dest)
            finally:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
        except (OSError, shutil.Error) as e:
            _log_seed_failure(src, dest, e)
            continue


try:
    _seed_bundled_dir(MODELS_RESOURCE_DIR, MODELS_DIR)
    # lang/ has the same _internal-vs-exe-adjacent split as models/. Without this the
    # frozen app finds no .ini at all and every string falls back to its raw key, which
    # also makes the OS-language detection look broken.
    _seed_bundled_dir(LANG_RESOURCE_DIR, LANG_DIR)
except Exception:
    # A read-only install directory must not stop the app from starting; discover_models()
    # also scans MODELS_RESOURCE_DIR directly, and LocaleManager falls back to
    # LANG_RESOURCE_DIR, so the app still works.
    pass
# PixAI's own directory lives under MODELS_DIR like every other model (unified 2026-08-31),
# but it still has no model_config.json - it stays the hardcoded pseudo-entry in
# model_registry.py, so discover_models()'s directory scan skips it and there is no
# duplicate model_combo entry.
MODEL_DIR_NAME = "pixai-tagger-v0.9"
# PixAI Tagger v1.0 lives in its own directory: its translations are clone JSON files
# and its inference config.json is downloaded by model_config.json's network.files.
# Kept separate from MODEL_DIR_NAME so v0.9's legacy path semantics stay unambiguous.
PIXAI_V1_DIR_NAME = "pixai-tagger-v1.0"
_NEW_PIXAI_DIR = MODELS_DIR / MODEL_DIR_NAME
_LEGACY_PIXAI_DIR = BASE_DIR / "pixai-tagger-v0.9-onnx"
if not (_NEW_PIXAI_DIR / "model.onnx").is_file() and (_LEGACY_PIXAI_DIR / "model.onnx").is_file():
    # An update replaces app code/assets in place but never touches a user's already-
    # downloaded 1.2GB model file sitting at the pre-migration path - silently moving it
    # would be an unnecessary risk (see task.md 2026-08-31 note), and a fresh redownload
    # is wasteful, so fall back to wherever the model actually is. Once found there,
    # everything derived from this directory (translation CSVs included) also comes
    # from there, so an existing install keeps working exactly as before until the user
    # deletes/redownloads it under the new path.
    _PIXAI_DIR = _LEGACY_PIXAI_DIR
else:
    _PIXAI_DIR = _NEW_PIXAI_DIR
MODEL_PATH = _PIXAI_DIR / "model.onnx"

# --- Calibration (batch/workers auto values) ---
# 較正材料キャッシュと保存結果は書き込み可能なユーザーデータ置き場に置く。
CALIBRATION_MATERIAL_DIR = WRITABLE_BASE_DIR / "calibration_material"
CALIBRATION_STORE_PATH = WRITABLE_BASE_DIR / "calibration.json"
# 較正を開始前に提案するのは「大規模処理」だけ。小規模処理では通知しない。
CALIBRATION_PROPOSAL_MIN_IMAGES = 500


def model_roots() -> list[Path]:
    """Model search order: user-writable models/ before the bundled resource copy."""
    return [MODELS_DIR, MODELS_RESOURCE_DIR]


def pixai_model_dir() -> Path:
    """Directory of the PixAI v0.9 pseudo entry (its model.onnx location)."""
    return MODEL_PATH.parent
MODEL_POINTER_PATH = _PIXAI_DIR / "model_pointer.txt"
TAGS_CSV_PATH = _PIXAI_DIR / "selected_tags.csv"
DOWNLOAD_URLS: Mapping[Path, str] = {
    MODEL_PATH: "https://huggingface.co/deepghs/pixai-tagger-v0.9-onnx/resolve/main/model.onnx",
    MODEL_POINTER_PATH: "https://huggingface.co/deepghs/pixai-tagger-v0.9-onnx/raw/main/model.onnx",
    TAGS_CSV_PATH: "https://huggingface.co/deepghs/pixai-tagger-v0.9-onnx/resolve/main/selected_tags.csv",
}

# --- Application settings ---
# 入出力で「画像」として扱う拡張子の唯一の定義。走査側（tagging_core /
# get_image_paths_recursive）と表示側で同じ集合を使わないと、拡張子を追加した
# ときに片方だけ対象外になる。
IMAGE_EXTENSIONS = ['.png', '.jpg', '.jpeg', '.webp']
TAGS_PER_PAGE = 16
TAGS_PER_PAGE_FOR_IMAGE = 20
MAX_LOG_LINES = 1000

# 進捗通知（progress_cb / progress_update）をバッチ全体で何回に間引くか。
# これらはクロススレッドの queued signal なので、毎画像発行するとシグナルの
# キュー投入コストが積み上がる（PR#16 レビュー指摘）。tagging / captioner / VLM の
# 3つのループで同じ値を使う必要があるため、ここに1つだけ置く。
PROGRESS_SIGNAL_BUDGET = 200

# メイン画面とグリッド画面で共有するキャプション自動保存の遅延（ミリ秒）。
# どちらの画面で編集しても同じ間隔で保存されるよう、値は1箇所に置く。
CAPTION_AUTOSAVE_DELAY_MS = 1200

# general / character の「最大タグ数」スライダーの上限。メイン画面のスライダーと
# カテゴリ別「詳細」ダイアログが同じ値を使う必要がある（片方だけ変えると、同じ
# 保存値が2画面で違う位置に見える）。
MAX_TAGS_CAP_GENERAL = 150
MAX_TAGS_CAP_CHARACTER = 10
# 1バッチで書き換えたファイルがこの数を超えたら Undo スナップショットを作らない
# （issue #10: 全ファイルの旧内容＋新内容を1つの CompositeUndoAction に抱えるとメモリを圧迫する）。
UNDO_BATCH_SNAPSHOT_LIMIT = 500

# 右パネルの縦スプリッター [viewer, bulk_actions(section[1]), log] の初期サイズ。
# tagger は現行どおり。captioner / VLM では section[1] を shared_run_block の高さへ畳み、
# 余りを viewer（キャプション編集欄）へ回す（ModelModeController._apply_model_type_ui ->
# MainWindow._rebalance_right_splitter）。
RIGHT_SPLIT_TAGGER = [400, 200, 100]
RIGHT_SPLIT_TEXT = [560, 120, 100]

# --- UI TEXT ---
MSG_WINDOW_TITLE = f"{APP_NAME} v{APP_VERSION}"

# --- Style Sheet Colors ---
STYLE_BTN_GREEN = "QPushButton { font-size: 16pt; padding: 10px; background-color: #4CAF50; color: white; }"
STYLE_BTN_BLUE = "QPushButton { font-size: 16pt; padding: 10px; background-color: #2196F3; color: white; }"
STYLE_BTN_ORANGE = "QPushButton { font-size: 16pt; padding: 10px; background-color: #FF9800; color: white; }"
STYLE_BTN_RED = "QPushButton { font-size: 16pt; padding: 10px; background-color: #F44336; color: white; }"
STYLE_LIST_ITEM_SELECTED_DARK = "QListWidget::item:selected { background-color: #1a6b9a; color: #ffffff; }"

# Light Theme Colors (current colors)
COLOR_LOG_SUCCESS_LIGHT = "#00AA00"
COLOR_LOG_ERROR_LIGHT = "#FF0000"
COLOR_LOG_INFO_LIGHT = "#0000FF"
COLOR_LOG_WARN_LIGHT = "#FF8C00"
COLOR_LOG_DEFAULT_LIGHT = "#000000"

# Dark Theme Colors (adjusted for dark background)
COLOR_LOG_SUCCESS_DARK = "#90EE90" # Light green
COLOR_LOG_ERROR_DARK = "#FF6347"  # Tomato
COLOR_LOG_INFO_DARK = "#ADD8E6"   # Light blue
COLOR_LOG_WARN_DARK = "#FFD700"   # Gold
COLOR_LOG_DEFAULT_DARK = "#FFFFFF" # White


def progress_step_for(total: int, budget: int = PROGRESS_SIGNAL_BUDGET) -> int:
    """`total` 枚の処理で、何枚ごとに進捗通知を出すかを返す。

    天井除算にする: `total // budget` だと budget+1〜2*budget-1 枚で 0 になり
    （max(1, ...) で 1 に戻され）間引きが効かない。最後の1枚は呼び出し側が必ず
    発行して N/N（完了）に到達させる。
    """
    if total <= 0:
        return 1
    return max(1, -(-total // max(1, budget)))
