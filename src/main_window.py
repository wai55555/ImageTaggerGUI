import copy
import os
import sys
import time
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from PySide6.QtCore import (
    Q_ARG,
    Q_RETURN_ARG,
    QEvent,
    QMetaObject,
    QObject,
    QPoint,
    Qt,
    QThread,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QCloseEvent,
    QDragEnterEvent,
    QDropEvent,
    QImage,
    QKeyEvent,
    QKeySequence,
    QPalette,
    QPixmap,
    QResizeEvent,
    QShortcut,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressDialog,  # noqa: F401 - resolved dynamically by startup_prompts._ui
    QPushButton,
    QSlider,
    QSplitter,
    QStackedWidget,
    QTextEdit,
    QWidget,
)
from tagger_engine.registry import (
    ModelEntry,
    config_mapping,
)
from tagger_engine.registry import (
    get_model_entry as _engine_get_model_entry,
)
from tagger_engine.registry import (
    pixai_fallback_entry as _engine_pixai_fallback_entry,
)
from tagger_engine.text_io import atomic_write_text

import app_settings  # Added import
import constants
import tag_utils
import vlm_config
from app_settings import load_config, load_settings, save_config  # Updated import
from calibration_workflow import CalibrationWorkflow
from custom_dialogs import ClickableLabel, ImageViewerDialog
from custom_widgets import PathLineEdit, TagListWidget
from grid_view_widget import GridViewWidget
from locale_manager import (
    LocaleManager,
    available_language_codes,
    normalize_language_code,
)
from model_mode_controller import ModelModeController
from settings_binding import SettingsBinding
from startup_prompts import StartupPrompts
from tag_panel import TagPanel
from tag_utils import load_pixai_v1_translation_map, load_tag_translation_map
from tagging_core import ExistingFileMode, OverwriteDecision
from ui_main_window import Ui_MainWindow
from undo_manager import (
    AddTagsAction,
    AppendTagsActionV2,
    BulkAddTagsAction,
    BulkRemoveTagsAction,
    CompositeUndoAction,
    EditCaptionAction,
    OverwriteFileAction,
    RemoveTagAction,
    UndoManager,
    UndoResult,
)
from utils import write_debug_log
from vlm_worker import VlmCaptionWorker
from worker_host import WorkerHost
from workers import (
    BulkTagWorker,
    CaptionerThreadWorker,
    DownloaderWorker,
    TaggerThreadWorker,
    TagLoader,
)

# GetUserDefaultUILanguage() の primary language ID → 言語コード。
# LCIDToLocaleName() が使えなかったときだけ使う保険なので、同梱している9言語ぶん。
_WIN_PRIMARY_LANGID_TO_CODE = {
    0x09: "en", 0x11: "ja", 0x07: "de", 0x0c: "fr",
    0x12: "ko", 0x0a: "es", 0x19: "ru", 0x04: "zh",
}
# 中国語だけは primary language ID では簡体字／繁体字が決まらないので
# sublanguage ID（上位ビット）で分ける。1=TW, 2=CN, 3=HK, 4=SG, 5=MO。
_WIN_CHINESE_SUBLANG_TO_CODE = {
    0x01: "zh_TW", 0x02: "zh_CN", 0x03: "zh_TW", 0x04: "zh_CN", 0x05: "zh_TW",
}

# 翻訳マップの再試行を打ち切ったあと、もう一度だけ試すまでの間隔（秒）。
# スタンプは「有無＋mtime」しか見ないので、mtime を変えずに読めるように戻った
# ケース（ロック解除など）を拾うための二重の保険。短くしすぎると壊れた配信物で
# 全量読込が頻発する。
_TAG_MAP_RETRY_COOLDOWN_SECONDS = 60.0


def _os_language_raw() -> str:
    """OS の UI 言語を、正規化前の生のタグ（`ja-JP` / `zh_TW` 等）で返す。"""
    if sys.platform == "win32":
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            # GetUserDefaultUILanguage returns a LANGID, e.g. 0x0411 for ja-JP.
            lang_id = kernel32.GetUserDefaultUILanguage()
            # LCIDToLocaleName は "ja-JP" / "zh-TW" のような BCP-47 名を返す。
            # 自前の LANGID 表では地域が落ちるため、中国語の簡体字／繁体字を
            # 区別できない（zh.ini は存在しない）。まずこちらを使う。
            buffer = ctypes.create_unicode_buffer(85)  # LOCALE_NAME_MAX_LENGTH
            if kernel32.LCIDToLocaleName(lang_id, buffer, len(buffer), 0) and buffer.value:
                return buffer.value
            primary = lang_id & 0x3FF
            if primary == 0x04:
                return _WIN_CHINESE_SUBLANG_TO_CODE.get(lang_id >> 10, "zh")
            return _WIN_PRIMARY_LANGID_TO_CODE.get(primary, "")
        except Exception as e:
            write_debug_log(f"Failed to get OS language via ctypes: {e}")

    # Non-Windows (macOS, Linux), or Windows if ctypes failed.
    # locale.getdefaultlocale() is more reliable in bundled apps than QLocale
    # as it doesn't depend on the QApplication instance's state.
    # 地域まで含めた値をそのまま返す（以前はここで '_' の前だけを取っており、
    # zh_CN / zh_TW が存在しない "zh" に潰れていた）。
    try:
        import locale
        lang_code, _ = locale.getdefaultlocale()
        return lang_code or ""
    except (ImportError, ValueError, IndexError) as e:
        write_debug_log(f"Failed to get OS language via locale: {e}")
        return ""
# 退避スレッドの置き場は worker_host へ移した（REQ-6.1）。既存の参照名は
# モジュール属性として再公開する（下の __getattr__）。
# 更新チェックのリリースページを開くのに使う（実装は startup_prompts）。
# 既存テストが main_window.webbrowser.open を差し替えるため、ここでも束縛する。
import webbrowser  # noqa: F401

import worker_host


def __getattr__(name):
    """Phase 6: 退避リスト関連は worker_host が正本（既存の参照を壊さない）。"""
    if name in {"_detached_threads", "detached_thread_count",
                "wait_for_detached_threads", "_prune_detached_threads"}:
        return getattr(worker_host, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_os_language() -> str:
    """OS の UI 言語を、実在する翻訳ファイルの言語コードへ正規化して返す。

    戻り値は必ず `lang/<code>.ini` が存在するコード（見つからなければ "en"）。
    この値は初回起動時に config.ini へ保存され、以後の起動でも使われるため、
    存在しないコードを返すと利用者はずっと英語表示のままになる。
    """
    raw = _os_language_raw()
    codes = available_language_codes(constants.LANG_DIR, constants.LANG_RESOURCE_DIR)
    normalized = normalize_language_code(raw, codes)
    write_debug_log(f"OS language '{raw}' resolved to '{normalized}'")
    return normalized

class StoppableWorker(Protocol): # type: ignore
    """A protocol for worker objects that have a thread-safe stop() method."""
    def stop(self) -> None:
        ...

# --- Main Window ---

def _folder_identity(path: str | Path) -> tuple[int, int] | None:
    """Return (st_dev, st_ino) for an existing folder, or None if unavailable."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    try:
        dev = int(st.st_dev)
        ino = int(st.st_ino)
    except (AttributeError, TypeError, ValueError):
        return None
    if ino == 0:
        return None
    return (dev, ino)


def _same_input_dir(path: str | Path,
                    loaded_identity: tuple[int, int] | None) -> bool:
    """Compare a path with the identity recorded when the list was loaded.

    A path containing ``..`` after a symlink/junction may resolve differently
    from its lexical normalization, so fail open for it. Missing identity also
    fails open and reloads instead of suppressing an uncertain update.
    """
    if ".." in Path(path).parts:
        return False
    if loaded_identity is None:
        return False
    current = _folder_identity(path)
    return current is not None and current == loaded_identity


class MainWindow(QMainWindow):
    """Main application window for image tagging."""
    # --- UI Elements ---
    central_widget: QStackedWidget
    main_view_widget: QWidget
    grid_view_widget: GridViewWidget
    splitter: QSplitter
    image_list: TagListWidget
    right_vertical_splitter: QSplitter
    input_line: PathLineEdit
    grid_view_button: QPushButton
    image_label: ClickableLabel
    tag_display_grid: QGridLayout
    tag_grid_container: QWidget
    caption_text_edit: QTextEdit
    task_combo: QComboBox
    image_tag_prev_page_btn: QPushButton
    image_tag_next_page_btn: QPushButton
    add_single_tag_line: QLineEdit
    add_single_tag_button: QPushButton
    run_button: QPushButton
    loading_label: QLabel
    tag_button_grid: QGridLayout
    language_combo: QComboBox
    model_combo: QComboBox
    existing_mode_combo: QComboBox
    target_mode_combo: QComboBox
    caption_placement_widget: QWidget
    caption_placement_group: QButtonGroup
    caption_placement_buttons: dict[str, QPushButton]
    prev_page_btn: QPushButton
    next_page_btn: QPushButton
    add_tag_line: QLineEdit
    add_tag_button: QPushButton
    add_tag_line_append: QLineEdit
    add_tag_button_append: QPushButton
    log_output: QTextEdit
    undo_button: QPushButton
    redo_button: QPushButton
    bulk_delete_group: QWidget
    bulk_add_group: QWidget
    tagger_config_block: QWidget
    shared_run_block: QWidget
    category_settings_button: QPushButton
    # Phase 2（R21-1）で錠の対象に加えた GPU トグル（生成は ui_main_window）。
    use_gpu_check: QCheckBox

    # --- Signals ---
    request_overwrite_check = Signal(str, str)
    _request_worker_stop = Signal() # Signal to request workers to stop
    
    def __init__(self, startup_settings=None):
        super().__init__()
        self._startup_settings = startup_settings

        self._initialize_settings_and_locale()
        self._initialize_state()
        
        self.ui = Ui_MainWindow()
        self.ui.setup_ui(self)
        
        # REQ-8B.5 / R16-6: アプリレベルの Undo/Redo ショートカット。Phase 3 の
        # 意味論（3 値・処理中は不可）は _perform_undo/_perform_redo 側が持つ。
        for sequence, handler in (
                (QKeySequence.StandardKey.Undo, self._perform_undo),
                (QKeySequence.StandardKey.Redo, self._perform_redo),
                (QKeySequence("Ctrl+Shift+Z"), self._perform_redo)):
            QShortcut(QKeySequence(sequence), self).activated.connect(handler)

        self.language_combo.currentIndexChanged.connect(self.toggle_tag_language)
        self.model_combo.currentIndexChanged.connect(self._on_model_combo_changed)
        self.task_combo.currentIndexChanged.connect(self._on_task_combo_changed)

        self._apply_image_list_selection_style()
        self._install_event_filters()

        write_debug_log(self.locale_manager.get_string("MainWindow", "MainWindow_Init_Complete"))

        QTimer.singleShot(0, self.initial_load)

    def _initialize_settings_and_locale(self):
        """Loads configuration and initializes the localization manager."""
        config = load_config()
        self.settings = load_settings(config)
        self._config_load_broken = app_settings.config_load_was_broken()
        if (self._startup_settings is not None
                and getattr(self._startup_settings.vlm,
                            "custom_connections_seeded", False)):
            # Keep the one-time seed marker even when the first save was skipped
            # because config.ini was unreadable.
            self.settings.vlm.custom_connections_seeded = True

        if not self.settings.language_code:
            os_lang = get_os_language()
            self.settings.language_code = os_lang
            # Do not replace a broken config.ini with defaults during startup;
            # the normal save path will persist this value after repair.
            if not app_settings.config_load_was_broken():
                save_config(self.settings)

        # 保存済みの「ライブ一覧で確認したVLMモデルID」をプロセス内カタログへ戻す。
        # is_vlm_model_id() の判定が再起動を跨いで一致し、明示的に選んだ経路が
        # 黙って別経路へ差し替わらないようにする（260922 レビュー指摘）。
        vlm_config.restore_discovered_vlm_ids(self.settings.vlm)

        self.locale_manager = LocaleManager(self.settings.language_code, constants.LANG_DIR, constants.LANG_RESOURCE_DIR)
        app_settings.set_get_string_func(self.locale_manager.get_string) # Add this line
        write_debug_log(self.locale_manager.get_string("MainWindow", "Application_Startup"))

        self._is_dark_theme = QApplication.palette().color(QPalette.ColorRole.Window).lightness() < 128
        self._log_color_map = self._get_log_color_map()
        
    def _initialize_state(self):
        """Initializes all state variables for the main window."""
        self._is_shutting_down = False # Flag to prevent race conditions on close
        # Thread and worker management
        self._tagger_thread: QThread | None = None
        self._tagger_worker: TaggerThreadWorker | CaptionerThreadWorker | VlmCaptionWorker | None = None
        self._vlm_settings_dialog = None
        self._download_thread: QThread | None = None
        self._downloader_worker: DownloaderWorker | None = None
        # 更新チェックと GPU ダウンロードのスレッド/ワーカー/進捗ダイアログは
        # StartupPrompts が自前で持つ（生成も終了時の停止もそちらが担当する）。
        self._bulk_tag_thread: QThread | None = None
        self._bulk_tag_worker: BulkTagWorker | None = None
        self.tag_thread: QThread | None = None
        self.tag_worker: TagLoader | None = None

        # UI State variables
        self._all_tags: list[tuple[str, int]] = []
        self._current_page: int = 0  # For bulk tag view
        self._current_image_tags: list[str] = []
        self._current_image_tag_page: int = 0
        self._original_image_pixmap: QPixmap | None = None
        # REQ-8B.5 / R16-5: 表示中の画像パス（同じ画像の二重読み込みを避ける）。
        self._displayed_image_path: Path | None = None
        # 画像一覧が実際に反映しているフォルダ。入力欄／設定は textChanged で先に
        # 変わるため、切替を中止したときに戻す先としてここを持つ（所有者を増やさない:
        # 「一覧が示しているフォルダ」はこの 1 箇所だけが決める）。
        self._loaded_input_dir: str | None = None
        self._loaded_input_identity: tuple[int, int] | None = None
        self.tag_buttons: list[QPushButton] = []
        self.tag_buttons_for_image: list[QPushButton] = []

        # Processing State variables
        self._is_downloading = False
        self._is_bulk_deleting = False 
        # ASK セッション中に「常に〜」が選ばれたときの上書き先。タギング開始ごとに
        # None へリセットされ、config.ini の保存値は変更しない（spec.md 1.3節）。
        self._session_mode_override: ExistingFileMode | None = None
        # ワーカーからの進捗通知を GUI へ反映した最後の時刻（issue #10: 毎画像反映すると固まる）。
        self._progress_last_shown_at: float = 0.0
        # 直近の一括バッチで失敗した入力画像パス。次回「失敗のみ」実行の対象。
        # セッション内のみ保持し、フォルダ変更で破棄、再起動は跨がない
        # （260903_vlm-gap-fix.md todo 5）。1枚テストは batch_failed を出さないので上書きされない。
        self._batch_failed_paths: list[Path] = []

        # Timers and Dialogs
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(100)
        # Autosave for the caption editor: commit ~1.2s after the last keystroke so the
        # edit is persisted and the Undo button lights up without waiting for focus-out.
        self._caption_save_timer = QTimer(self)
        self._caption_save_timer.setSingleShot(True)
        self._caption_save_timer.setInterval(constants.CAPTION_AUTOSAVE_DELAY_MS)
        self._caption_save_timer.timeout.connect(self._save_current_caption)
        self.loading_timer: QTimer | None = None
        self.loading_state = 0
        self._sliders: dict[str, tuple[QSlider, QLabel]] = {}
        # Set True while pushing model-default / dialog values into the main sliders so
        # their valueChanged handler doesn't mis-flag those as user edits ("touched").
        self._suppress_slider_touch: bool = False
        # True の間はスライダーの値変更で設定を保存しない（プログラム的同期。
        # REQ-5.5 / R7-6）。
        self._suppress_slider_save: bool = False
        # False while a download/tagging run holds the UI lock; consulted by
        # _update_undo_redo_buttons so a mid-run action push cannot re-enable Undo.
        self._controls_enabled: bool = True
        # 直近に適用した text_ui（captioner / VLM）状態。None は未適用。
        # _rebalance_right_splitter がモード切替時だけ縦割当を組み替えるための差分基準。
        self._last_text_ui: bool | None = None
        self._category_settings_dialog: QDialog | None = None
        self._calibration_dialog = None
        self._image_viewer_dialog: ImageViewerDialog | None = None
        
        
        # Undo/Redo Manager
        self.undo_manager = UndoManager(max_history=50)

        # Consolidates all model-switch side effects (design.md 6.8節).
        self._model_mode = ModelModeController(self)
        # 起動時プロンプト（GPU 導入提案・更新チェック）の判定と状態（REQ-6.2）。
        self._startup = StartupPrompts(self)
        # タグ表示・編集パネル（REQ-6.4）。処理中判定の正本は WorkerHost にある。
        self._tag_panel = TagPanel(self)
        # スライダー同期・touched・設定保存（REQ-6.3）。
        self._settings_binding = SettingsBinding(self)
        # スレッド・ワーカーの生成/停止/後始末（REQ-6.1）。
        self._workers = WorkerHost(self)
        # 較正（バッチ/ワーカー自動値）の実行と進行管理。
        self._calibration_workflow = CalibrationWorkflow(self)
        self._calibration_workflow.progress.connect(self._on_calibration_progress)
        self._calibration_workflow.finished.connect(self._on_calibration_finished)
        self._calibration_pending_start = False
        # Snapshot of settings/target captured when the user accepts the
        # pre-run calibration proposal; used when the pending run resumes after
        # calibration (even if the input folder changed while cancelling).
        self._calibration_pending_snapshot = None
        self._pending_start_snapshot = None
        # GPU checkbox download flow: (kind, previous onnx_device) while waiting.
        self._gpu_checkbox_pending_download: tuple[str, str] | None = None
        
        self.tag_translation_map: dict[str, list[str]] = {}
        # REQ-4.7 / R31-1: 翻訳 CSV の「正本」が現れたかを判定するためのスタンプ。
        self._tag_map_stamp: tuple[tuple[bool, float], ...] | None = None
        # 空マップが返ったスタンプ（同じ状態で無制限に再試行しないための記録）。
        self._tag_map_retry_stamp: tuple[tuple[bool, float], ...] | None = None
        # 空振りが続いて再試行を打ち切ったスタンプ。
        self._tag_map_abandoned_stamp: tuple[tuple[bool, float], ...] | None = None
        # 打ち切った時刻（monotonic）。クールダウン経過後に 1 回だけ再試行する。
        self._tag_map_abandoned_at: float | None = None
        # キャプション編集欄が最後にロード／保存した内容（REQ-4.3 の dirty 判定）。
        self._caption_loaded_text: str = ""
        # タグ表示言語の正本は TagPanel が持つ（コンボは表示専用）。
        self._current_caption_image_path: Path | None = None

        # Tag cache for hover highlight feature
        self._tag_cache: dict[str, set[str]] = {}

        # Constants
        self._tag_button_min_width = 100
        self._tag_button_min_height = 25

    def _report_runtime_prepare_failure(self) -> None:
        """起動入口の prepare_runtime 失敗理由を GUI ログに出す。

        入口時点ではログ注入前で理由が debug ログにしか残らなかったため、
        記録された理由（``prepare_failure_reason``）を起動直後の GUI ログで
        知らせる。CPU で動き続けること自体は従来どおり（起動は止めない）。
        """
        try:
            from tagger_engine import providers as onnx_providers
        except ImportError:
            return
        reason = onnx_providers.prepare_failure_reason()
        if not reason:
            return
        write_debug_log(f"runtime prepare failed: {reason}")
        self.update_log(self.locale_manager.get_string(
            "Gpu", "Runtime_Fallback_Log", reason=reason), "orange")

    def _report_storage_location(self) -> None:
        """REQ-9.4 / U-5: 設定・ログの保存先が exe 隣か退避先かを 1 行で知らせる。"""
        write_debug_log(
            f"storage base: {constants.WRITABLE_BASE_DIR} "
            f"(redirected={constants.PATHS_REDIRECTED}, exe-adjacent={constants.BASE_DIR})")
        if constants.PATHS_REDIRECTED:
            self.update_log(self.locale_manager.get_string(
                "MainWindow", "Info_Storage_Redirected",
                path=str(constants.WRITABLE_BASE_DIR)), "orange")

    def _report_vlm_config_problems(self) -> None:
        """REQ-4.2: 壊れた VLM JSON を「黙って空」にしない（起動時の GUI ログ）。"""
        problems = vlm_config.load_problems()
        if not problems:
            return
        names = ", ".join(sorted(problems))
        write_debug_log(f"vlm config problems: {problems}")
        self.update_log(self.locale_manager.get_string(
            "Vlm", "Config_Broken_Log", names=names), "red")

    def initial_load(self):
        """Performs the initial loading of images and tags after the main window is shown."""
        self._report_storage_location()
        self._report_runtime_prepare_failure()
        self._report_vlm_config_problems()
        # REQ-8: capture the stamp BEFORE loading. If a clone changes while the map is
        # being read, the post-load state must not be recorded as "already applied" -
        # the next refresh has to see the difference and reload.
        self._tag_map_stamp = self._shared_tag_csv_stamp()
        self.tag_translation_map = self._load_shared_tag_translation_map()
        # REQ-8D.1 / R16-1: config 由来の存在しないフォルダを作り直さない。
        self.reload_image_list(create_missing=False)
        self.reload_tags_only()
        self._update_undo_redo_buttons()
        # Apply the persisted model's full UI state exactly as if it had just been picked
        # from the combo: tagger<->captioner layout, character-tag control visibility,
        # this model's recommended threshold defaults, and the run/download button state.
        # Without this, launching with a captioner (Florence-2) persisted shows the tagger
        # UI (no caption box / task selector), and the threshold sliders keep whatever
        # global value was last saved instead of the selected model's own defaults.
        self._model_mode.on_model_changed(self._current_model_entry())
        self._maybe_prompt_gpu_setup()
        # Called after the GPU prompt returns (its QMessageBox.exec() is synchronous),
        # so the update check's worker thread isn't even started until the user has
        # answered it. The update dialog itself is shown later from the worker's
        # finished slot, which additionally waits out any modal still open (e.g. the
        # GPU download progress) - see _show_update_prompt.
        self._maybe_prompt_update_check()

    def _load_shared_tag_translation_map(self) -> dict[str, list[str]]:
        """Load PixAI's shared translations; tags without a match stay in English.

        REQ-6: the v0.9 CSV map stays the base (it also covers every non-PixAI model),
        then the v1.0 clone map overrides only slots that actually translated the tag.
        A v1.0 slot that fell back to English must not erase a v0.9 translation.
        """
        mapping = load_tag_translation_map(constants.MODEL_PATH.parent,
                                           constants.MODELS_DIR / constants.MODEL_DIR_NAME,
                                           constants.MODELS_RESOURCE_DIR / constants.MODEL_DIR_NAME)
        v1_mapping = load_pixai_v1_translation_map(
            constants.MODELS_DIR / constants.PIXAI_V1_DIR_NAME,
            constants.MODELS_RESOURCE_DIR / constants.PIXAI_V1_DIR_NAME,
        )
        for tag, translations in v1_mapping.items():
            existing = mapping.get(tag)
            if existing is None:
                mapping[tag] = list(translations)
                continue
            for slot, value in enumerate(translations):
                # `tag` is the normalized English key, so a value equal to it is the
                # English fallback slot, not a translation (REQ-6). Compare without
                # case/underscore/spacing so "Krita (medium)" (a clone cell left in
                # English) does not overwrite a real v0.9 translation.
                if self._is_v1_english_fallback(value, tag):
                    continue
                if slot < len(existing):
                    existing[slot] = value
                else:
                    existing.append(value)
        return mapping

    @staticmethod
    def _is_v1_english_fallback(value: str, english_tag: str) -> bool:
        """True when a v1.0 cell is just the English tag in another spelling."""
        def normalize(text: str) -> str:
            # Collapse every whitespace run (full-width included) as well as `_`, so
            # "Krita  (medium)" / "Krita_(medium)" both count as the English tag.
            return tag_utils.normalize_tag_whitespace(text.replace("_", " ")).casefold()

        return normalize(value) == normalize(english_tag)

    @staticmethod
    def _path_stamp(path: Path) -> tuple[bool, float]:
        """Existence + mtime, used by the composite translation-map stamp (REQ-8)."""
        try:
            return (True, path.stat().st_mtime) if path.is_file() else (False, 0.0)
        except OSError:
            return (False, 0.0)

    def _shared_tag_csv_stamp(self) -> tuple[tuple[bool, float], ...]:
        """Stamp every file whose appearance/update must trigger a map reload.

        REQ-8: the v0.9 CSV is no longer enough. After a v1.0 model download completes
        in the same session, config.json / meta / manifest appear under the v1.0
        directory and the map has to be rebuilt without restarting the app.
        """
        # load_tag_translation_map() searches these directories in order for
        # `selected_tags.csv` AND the per-language `selected_tags_<lang>.csv`. Every file
        # it may read belongs in the stamp: a language CSV that is not covered here can
        # be replaced without the reload check noticing.
        v09_dirs = (
            constants.MODEL_PATH.parent,
            constants.MODELS_DIR / constants.MODEL_DIR_NAME,
            constants.MODELS_RESOURCE_DIR / constants.MODEL_DIR_NAME,
        )
        paths: list[Path] = []
        for directory in dict.fromkeys(v09_dirs):  # 重複除去（順序は保つ）
            paths.append(directory / "selected_tags.csv")
            paths.extend(
                directory / f"selected_tags_{locale}.csv"
                for locale in tag_utils._TRANSLATION_LANGUAGE_SUFFIXES
            )
        for root in (constants.MODELS_DIR, constants.MODELS_RESOURCE_DIR):
            v1_dir = root / constants.PIXAI_V1_DIR_NAME
            paths.extend((
                v1_dir / "config.json",
                v1_dir / "config.i18n.meta.json",
                v1_dir / "config.i18n.delivery-manifest.json",
            ))
            # A repaired/replaced clone must also be picked up, not only the download
            # completion files (the clones are read by the same loader).
            paths.extend(
                v1_dir / f"config.{locale}.json"
                for locale in tag_utils._TRANSLATION_LANGUAGE_SUFFIXES
            )
        return tuple(self._path_stamp(path) for path in paths)

    def _load_shared_tag_translation_map_with_retry(
        self, stamp: tuple[tuple[bool, float], ...]
    ) -> dict[str, list[str]] | None:
        """Load the shared map for `stamp`, sharing one retry budget per file state.

        Both reload entry points use this (the periodic refresh and the model switch),
        so a delivery that keeps coming back empty is read at most twice in a row per
        file state no matter which entry point tries first. After that the state is
        abandoned and only retried once per cooldown window.

        Returns None when the read produced nothing: the caller must then keep the
        current map. `_tag_map_stamp` is left unchanged in that case so the next call
        retries; after the second empty result the stamp is recorded as abandoned
        instead, which stops the reload from running after every batch. A read that was
        itself the cooldown retry goes straight back to abandoned, so one window costs
        exactly one read.
        """
        was_abandoned = self._tag_map_abandoned_stamp == stamp
        previous_stamp = self._tag_map_stamp
        # Capture before loading, so a clone that changes during the load is picked up
        # by the next refresh.
        self._tag_map_stamp = stamp
        new_map = self._load_shared_tag_translation_map()
        if new_map:
            self._tag_map_retry_stamp = None
            self._tag_map_abandoned_stamp = None
            self._tag_map_abandoned_at = None
            return new_map
        if was_abandoned or self._tag_map_retry_stamp == stamp:
            # Either the same state already produced an empty map twice, or this read
            # was the one retry the cooldown allowed. Both mean the delivery is broken
            # rather than momentarily unreadable: stop re-reading the whole delivery
            # after every batch and restart the quiet period.
            self._tag_map_stamp = stamp
            self._tag_map_retry_stamp = None
            self._tag_map_abandoned_stamp = stamp
            self._tag_map_abandoned_at = time.monotonic()
            write_debug_log(
                "tag translations: the shared map is still empty after retrying the "
                "same files; pausing reload attempts until a file changes or the "
                f"{_TAG_MAP_RETRY_COOLDOWN_SECONDS:.0f}s retry cooldown expires"
            )
        else:
            self._tag_map_stamp = previous_stamp
            self._tag_map_retry_stamp = stamp
        return None

    def _tag_map_retry_due(self) -> bool:
        """True when an abandoned file state may be retried (slow retry).

        The stamp only covers existence + mtime, so a file that becomes readable again
        without touching mtime (a released lock, a restored copy that kept timestamps)
        would otherwise never be re-read. Retrying on a cooldown keeps the cost bounded
        per state instead of re-reading a broken delivery after every batch.
        """
        if self._tag_map_abandoned_at is None:
            return False
        return time.monotonic() - self._tag_map_abandoned_at >= _TAG_MAP_RETRY_COOLDOWN_SECONDS

    def _tag_map_needs_reload(
        self, stamp: tuple[tuple[bool, float], ...], *, force: bool = False
    ) -> bool:
        """True when the shared map has to be (re)read for `stamp`.

        One predicate for every reload entry point: a file state that was never applied
        or no longer matches, a lost map, and a state whose retry budget is spent. An
        abandoned state is only retried once the cooldown has elapsed, which is what
        keeps a broken delivery from being re-parsed after each batch.

        `force` re-reads an up-to-date state (the post-download path), but it does not
        override the cooldown: an abandoned state already came back empty for these
        very files, so another read could not produce anything new and would extend the
        quiet period by pushing the deadline forward.
        """
        if self._tag_map_stamp != stamp:
            return True
        if self._tag_map_abandoned_stamp == stamp:
            return self._tag_map_retry_due()
        if self._tag_map_retry_stamp == stamp:
            # A forced load that came back empty with an already-applied stamp left the
            # current (non-empty) map in place. Without this, the periodic refresh would
            # treat the map as up to date and never retry the transient failure.
            return True
        if force:
            return True
        return not self.tag_translation_map

    def _refresh_shared_tag_translation_map(self, *, force: bool = False) -> bool:
        """REQ-4.7 / R31-1: 翻訳の正本が現れた／更新されたときだけ読み直す。

        以前は「マップが空のときだけ」再読込していたため、フォールバック先の
        非空マップが入っていると、ワーカーが最優先ディレクトリへ取得した
        selected_tags.csv がそのセッション中ずっと反映されなかった。
        読み直しの判断は正本ファイルのスタンプ（有無＋mtime）で行う（NFR-4）。
        """
        stamp = self._shared_tag_csv_stamp()
        if not self._tag_map_needs_reload(stamp, force=force):
            return False
        new_map = self._load_shared_tag_translation_map_with_retry(stamp)
        if new_map is None:
            return False
        self.tag_translation_map = new_map
        self.display_current_tag_page()
        self._display_image_tag_page()
        self.grid_view_widget.set_tag_display_language(
            self._tag_panel._tag_display_language, self.tag_translation_map)
        return True

    def _maybe_prompt_gpu_setup(self):
        return self._startup._maybe_prompt_gpu_setup()

    def _maybe_prompt_update_check(self):
        return self._startup._maybe_prompt_update_check()

    @Slot(object)
    def _on_update_check_finished(self, info):
        return self._startup._on_update_check_finished(info)

    def _show_update_prompt(self, info):
        return self._startup._show_update_prompt(info)

    def _start_gpu_runtime_download(self, kind: str = "cuda"):
        return self._startup._start_gpu_runtime_download(kind)

    def _cancel_gpu_runtime_download(self):
        return self._startup._cancel_gpu_runtime_download()

    def _on_gpu_dl_progress_destroyed(self):
        return self._startup._on_gpu_dl_progress_destroyed()

    @Slot(int, float, float)
    def _on_gpu_runtime_progress(self, percent: int, done_mb: float, total_mb: float):
        return self._startup._on_gpu_runtime_progress(percent, done_mb, total_mb)

    @Slot(bool)
    def _on_gpu_runtime_finished(self, ok: bool):
        result = self._startup._on_gpu_runtime_finished(ok)
        pending = self._gpu_checkbox_pending_download
        self._gpu_checkbox_pending_download = None
        if pending is not None and not ok:
            _kind, previous = pending
            if self.settings.behavior.onnx_device != previous:
                self.settings.behavior.onnx_device = previous
                self.save_current_config()
                write_debug_log(
                    f"use_gpu download failed/cancelled; restored onnx_device={previous}")
            self._set_gpu_checkbox_silent(False)
            return result
        self._sync_gpu_checkbox_with_runtime()
        return result

    def _apply_image_list_selection_style(self):
        """ダークモード時にファイルリストの選択色を見やすい色に上書きする。"""
        if self._is_dark_theme:
            self.image_list.setStyleSheet(constants.STYLE_LIST_ITEM_SELECTED_DARK)

    def _install_event_filters(self):
        """Installs event filters on widgets to intercept specific key presses."""
        # Intercept Ctrl+Up/Down on QLineEdit widgets to prevent event propagation
        self.add_single_tag_line.installEventFilter(self)
        self.add_tag_line.installEventFilter(self)
        self.add_tag_line_append.installEventFilter(self)
        self.caption_text_edit.installEventFilter(self)
        self.caption_text_edit.textChanged.connect(self._caption_save_timer.start)

    def _reset_folder_state(self) -> None:
        """前フォルダの編集状態・対象・キャッシュを破棄する（REQ-4.5 / R7-8）。

        早期 return の経路（フォルダ作成失敗・画像 0 件）でも呼ぶ。先に未保存の
        キャプションを確定してから捨てる（REQ-4.3。書く先は「前の」画像なので、
        切替後の対象には影響しない）。
        """
        if self._save_current_caption():
            self._caption_save_timer.stop()
            self._current_caption_image_path = None
            self._caption_loaded_text = ""
            self.caption_text_edit.blockSignals(True)
            self.caption_text_edit.clear()
            self.caption_text_edit.blockSignals(False)
        else:
            # 保存できなかった編集は捨てない（対象パスも残し、原因を直して再試行できる）。
            write_debug_log("_reset_folder_state: caption could not be saved; keeping the edit")
        self._all_tags = []
        self._current_image_tags = []
        self._current_image_tag_page = 0
        self._tag_cache = {}
        self.grid_view_widget.update_tag_cache(self._tag_cache)
        self._display_image_tag_page()
        self.display_current_tag_page()

    def reload_image_list(self, auto_select_path: str | None = None,
                          create_missing: bool = True):
        """Reloads the list of images from the input directory.

        REQ-8D.1 / R16-1: 起動時（config 由来のパス）は `create_missing=False` で呼び、
        存在しないフォルダを黙って作り直さない（手入力側の拒否と揃える）。
        """
        self.image_label.setPixmap(QPixmap()) # Explicitly clear pixmap
        input_dir_path = Path(self.settings.paths.input_dir)
        self._loaded_input_dir = None
        self._loaded_input_identity = None
        self.image_list.clear()
        self.image_label.setText(self.locale_manager.get_string("MainWindow", "Loading_Image_List"))

        if not create_missing and not input_dir_path.is_dir():
            self.update_log(self.locale_manager.get_string(
                "MainWindow", "Input_Folder_Not_Found"), "orange")
            self.image_label.setText(self.locale_manager.get_string(
                "MainWindow", "Input_Folder_Not_Found"))
            self._reset_folder_state()
            return
        if not self._ensure_input_dir_exists(input_dir_path):
            # REQ-4.5 / R7-8: 切替に失敗しても前フォルダの状態を残さない。
            self._reset_folder_state()
            return

        # Only mark the folder as loaded after the directory check succeeds; a
        # missing/creation-failed path must remain retryable by Enter.
        self._loaded_input_dir = str(input_dir_path)
        self._loaded_input_identity = _folder_identity(input_dir_path)
        write_debug_log(self.locale_manager.get_string("MainWindow", "Reloading_Image_List", input_dir_path=input_dir_path))
        image_paths = self._get_image_paths(input_dir_path)

        if not image_paths:
            self.image_label.setText(self.locale_manager.get_string("MainWindow", "Image_Files_Not_Found"))
            self.update_log(self.locale_manager.get_string("MainWindow", "Warning_No_Image_Files_Found", input_dir_path_name=input_dir_path.name), "orange")
            # REQ-4.5 / R7-8:「画像なし」と編集可能状態を共存させない。
            self._reset_folder_state()
            return
            
        selected_item = self._populate_image_list(image_paths, auto_select_path)
            
        if not selected_item and self.image_list.count() > 0:
            selected_item = self.image_list.item(0)
        
        if selected_item:
            self.image_list.setCurrentItem(selected_item)
            # Schedule the image loading to ensure the widget is sized correctly.
            # Re-fetch the current item at fire time instead of capturing selected_item
            # in the closure: if reload_image_list() runs again before this timer fires
            # (e.g. a fast-failing tagging run completes within 100ms), image_list.clear()
            # deletes the underlying C++ object and the captured reference goes dangling.
            QTimer.singleShot(100, lambda: self._load_and_fit_image(self.image_list.currentItem()))
        else:
            self._clear_image_display()

        self._build_tag_cache()
        self.update_log(self.locale_manager.get_string("MainWindow", "List_Updated_Total_Images", count=len(image_paths)), "blue")

    def _ensure_input_dir_exists(self, path: Path) -> bool:
        """Checks if the input directory exists, creating it if necessary. Returns True on success."""
        if not path.is_dir():
            try:
                path.mkdir(parents=True, exist_ok=True)
                self.update_log(self.locale_manager.get_string("MainWindow", "Info_Input_Folder_Created", input_dir_path_name=path.name), "blue")
                return True
            except Exception as e:
                self.update_log(self.locale_manager.get_string("MainWindow", "Error_Input_Folder_Creation_Failed", input_dir_path_name=path.name, e=e), "red")
                self.image_label.setText(self.locale_manager.get_string("MainWindow", "Input_Folder_Not_Found"))
                return False
        return True

    def _get_image_paths(self, base_path: Path) -> list[Path]:
        """Recursively finds all image files in the given directory.

        REQ-8A.4 / R12-4: 拡張子ごとに rglob を繰り返さず 1 周の走査で絞る。
        結果の集合と順序は従来どおり（拡張子で絞ってからソート）。大文字拡張子の
        一致規則は従来の glob と同じ（Windows は大小無視、それ以外は厳密）。
        """
        case_sensitive = os.name != "nt"
        extensions = set(constants.IMAGE_EXTENSIONS)
        if case_sensitive:
            def _matches(path: Path) -> bool:
                return path.suffix in extensions
        else:
            lowered = {ext.lower() for ext in extensions}

            def _matches(path: Path) -> bool:
                return path.suffix.lower() in lowered
        paths: list[Path] = []
        try:
            # os.walk は 1 周の走査でディレクトリとファイル名を一緒に返すため、
            # rglob("*") + is_file()（エントリごとの stat）より大幅に速い。
            for dirpath, _dirnames, filenames in os.walk(base_path):
                for name in filenames:
                    candidate = Path(dirpath) / name
                    if _matches(candidate):
                        paths.append(candidate)
        except OSError as e:
            write_debug_log(f"_get_image_paths: scan failed for {base_path}: {e}")
            return []
        return sorted(paths)

    def _populate_image_list(self, paths: list[Path], auto_select: str | None) -> QListWidgetItem | None:
        """Adds image paths to the list widget and determines which item to select."""
        selected_item = None
        input_dir = Path(self.settings.paths.input_dir)
        for path in paths:
            relative_path = str(path.relative_to(input_dir))
            item = QListWidgetItem(path.name)
            item.setData(Qt.ItemDataRole.UserRole + 1, relative_path)
            self.image_list.addItem(item)
            
            if auto_select and (path.name == auto_select or relative_path == auto_select):
                 selected_item = item
        
        if not selected_item and self.image_list.count() > 0:
            selected_item = self.image_list.item(0)
        
        return selected_item

    def reload_tags_only(self, preserve_page: bool = False):
        """Reloads the aggregated tag list for bulk editing asynchronously."""
        if self._is_text_output_mode():
            # Bulk tag aggregation comma-splits every .txt file; running it on free-text
            # captions would shred sentences into meaningless fragments (design.md 1.4節).
            # The bulk add/delete UI is hidden in caption mode anyway (spec.md 8.3節).
            return

        # 再読込前のページは完了時に引数で渡す（属性への退避をやめ、読み込み中の
        # ページ変更や古い完了通知と混線しない形にする）。
        saved_page = self._current_page if preserve_page else None

        if self.tag_thread and self.tag_thread.isRunning():
            old_thread, old_worker = self.tag_thread, self.tag_worker
            # Stop the existing thread gracefully
            if old_worker:
                old_worker.stop()
                # 古いスレッドのシグナルを切断して二重発火・混線を防ぐ
                # （REQ-6.6(b) / R8-1: tags_loaded だけでなく finished も切る）。
                # tags_loaded 側は引数を捕捉した lambda を繋ぐため個別切断ができず、
                # このシグナルの接続は全て外す（繋ぐのはこの完了スロットだけ）。
                try:
                    old_worker.tags_loaded.disconnect()
                except (RuntimeError, TypeError):
                    pass
                try:
                    old_worker.finished.disconnect(self._on_tag_loader_finished)
                except (RuntimeError, TypeError):
                    pass
            old_thread.quit()
            if not self._wait_for_tagger_thread_stop(old_thread, timeout=1.0):
                # U-6: terminate() は使わない（読み取り専用のローダなので自然終了を待てる）。
                # 参照はモジュール変数が持ち、終了後に破棄する。
                write_debug_log("tag loader did not stop in time; detaching without terminate()")
                self._detach_running_thread(old_thread, old_worker)
            else:
                old_thread.deleteLater()
                if old_worker:
                    old_worker.deleteLater()
            self.tag_thread = None
            self.tag_worker = None
        
        input_dir_path = Path(self.settings.paths.input_dir)
        if not input_dir_path.is_dir():
            return

        self.loading_label.setText(self.locale_manager.get_string("Constants", "Loading_Tag_List"))
        self._set_bulk_controls_enabled(False)
        
        self.tag_thread = QThread()
        self.tag_worker = TagLoader(input_dir_path, self.locale_manager.get_string)
        self.tag_worker.moveToThread(self.tag_thread)
        
        self.tag_thread.started.connect(self.tag_worker.run)
        self._tag_loader_saved_page = saved_page
        self.tag_worker.tags_loaded.connect(self._on_tags_loaded)
        self.tag_worker.finished.connect(self._on_tag_loader_finished)
        
        if self.loading_timer is None:
            self.loading_timer = QTimer(self)
            self.loading_timer.timeout.connect(self._animate_loading_label)

        self.tag_thread.start()
        self.loading_timer.start(100)
    
    @Slot(object)
    def _on_tags_loaded(self, tags) -> None:
        """Handle the loader result on the GUI thread with its saved page."""
        saved_page = getattr(self, "_tag_loader_saved_page", None)
        self._update_bulk_tag_buttons(tags, saved_page)
        self._tag_loader_saved_page = None

    def _load_and_fit_image(self, item: QListWidgetItem | None):
        """Loads the image and its tags for the selected list item."""
        if item is None:
            self._clear_image_display()
            return

        image_path = Path(self.settings.paths.input_dir) / item.data(Qt.ItemDataRole.UserRole + 1)
        
        if not image_path.is_file():
            self._clear_image_display()
            self.image_label.setText(self.locale_manager.get_string("MainWindow", "File_Not_Found", image_relative_path=image_path.name))
            return
        
        try:
            image = QImage(str(image_path))
            if image.isNull():
                raise ValueError("Failed to load QImage")
            
            pixmap = QPixmap.fromImage(image)
            self._original_image_pixmap = pixmap
            self._displayed_image_path = image_path
            
            scaled_pixmap = pixmap.scaled(
                self.image_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            self.image_label.setPixmap(scaled_pixmap)
            
            self._load_image_tags(image_path)
            
            if self._image_viewer_dialog and self._image_viewer_dialog.isVisible():
                self.show_enlarged_image()
        except Exception as e:
            write_debug_log(self.locale_manager.get_string("MainWindow", "Image_Load_Error_Debug", image_path=image_path, e=e))
            self._clear_image_display()
            self.image_label.setText(self.locale_manager.get_string("MainWindow", "Image_Display_Error", image_relative_path=image_path.name, e=e))

    def _load_image_tags(self, image_path: Path, preserve_page: bool = False):
        """Loads tags (tag mode) or the raw .txt into the text editor (captioner / VLM mode)."""
        if self._is_text_output_mode():
            self._load_caption_for_image(image_path)
            return

        txt_path = image_path.with_suffix('.txt')
        tag_content = ""
        if txt_path.is_file():
            try:
                tag_content = txt_path.read_text(encoding='utf-8').strip()
            except Exception as e:
                self.update_log(self.locale_manager.get_string("MainWindow", "Error_Tag_File_Load_Failed", e=e, txt_path_name=txt_path.name), "red")
        
        self._current_image_tags = [tag.strip() for tag in tag_content.split(',') if tag.strip()]
        
        if preserve_page:
            # タグ数変化に応じてページ番号をクランプする
            total_pages = self._get_total_image_tag_pages()
            self._current_image_tag_page = min(self._current_image_tag_page, total_pages - 1)
        else:
            self._current_image_tag_page = 0
        
        self._display_image_tag_page()

    def _load_caption_for_image(self, image_path: Path) -> None:
        """Captioner mode: load the .txt file as free text, no comma-splitting (design.md 8.5節)."""
        same_path = self._current_caption_image_path == image_path
        # Commit any edit still pending in the debounce window for the PREVIOUS image
        # before its path/content is replaced, otherwise the edit is silently lost.
        if (self._current_caption_image_path is not None and not same_path
                and not self._save_current_caption()):
            # 保存できないまま別画像の内容で置き換えると編集が失われる。
            write_debug_log(
                f"_load_caption_for_image: keeping the unsaved caption instead of "
                f"loading {image_path.name}")
            return
        txt_path = image_path.with_suffix('.txt')
        content = ""
        if txt_path.is_file():
            try:
                content = txt_path.read_text(encoding='utf-8')
            except Exception as e:
                self.update_log(self.locale_manager.get_string("MainWindow", "Error_Tag_File_Load_Failed", e=e, txt_path_name=txt_path.name), "red")
        # REQ-4.3 / R12-5: 同じパスの再ロード（リサイズ等）で未保存の編集を
        # ファイル内容で上書きしない。dirty でなければ外部変更を拾う。
        if same_path and self.caption_text_edit.toPlainText() != self._caption_loaded_text:
            return
        self._current_caption_image_path = image_path
        self._caption_save_timer.stop()
        self.caption_text_edit.blockSignals(True)
        self.caption_text_edit.setPlainText(content)
        self.caption_text_edit.blockSignals(False)
        self._caption_loaded_text = content

    def _save_current_caption(self) -> bool:
        """Saves caption_text_edit's content back to the currently loaded image's .txt file.

        Returns True when there is nothing left to write (saved, unchanged, or not in
        caption mode) and False when the content could not be persisted, so callers can
        keep the user's text instead of discarding it (REQ-4.1 / NFR-11).
        """
        self._caption_save_timer.stop()
        if not self._is_text_output_mode():
            return True
        image_path = self._current_caption_image_path
        if image_path is None:
            return True
        txt_path = image_path.with_suffix('.txt')
        new_text = self.caption_text_edit.toPlainText()
        # 未編集の欄でディスクを上書きしない（ワーカーが書いた生成結果を、画面の
        # 再読込より先に閉じた場合でも失わない）。
        if new_text == self._caption_loaded_text:
            return True
        existed_before = txt_path.is_file()
        old_text = ""
        if existed_before:
            try:
                old_text = txt_path.read_text(encoding='utf-8')
            except Exception as e:
                # REQ-4.1 / NFR-11: 読めない既存内容を「空だった」として上書きしない。
                # Undo 記録も作らない（old_text="" で積むと Undo が元を破壊する）。
                write_debug_log(
                    f"caption save skipped: existing .txt is unreadable "
                    f"({txt_path.name}: {type(e).__name__}: {e})")
                self.update_log(self.locale_manager.get_string(
                    "MainWindow", "Error_Tag_File_Load_Failed", e=e,
                    txt_path_name=txt_path.name), "red")
                return False
        if new_text == old_text:
            self._caption_loaded_text = new_text
            return True
        try:
            # REQ-2.3: 一時ファイル + os.replace で原子的に（REQ-2.7 の (iii) 段）。
            atomic_write_text(txt_path, new_text, fsync=False, verify=False)
            write_debug_log(self.locale_manager.get_string("MainWindow", "Caption_Saved", txt_path_name=txt_path.name))
        except Exception as e:
            self.update_log(self.locale_manager.get_string("MainWindow", "Error_Caption_Save_Failed", txt_path_name=txt_path.name, e=e), "red")
            return False
        self._caption_loaded_text = new_text
        self.undo_manager.push(EditCaptionAction(
            file_path=txt_path, old_text=old_text, new_text=new_text, file_existed_before=existed_before))
        self._update_undo_redo_buttons()
        return True

    @Slot(int)
    def _on_existing_mode_changed(self, index: int):
        """既存ファイルの扱いを設定へ即時反映し、既存の保存フローで永続化する
        （spec.md 6.1節）。"""
        mode = self.existing_mode_combo.itemData(index)
        if not mode or mode == self.settings.behavior.existing_file_mode:
            return
        self.settings.behavior.existing_file_mode = mode
        self.save_current_config()
        write_debug_log(f"existing_file_mode -> {mode}")

    @Slot(int)
    def _on_target_mode_changed(self, index: int):
        """一括処理の対象選択（すべて / 未生成のみ / 失敗のみ / 選択画像のみ）を
        設定へ即時反映し、既存の保存フローで永続化する（260903_vlm-gap-fix.md todo 5）。
        実行中の判定は開始時スナップショットなので、走行中は combo をロックする。"""
        mode = self.target_mode_combo.itemData(index)
        if not mode or mode == self.settings.behavior.target_mode:
            return
        self.settings.behavior.target_mode = mode
        self.save_current_config()
        write_debug_log(f"target_mode -> {mode}")

    @Slot()
    def _on_caption_placement_changed(self, button=None):
        """生成キャプションの挿入位置（前に追加 / 後に追加 / 上書き）を保存する。
        QButtonGroup が排他なので、押されたボタンだけが checked のまま残る。"""
        if button is None:
            button = self.caption_placement_group.checkedButton()
        if button is None:
            return
        placement = button.property("placement")
        if not placement or placement == self.settings.caption.placement:
            return
        self.settings.caption.placement = placement
        self.save_current_config()
        write_debug_log(f"caption placement -> {placement}")

    def _is_text_output_mode(self) -> bool:
        """出力が自由テキストになるモード = ローカル captioner か「VLM接続を使う」。
        タグボタン一覧やタグ集計をこのモードで動かすと自然文をカンマで刻んでしまう。"""
        try:
            if self._current_model_entry().model_type == "captioner":
                return True
        except Exception:
            pass
        return bool(self.settings.vlm.enabled)

    @Slot(bool)
    def _on_use_vlm_toggled(self, checked: bool):
        """「VLM接続を使う」トグル。選択中モデルの種別（tagger / captioner）とは独立で、
        ON のときローカルモデルの代わりにネットワーク VLM で生成する。出力形式は VLM
        プロンプト次第（既定は詳細キャプション。タグ列も可）。"""
        checked = bool(checked)
        if checked == self.settings.vlm.enabled:
            return
        # Save while the OLD output mode is still active.  Disabling VLM first can make
        # _save_current_caption() decide that this is a tagger view and silently discard
        # an edit still waiting in the debounce timer.
        self._save_current_caption()
        self.settings.vlm.enabled = checked
        self.save_current_config()
        write_debug_log(f"use_vlm -> {checked}")
        self.vlm_settings_button.setVisible(checked)
        self.vlm_single_test_button.setVisible(checked)
        # タグ欄 <-> テキスト欄など UI 表示を更新。モデル自体は変わっていないので、
        # カテゴリ既定値や captioner の既定タスクを再シード＆永続化しない（R33-1）。
        self._model_mode.on_model_changed(self._current_model_entry(), seed_defaults=False)

    @staticmethod
    def _gpu_components_ready_for_kind(kind: str) -> bool:
        """Whether the installed runtime components can provide ``kind``."""
        try:
            from tagger_engine import providers as OP

            if kind == "cuda":
                import onnxruntime

                if "CUDAExecutionProvider" not in set(onnxruntime.get_available_providers()):
                    return False
                return bool(OP.gpu_runtime_ready(provider_name="CUDAExecutionProvider"))
            if kind == "directml":
                return bool(OP.gpu_runtime_ready(provider_name="DmlExecutionProvider"))
        except Exception as exc:  # noqa: BLE001 - probe failures mean unavailable
            write_debug_log(f"gpu: component readiness probe failed for {kind!r}: {exc!r}")
        return False

    def _gpu_checkbox_kind(self) -> str:
        kind = ""
        try:
            kind = str(self.use_gpu_check.property("gpu_kind") or "")
        except RuntimeError:
            kind = ""
        if kind not in ("cuda", "directml"):
            current = str(self.settings.behavior.onnx_device or "").lower()
            kind = current if current in ("cuda", "directml") else "cuda"
        return kind

    def _set_gpu_checkbox_silent(self, checked: bool) -> None:
        try:
            self.use_gpu_check.blockSignals(True)
            try:
                self.use_gpu_check.setChecked(bool(checked))
            finally:
                self.use_gpu_check.blockSignals(False)
        except (AttributeError, RuntimeError):
            pass

    def _sync_gpu_checkbox_with_runtime(self) -> None:
        try:
            checkbox = self.use_gpu_check
            if not hasattr(checkbox, "isChecked"):
                return
            kind = self._gpu_checkbox_kind()
            device = str(self.settings.behavior.onnx_device or "auto").lower()
            desired = bool(
                device != "cpu" and self._gpu_components_ready_for_kind(kind))
            if checkbox.isChecked() != desired:
                self._set_gpu_checkbox_silent(desired)
        except (AttributeError, RuntimeError):
            pass

    def _confirm_gpu_component_download(self, _kind: str) -> bool:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(self.locale_manager.get_string(
            "Gpu", "Checkbox_Download_Title"))
        box.setText(self.locale_manager.get_string(
            "Gpu", "Checkbox_Download_Body"))
        download_btn = box.addButton(
            self.locale_manager.get_string("Gpu", "Prompt_Download"),
            QMessageBox.ButtonRole.AcceptRole)
        box.addButton(
            self.locale_manager.get_string("Gpu", "Download_Cancel"),
            QMessageBox.ButtonRole.RejectRole)
        box.exec()
        accepted = box.clickedButton() is download_btn
        box.deleteLater()
        return accepted

    def _apply_gpu_device_choice(self, new_device: str, *, checked: bool) -> None:
        if new_device == self.settings.behavior.onnx_device:
            return
        self.settings.behavior.onnx_device = new_device
        self.save_current_config()
        write_debug_log(f"use_gpu -> {checked} (onnx_device={new_device})")
        if not checked:
            return
        # 種別切替（コア差し替えが要る）は再起動するまで効かないことを表示する。
        try:
            from tagger_engine import providers as _op_prepared

            _prepared_kind = _op_prepared._prepared_kind_state()
        except (ImportError, AttributeError):
            _prepared_kind = None
        # cpu起動時は _prepared_kind が None（差し替え未実施）なので、
        # そのままONにしてもコア差し替えが走らない＝再起動が必要、と案内する。
        if _prepared_kind != new_device:
            self.update_log(self.locale_manager.get_string(
                "Gpu", "Runtime_Kind_Restart_Log", kind=new_device), "orange")

    def _on_use_gpu_toggled(self, checked: bool):
        """GPU利用チェックボックスの ON/OFF を設定へ反映する。

        ON 時に GPU コンポーネントが未導入ならダウンロード確認を出し、承諾で
        既存のダウンロード経路へ進む。拒否時はチェックを外した状態へ戻す。
        OFF は従来どおり onnx_device を cpu にして保存する。
        """
        checked = bool(checked)
        kind = self._gpu_checkbox_kind()
        if not checked:
            self._gpu_checkbox_pending_download = None
            self._apply_gpu_device_choice("cpu", checked=False)
            return
        if not self._gpu_components_ready_for_kind(kind):
            if not self._confirm_gpu_component_download(kind):
                self._set_gpu_checkbox_silent(False)
                return
            previous_device = str(getattr(self.settings.behavior, "onnx_device", "auto") or "auto")
            self._gpu_checkbox_pending_download = (kind, previous_device)
            self._apply_gpu_device_choice(kind, checked=True)
            self._start_gpu_runtime_download(kind)
            return
        self._gpu_checkbox_pending_download = None
        self._apply_gpu_device_choice(kind, checked=True)

    @Slot()
    def _open_vlm_settings(self):
        """VLM 設定ダイアログを開く（260901_VLM_design.md 6.3節）。"""
        from vlm_settings_dialog import VlmSettingsDialog
        if self._vlm_settings_dialog is not None and self._vlm_settings_dialog.isVisible():
            self._vlm_settings_dialog.raise_()
            return
        self._vlm_settings_dialog = VlmSettingsDialog(self.settings, self.locale_manager.get_string, self)
        self._vlm_settings_dialog.finished.connect(lambda _=0: setattr(self, "_vlm_settings_dialog", None))
        self._vlm_settings_dialog.show()

    @Slot()
    def _run_vlm_single_test(self):
        """選択画像1枚で実際に VLM 生成し、結果を編集欄へ出しつつ .txt へも保存する
        （既存ファイルの扱い・挿入位置は一括処理と同じ設定に従う。2026-09 ユーザー決定）。"""
        if self._is_processing():
            self.update_log(self.locale_manager.get_string("MainWindow", "Busy_Processing_Active"), "orange")
            return
        current_item = self.image_list.currentItem()
        if not current_item:
            self.update_log(self.locale_manager.get_string("Vlm", "Error_No_Selected_Image"), "red")
            return
        rel = current_item.data(Qt.ItemDataRole.UserRole + 1)
        selected_path = Path(self.settings.paths.input_dir) / rel

        # ASK/overwrite decisions belong to a batch session and must not leak into
        # the independent single-image test.
        self._session_mode_override = None
        self._cleanup_tagger_thread()
        self._update_ui_for_processing(True, 'tagging')
        self._tagger_thread = QThread()
        self._tagger_worker = VlmCaptionWorker(
            self._settings_snapshot(), self._make_decision_requester(), self.locale_manager.get_string,
            selected_file_path=selected_path, single_test=True)
        self._tagger_worker.moveToThread(self._tagger_thread)
        self._tagger_worker.log_message.connect(self.update_log)
        self._tagger_worker.single_test_result.connect(self._on_vlm_single_test_result)
        self._tagger_worker.batch_completed.connect(self._on_batch_completed)
        self._tagger_worker.finished.connect(self._on_tagger_finished)
        # worker.finished はメインスレッドの後処理だけでなく、実行スレッド自身も
        # 終了させる。後処理側の cleanup だけに任せると、正常終了でも「残存スレッド
        # の終了を待っています...」が通常ログへ残る。
        self._tagger_worker.finished.connect(self._tagger_thread.quit)
        self._tagger_thread.started.connect(self._tagger_worker.run_captioning)
        self._tagger_thread.start()

    @Slot(str, str, str)
    def _on_vlm_single_test_result(self, caption: str, connection_display: str, model_id: str):
        """1枚テストの結果をキャプション編集欄へ表示する（結果は一括処理と同じ経路で.txtへ保存される）。"""
        self.update_log(self.locale_manager.get_string(
            "Vlm", "Test_Result_Header", conn=connection_display, model=model_id), "green")
        if hasattr(self, "caption_text_edit"):
            # REQ-4.4 / R7-9: プログラム的な表示で自動保存タイマーを武装させない。
            # 保存はワーカーが同じ内容で既に行っている。
            self.caption_text_edit.blockSignals(True)
            self.caption_text_edit.setPlainText(caption)
            self.caption_text_edit.blockSignals(False)
            self._caption_loaded_text = caption

    @Slot(int)
    def _on_task_combo_changed(self, index: int):
        """Persists the selected Florence-2 caption detail level (spec.md 8.2節)."""
        task_key = self.task_combo.itemData(index)
        if not task_key or task_key == self.settings.caption.task:
            return
        self.settings.caption.task = task_key
        self.save_current_config()

    def _clear_image_display(self):
        """Clears the image viewer and tag display."""
        self.image_label.clear()
        self.image_label.setText(self.locale_manager.get_string("MainWindow", "Image_Not_Selected"))
        self._original_image_pixmap = None
        self._displayed_image_path = None
        self._current_image_tags = []
        self._current_image_tag_page = 0
        self._display_image_tag_page()
        # Drop the caption editor state too - otherwise a pending edit would later be
        # written back to a file from the old folder / no-longer-selected image.
        # 保存できなかった編集は消さない（対象パスごと残し、原因を直して再試行できる）。
        if self._save_current_caption():
            self._caption_save_timer.stop()
            self._current_caption_image_path = None
            self._caption_loaded_text = ""
            self.caption_text_edit.blockSignals(True)
            self.caption_text_edit.clear()
            self.caption_text_edit.blockSignals(False)
        else:
            write_debug_log("_clear_image_display: caption could not be saved; keeping the edit")
        if self._image_viewer_dialog:
            self._image_viewer_dialog.close()

    def _update_bulk_tag_buttons(self, all_tags: list[tuple[str, int]], saved_page: int | None = None):
        return self._tag_panel._update_bulk_tag_buttons(all_tags, saved_page)

    def _tag_display_grid_dims(self) -> tuple[int, int]:
        return self._tag_panel._tag_display_grid_dims()

    def _get_image_tags_per_page(self) -> int:
        return self._tag_panel._get_image_tags_per_page()

    def _get_total_image_tag_pages(self) -> int:
        return self._tag_panel._get_total_image_tag_pages()

    # ヘルパーメソッドを追加（クラス内に追加してください）
    def _get_translation_index(self, language: str) -> int:
        return self._tag_panel._get_translation_index(language)

    def display_current_tag_page(self):
        return self._tag_panel.display_current_tag_page()
        
    def _display_image_tag_page(self):
        return self._tag_panel._display_image_tag_page()

    @Slot(int)
    def toggle_tag_language(self, index: int):
        return self._tag_panel.toggle_tag_language(index)

    # 処理中かどうかの判定の正本は WorkerHost._is_processing() にある
    # （REQ-2.2 / REQ-2.7 / NFR-9）。ここは従来の呼出し側のための委譲に留める。
    def _is_processing(self) -> bool:
        """True while a run that can write .txt files is active."""
        return self._workers._is_processing()

    def _update_ui_for_processing(self, is_running: bool, process_type: str):
        """Updates UI elements based on whether a process is starting or stopping."""
        if is_running:
            style = constants.STYLE_BTN_RED
            if process_type == 'tagging':
                text = self.locale_manager.get_string("Constants", "Stop_Tagging_Process")
            else: # downloading
                text = f"{self.locale_manager.get_string('Constants', 'Stop_Button_Text')} (0%)"
            
            self._set_main_controls_enabled(False)
        else:
            self._set_main_controls_enabled(True)
            self._check_model_status_and_update_ui()
            return

        self.run_button.setStyleSheet(style)
        self.run_button.setText(text)
        self.run_button.setEnabled(True)

    def _set_main_controls_enabled(self, enabled: bool):
        """Enables or disables main UI controls during processing."""
        if not enabled:
            # Commit a pending caption edit before locking the editor, so it isn't lost
            # (and can't race the worker that is about to rewrite the same .txt).
            self._save_current_caption()
        self._controls_enabled = enabled
        self.input_line.setEnabled(enabled)
        self.grid_view_button.setEnabled(enabled)
        self.image_list.setEnabled(enabled)
        # Locked during a download/tagging run: switching models mid-run would repoint
        # settings/UI away from the model the active worker is using. Also stays disabled
        # while "Use VLM connection" is on - the local model is not in play then.
        self.model_combo.setEnabled(enabled and not self.settings.vlm.enabled)
        self.task_combo.setEnabled(enabled)
        # The active worker already captured EXISTING_FILE_MODE / CAPTION_PLACEMENT at
        # start; changing them mid-run has no effect on this run but is immediately
        # persisted to config.ini, silently changing the default for the next run
        # (PR#16 review). Lock them the same way model_combo/task_combo are locked.
        self.existing_mode_combo.setEnabled(enabled)
        # 対象選択も開始時スナップショットなので走行中はロックする。
        self.target_mode_combo.setEnabled(enabled)
        self.caption_placement_widget.setEnabled(enabled)
        if hasattr(self, "use_vlm_check"):
            self.use_vlm_check.setEnabled(enabled)
            self.vlm_settings_button.setEnabled(enabled)
            # 走行中は1枚テストも押せないようにする（設定ボタンと同じ理由）。
            self.vlm_single_test_button.setEnabled(enabled)
        # The worker rewrites the same .txt files, so every path that can also write them
        # has to be locked: the main caption box, the grid-view cells, Undo/Redo,
        # the single-tag add row, the displayed tag chips and the GPU toggle.
        self.caption_text_edit.setEnabled(enabled)
        self.grid_view_widget.set_editing_enabled(enabled)
        # R25-1: 単体タグ追加の入力欄とボタン
        self.add_single_tag_line.setEnabled(enabled)
        self.add_single_tag_button.setEnabled(enabled)
        # R19-6: 表示中画像のタグチップ（新規生成分は _display_image_tag_page が
        # 現在の錠状態で作る。ここでは既に存在する分を追従させる）。
        for button in self.tag_buttons_for_image:
            button.setEnabled(enabled)
        # R21-1: GPU トグルは実行中のワーカーの provider を変えないが、設定を
        # 書き換えるので同じ錠に入れる。
        if hasattr(self, "use_gpu_check"):
            self.use_gpu_check.setEnabled(enabled)
        if hasattr(self, "calibration_button"):
            self.calibration_button.setEnabled(enabled)
        self.undo_button.setEnabled(enabled and self.undo_manager.can_undo())
        self.redo_button.setEnabled(enabled and self.undo_manager.can_redo())
        if enabled:
            # Rebuild the grid's Undo/Redo state from the history, not from the buttons.
            self.grid_view_widget.update_undo_redo_buttons(
                self.undo_manager.can_undo(), self.undo_manager.can_redo(),
                self.undo_manager.get_undo_description(), self.undo_manager.get_redo_description())
        self._set_bulk_controls_enabled(enabled)

    def _set_bulk_controls_enabled(self, enabled: bool):
        """Enables or disables bulk action controls."""
        for button in self.tag_buttons:
            button.setEnabled(enabled)
        self.add_tag_button.setEnabled(enabled)
        self.add_tag_button_append.setEnabled(enabled)
        self.add_tag_line.setEnabled(enabled)
        self.add_tag_line_append.setEnabled(enabled)

    def _rebalance_right_splitter(self, text_ui: bool) -> None:
        """モデル種別／VLM トグルで text_ui（captioner / VLM）が変わったときだけ、右パネルの
        縦スプリッターの割当を組み替える。毎回呼んでも実際に切り替わったときしか動かないので、
        利用者が手でドラッグしたサイズを踏み潰さない。サイズ定数は constants に集約
        （ui_main_window の初期 setSizes と同じ出所）。"""
        if text_ui == self._last_text_ui:
            return
        self._last_text_ui = text_ui
        sp = getattr(self, "right_vertical_splitter", None)
        if sp is None:
            return
        if text_ui:
            # section[1] は shared_run_block の高さに固定し、伸縮は viewer(0) と log(2) が受ける。
            sp.setStretchFactor(1, 0)
            sp.setSizes(constants.RIGHT_SPLIT_TEXT)
        else:
            sp.setStretchFactor(1, 2)
            sp.setSizes(constants.RIGHT_SPLIT_TAGGER)

    def closeEvent(self, event: QCloseEvent):
        """Handles the window closing event to save settings and stop threads gracefully."""
        self._is_shutting_down = True
        write_debug_log("DEBUG: closeEvent triggered. _is_shutting_down = True")
        # REQ-4.3 / R4-4: 終了時も自動保存のデバウンス中身を取りこぼさない。
        # 保存に失敗しても終了は妨げない（NFR-12）が、失敗はログに残す。
        if not self._save_current_caption():
            write_debug_log("closeEvent: caption could not be saved")
        self.grid_view_widget.flush_pending_edits()
        self.save_current_config()

        threads_to_stop: list[tuple[QThread | None, StoppableWorker | None]] = [ # type: ignore
            (self._download_thread, self._downloader_worker),
            (self._tagger_thread, self._tagger_worker),
            (self._bulk_tag_thread, self._bulk_tag_worker),
            (self.tag_thread, self.tag_worker)
        ]

        # First, request all running threads to stop by calling their thread-safe stop() method
        for thread, worker in threads_to_stop:
            if thread and thread.isRunning():
                write_debug_log(f"DEBUG: closeEvent: Requesting worker {type(worker).__name__} in thread {thread} to stop.")
                if worker and hasattr(worker, 'stop'):
                    # This is a cross-thread method call, but it is safe
                    # because the worker's stop() method is thread-safe.
                    write_debug_log(f"DEBUG: closeEvent: Calling stop() on worker {type(worker).__name__}.")
                    worker.stop()
                    write_debug_log(f"DEBUG: closeEvent: Returned from stop() on worker {type(worker).__name__}.")
                write_debug_log(f"DEBUG: closeEvent: Calling quit() on thread {thread}.")
                thread.quit()

        # 更新チェックと GPU ダウンロードは StartupPrompts が自分の系統を止めて待つ
        self._startup.stop_all()
        # 実行中の較正（子プロセス監督を含む）も停止して待つ。
        self._calibration_workflow.stop_all()

        # Now, wait for them to finish
        for thread, worker in threads_to_stop:
            if thread and thread.isRunning():
                write_debug_log(f"DEBUG: closeEvent: Waiting for thread {thread} to finish...")
                # REQ-6.6(a)（U-6）: terminate() は使わない。processEvents を挟む待機で
                # GUI スレッドを生かしたままにすると、待機中のワーカーが張る
                # BlockingQueuedConnection（上書き確認ブリッジ）も処理できるため、
                # 「確認したのにデッドロックする」窓も塞がる（R8-2）。
                if self._wait_for_tagger_thread_stop(thread, timeout=5.0):
                    write_debug_log(f"DEBUG: closeEvent: Thread {thread} finished gracefully.")
                else:
                    write_debug_log(
                        f"DEBUG: closeEvent: Thread {thread} did not finish in time; "
                        "detaching without terminate()")
                    self._detach_running_thread(thread, worker)

        # 退避済みスレッド（_cleanup_tagger_thread が5秒待っても終わらず手放した分）も
        # ここで待つ。closeEvent が列挙していなかったため、稼働中のまま破棄されて
        # プロセスがクラッシュしうる状態だった（260922 レビュー指摘）。
        # 待ちきれなくても terminate はしない: 参照はモジュール変数が持ち続けるので、
        # 破棄されてクラッシュすることはない。
        if not worker_host.wait_for_detached_threads(5000):
            write_debug_log(
                "DEBUG: closeEvent: detached thread(s) outlived the wait; "
                "references are kept for the remaining process lifetime")

        write_debug_log("DEBUG: closeEvent: Proceeding with application close.")
        super().closeEvent(event)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Filters events from watched objects (e.g., QLineEdit, QPushButton)."""
        if event.type() == QEvent.Type.KeyPress:
            assert isinstance(event, QKeyEvent)
            # Check if the event is from one of our QLineEdit widgets
            if watched in (self.add_single_tag_line, self.add_tag_line, self.add_tag_line_append):
                if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                    if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down):
                        # REQ-8B.5 / R16-10: オートリピートも 1 回ずつ移動させる。
                        delta = -1 if event.key() == Qt.Key.Key_Up else 1
                        self.navigate_image_list(delta)
                        return True # Event handled, stop further processing
        
        # Handle right-click on tag buttons
        elif event.type() == QEvent.Type.MouseButtonRelease:
            from PySide6.QtGui import QMouseEvent
            assert isinstance(event, QMouseEvent)
            if event.button() == Qt.MouseButton.RightButton:
                # Check if this is a tag button
                if isinstance(watched, QPushButton) and watched.property("original_tag"):
                    tag_name = watched.property("original_tag")
                    self._copy_tag_to_clipboard(tag_name)
                    return True # Event handled

        elif event.type() == QEvent.Type.Enter:
            if isinstance(watched, QPushButton) and watched.property("original_tag"):
                tag_name = watched.property("original_tag")
                self._highlight_files_for_tag(tag_name)
                return False

        elif event.type() == QEvent.Type.Leave:
            if isinstance(watched, QPushButton) and watched.property("original_tag"):
                self._clear_highlight()
                return False

        elif event.type() == QEvent.Type.FocusOut:
            if watched is self.caption_text_edit:
                self._save_current_caption()
                return False

        # Pass the event on to the parent class if not handled
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event: QKeyEvent):
        """Handles global key presses for the main window (when not on a specific widget)."""
        super().keyPressEvent(event)




    # ホイールを自分で消費する（＝画像ナビに使わせない）ウィジェット。
    # REQ-8B.5 / R16-9: スライダーやフォーカス中のコンボ・入力欄の上で回したときに
    # 画像が切り替わらないようにする。
    _WHEEL_CONSUMING_TYPES = (
        QSlider, QComboBox, QAbstractSpinBox, QTextEdit, QLineEdit, QListWidget,
    )

    def _wheel_target_consumes(self, event: QWheelEvent) -> bool:
        widget = self.childAt(event.position().toPoint())
        while widget is not None and widget is not self:
            if isinstance(widget, self._WHEEL_CONSUMING_TYPES):
                return True
            widget = widget.parentWidget()
        focus = QApplication.focusWidget()
        return (focus is not None
                and isinstance(focus, self._WHEEL_CONSUMING_TYPES)
                and self.isAncestorOf(focus))

    def wheelEvent(self, event: QWheelEvent):
        write_debug_log(f"DEBUG: wheelEvent - angleDelta: {event.angleDelta().y()}")
        """Handles mouse wheel events for image navigation."""
        if self.image_list.geometry().contains(event.position().toPoint()):
             super().wheelEvent(event)
             return
        if self._wheel_target_consumes(event):
             super().wheelEvent(event)
             return
        
        # If cursor is elsewhere, perform global navigation.
        if event.angleDelta().y() > 0:
            self.navigate_image_list(-1)
        elif event.angleDelta().y() < 0:
            self.navigate_image_list(1)
        event.accept()
    
    @Slot()
    def select_image_item(self, item: QListWidgetItem | None):
        write_debug_log(f"DEBUG: select_image_item - item: {item.text() if item else None}")
        """Slot for when the current image in the list changes.

        REQ-8B.5 / R16-5: itemClicked だけでなく currentItemChanged でも呼ぶ。
        キーボードやプログラム的な選択変更でも表示中画像が追随する。同じ画像を
        二重に読み込まないよう、表示中のパスと一致したら何もしない。
        """
        if item is None:
            return
        image_path = Path(self.settings.paths.input_dir) / item.data(Qt.ItemDataRole.UserRole + 1)
        if image_path == self._displayed_image_path and self._original_image_pixmap is not None:
            return
        self._clear_highlight()
        self._load_and_fit_image(item)

    @Slot(str, str)
    def _handle_folder_drop(self, folder_path: str, file_to_select: str | None = None):
        write_debug_log(f"DEBUG: _handle_folder_drop - folder_path: {folder_path}, file_to_select: {file_to_select}")
        """Handles the logic for when a folder is dropped or selected."""
        # U-1（REQ-2.5）: フォルダ切替は書き込み先を差し替える開始経路なので、処理中は
        # 受理しない。3 経路（D&D／Browse／パス入力）はここへ集約されているので、
        # 判定はこの 1 箇所で足りる（保留パスは持たない = 状態の所有者を増やさない）。
        if self._is_processing():
            write_debug_log(f"_handle_folder_drop rejected while processing: {folder_path}")
            self.update_log(self.locale_manager.get_string("MainWindow", "Busy_Processing_Active"), "orange")
            return
        # REQ-3.5 / R20-2: フォルダをまたいだ Undo を防ぐ。履歴は切替時に消す
        # （_batch_failed_paths の破棄と同じ方針。どの切替経路でもここを通る）。
        # 先に旧フォルダの未保存編集を確定させ、その EditCaptionAction が新フォルダの
        # 履歴に残らないようにする（残すと切替後の Undo が旧フォルダを書き換える）。
        # 確定できなければ切替自体を中止する（新画像の読み込みで編集を置き換えない）。
        if not self._save_current_caption():
            write_debug_log(f"_handle_folder_drop aborted: caption could not be saved for {folder_path}")
            self.update_log(self.locale_manager.get_string(
                "MainWindow", "Busy_Processing_Active"), "orange")
            # 入力欄と設定は textChanged で先に新フォルダへ動いている。一覧は旧フォルダの
            # ままなので、中止したら両方とも旧フォルダへ戻す（再入を避けて信号を止める）。
            previous = self._loaded_input_dir
            if previous and previous != folder_path:
                self.input_line.blockSignals(True)
                self.input_line.setText(previous)
                self.input_line.blockSignals(False)
                self._update_input_dir(previous)
            return
        self.undo_manager.clear()
        self._update_undo_redo_buttons()
        # フォルダが変わったら「失敗のみ」用のセッション失敗集合は無効。破棄する
        # （前フォルダの失敗パスを別フォルダの実行対象にしないため。todo 5）。
        self._batch_failed_paths = []
        self.input_line.setText(folder_path)
        self.reload_image_list(file_to_select)
        self.reload_tags_only()
    
    @Slot()
    def browse_folder(self):
        write_debug_log("DEBUG: browse_folder called.")
        """Opens a dialog to select an input folder."""
        dir_path = QFileDialog.getExistingDirectory(self, self.locale_manager.get_string("MainWindow", "Select_Input_Folder"), self.input_line.text())
        if dir_path:
            self._handle_folder_drop(dir_path)

    @Slot()
    def _on_input_path_changed(self):
        """Handles folder path changes from the input line editingFinished signal."""
        folder_path = self.input_line.text().strip()
        if Path(folder_path).is_dir():
            if self._loaded_input_dir and _same_input_dir(
                    folder_path, self._loaded_input_identity):
                # Enter + focus-out both fire editingFinished; don't reload twice,
                # but sync the confirmed path so trailing whitespace does not stay
                # in settings while the list continues to show the loaded folder.
                confirmed = self._loaded_input_dir
                if self.input_line.text() != confirmed:
                    self.input_line.blockSignals(True)
                    self.input_line.setText(confirmed)
                    self.input_line.blockSignals(False)
                self._update_input_dir(confirmed)
                return
            # We don't have a file to select, so pass None.
            self._handle_folder_drop(folder_path, None)
        else:
            # Using a hardcoded string for now. Should be added to locale.
            self.update_log(self.locale_manager.get_string(
                "MainWindow", "Error_Invalid_Folder_Path", folder_path=folder_path), "red")

    def _dropped_path(self, event) -> tuple[str, str | None] | None:
        """ドロップから (フォルダ, 選択するファイル名) を求める。受理できないときは None。

        REQ-8B.3 / R2-5・R9-5: ローカルファイル URL がちょうど 1 件のときだけ受理し、
        受理条件（dragEnter）と drop の処理を同じ規則にする。非ローカル URL を
        `toLocalFile()` で空文字にしてしまうと `Path("")` が CWD を指し、現在の
        フォルダを読み直してしまう。
        """
        if not event.mimeData().hasUrls():
            return None
        urls = event.mimeData().urls()
        if len(urls) != 1 or not urls[0].isLocalFile():
            return None
        raw = urls[0].toLocalFile()
        if not raw:
            return None
        path = Path(raw)
        if path.is_dir():
            return str(path), None
        if path.suffix.lower() in constants.IMAGE_EXTENSIONS:
            return str(path.parent), path.name
        if path.suffix.lower() == '.txt':
            for ext in constants.IMAGE_EXTENSIONS:
                if path.with_suffix(ext).is_file():
                    return str(path.parent), path.with_suffix(ext).name
            return str(path.parent), None
        return None

    def dragEnterEvent(self, event: QDragEnterEvent):
        write_debug_log(f"DEBUG: dragEnterEvent - hasUrls: {event.mimeData().hasUrls()}")
        """Handles drag enter events to accept valid file types."""
        if self._dropped_path(event) is not None:
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        write_debug_log(f"DEBUG: dropEvent - hasUrls: {event.mimeData().hasUrls()}")
        """Handles drop events to load folders or files."""
        accepted = self._dropped_path(event)
        if accepted is None:
            return
        folder_path, file_to_select = accepted
        self._handle_folder_drop(folder_path, file_to_select)
        event.acceptProposedAction()

    def resizeEvent(self, event: QResizeEvent):
        write_debug_log(f"DEBUG: resizeEvent - size: {event.size().width()}x{event.size().height()}")
        """Starts a timer to handle resizing after it has finished."""
        self._resize_timer.start()
        super().resizeEvent(event)

    @Slot()
    def _handle_resize_debounced(self):
        """Fits the currently displayed image to the new window size.

        REQ-8A.3 / R12-1: 再デコードせず、保持している pixmap から作り直す。
        """
        write_debug_log("DEBUG: _handle_resize_debounced called.")
        current_item = self.image_list.currentItem()
        if current_item and self.image_label.pixmap():
            self._rescale_current_image()
        self.update_all_button_alignments()

    def update_button_text_alignment(self, button: QPushButton):
        return self._tag_panel.update_button_text_alignment(button)

    def update_all_button_alignments(self):
        return self._tag_panel.update_all_button_alignments()


    def navigate_image_list(self, delta: int):
        write_debug_log(f"DEBUG: _navigate_image_list called with delta: {delta}")
        """Navigates the image list up or down by a given delta."""
        current = self.image_list.currentRow()
        new_row = current + delta
        if 0 <= new_row < self.image_list.count():
            item = self.image_list.item(new_row)
            self.image_list.setCurrentItem(item)
            self._clear_highlight()
            self._load_and_fit_image(item)

    def _change_tag_page(self, delta: int):
        """Changes the displayed page for bulk tags."""
        return self._tag_panel.change_bulk_page(delta)

    def _change_image_tag_page(self, delta: int):
        """Changes the displayed page for single image tags."""
        new_page = self._current_image_tag_page + delta
        total_pages = self._get_total_image_tag_pages()
        if 0 <= new_page < total_pages:
            self._current_image_tag_page = new_page
            self._display_image_tag_page()

    @Slot()
    def _add_single_tag(self):
        return self._tag_panel._add_single_tag()

    def _delete_image_tag(self, tag_to_delete: str):
        return self._tag_panel._delete_image_tag(tag_to_delete)
    
    def _copy_tag_to_clipboard(self, tag_name: str):
        return self._tag_panel._copy_tag_to_clipboard(tag_name)

    def add_tag_all(self, prepend: bool):
        return self._tag_panel.add_tag_all(prepend)
    
    def delete_tag_all(self, tag_to_delete: str):
        return self._tag_panel.delete_tag_all(tag_to_delete)

    # --- Thread and Process Management ---

    def toggle_download_or_start_tagging(self):
        """Main action button logic: starts or stops download/tagging."""
        self.update_log(self.locale_manager.get_string("MainWindow", "Starting_Process_Generic"), "black")
        QApplication.processEvents() # Ensure the log message is displayed immediately
        if self._is_downloading:
            self._stop_download_thread()
        elif self._tagger_thread and self._tagger_thread.isRunning():
            self._stop_tagging_thread()
        else:
            # 「VLM接続を使う」ならローカルモデル不要 -> モデル未DLでも起動できる。
            if self.settings.vlm.enabled or self._is_model_available():
                self.update_log(self.locale_manager.get_string("MainWindow", "Starting_Tagging_Process"), "black")
                self._request_tagging_start_with_calibration()
            else:
                # _start_download_thread() logs "Starting_Model_Download" itself.
                self._start_download_thread()

    # --- Calibration (batch/worker auto values) ---

    def _target_image_count(self, limit: int | None = None) -> int:
        """Count images the next local-tagger run would process, optionally capped."""
        try:
            import calibration_core

            input_dir = Path(self.settings.paths.input_dir)
            selected_path = None
            current_item = self.image_list.currentItem()
            if current_item is not None:
                selected_path = input_dir / current_item.data(Qt.ItemDataRole.UserRole + 1)
            return calibration_core.count_target_images(
                self.settings,
                selected_path=selected_path,
                failed_paths=self._batch_failed_paths,
                stop_at=limit,
            )
        except Exception as exc:  # noqa: BLE001 - count failure means no proposal
            write_debug_log(f"calibration: target image count failed: {exc!r}")
            return 0

    def _request_tagging_start_with_calibration(self) -> None:
        """Offer calibration before large local-tagger runs, then start tagging."""
        if self._calibration_workflow.is_running():
            self.update_log(
                self.locale_manager.get_string("Calibration", "Error_Calibration_Busy"),
                "orange")
            return
        if self._is_shutting_down:
            return
        entry = self._current_model_entry()
        if (bool(getattr(self.settings.vlm, "enabled", False))
                or getattr(entry, "model_type", "tagger") != "tagger"
                or not self._is_model_available()):
            self._start_tagging_thread()
            return
        try:
            import calibration_core

            # Suppression (explicit settings / valid saved result) is checked
            # before any directory scan; the scan below is capped at the threshold.
            if calibration_core.proposal_suppressed_for_settings(
                    self.settings, model_type="tagger"):
                self._start_tagging_thread()
                return
        except Exception as exc:  # noqa: BLE001 - proposal must never block processing
            write_debug_log(f"calibration: proposal precheck failed: {exc!r}")
            self._start_tagging_thread()
            return
        min_images = int(constants.CALIBRATION_PROPOSAL_MIN_IMAGES)
        count = self._target_image_count(limit=min_images)
        if count < min_images:
            self._start_tagging_thread()
            return
        try:
            should_propose = calibration_core.propose_calibration(
                self.settings, count, model_type="tagger")
        except Exception as exc:  # noqa: BLE001 - proposal must never block processing
            write_debug_log(f"calibration: proposal check failed: {exc!r}")
            should_propose = False
        if not should_propose:
            self._start_tagging_thread()
            return

        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Icon.Question)
        msg.setWindowTitle(self.locale_manager.get_string("Calibration", "Prompt_Title"))
        prompt_key = (
            "Prompt_Body_At_Least" if count >= min_images else "Prompt_Body")
        msg.setText(self.locale_manager.get_string(
            "Calibration", prompt_key, count=count))
        calibrate_btn = msg.addButton(
            self.locale_manager.get_string("Calibration", "Prompt_Calibrate"),
            QMessageBox.ButtonRole.AcceptRole)
        msg.addButton(
            self.locale_manager.get_string("Calibration", "Prompt_Skip"),
            QMessageBox.ButtonRole.RejectRole)
        msg.exec()
        clicked = msg.clickedButton()
        msg.deleteLater()
        if clicked is calibrate_btn:
            snapshot = copy.deepcopy(self.settings)
            input_dir = Path(snapshot.paths.input_dir)
            selected_path = None
            current_item = self.image_list.currentItem()
            if current_item is not None:
                selected_path = input_dir / current_item.data(Qt.ItemDataRole.UserRole + 1)
            failed_paths = [Path(p) for p in self._batch_failed_paths]
            model_type = str(getattr(entry, "model_type", "tagger"))
            self._calibration_pending_snapshot = (
                snapshot, selected_path, failed_paths, model_type)
            self._calibration_pending_start = True
            started = self._calibration_workflow.start(
                material_mode="charts", real_dir=None, show_progress_dialog=True)
            if not started:
                self._calibration_pending_start = False
                self._calibration_pending_snapshot = None
                self._start_tagging_thread()
        else:
            self._calibration_pending_snapshot = None
            self._start_tagging_thread()

    @Slot()
    def _open_calibration_dialog(self):
        """Open the calibration settings dialog (material, result, recalibrate/delete)."""
        from calibration_dialog import CalibrationDialog

        if self._calibration_dialog is not None and self._calibration_dialog.isVisible():
            self._calibration_dialog.raise_()
            self._calibration_dialog.activateWindow()
            return
        dialog = CalibrationDialog(
            self,
            get_string=self.locale_manager.get_string,
            settings=self.settings,
            on_calibrate=self._start_calibration_from_dialog,
            on_delete=self._delete_saved_calibration,
            status_provider=self._saved_calibration_status,
        )
        self._calibration_dialog = dialog
        if self._calibration_workflow.is_running():
            dialog.set_running(True)
        dialog.finished.connect(self._on_calibration_dialog_finished)
        dialog.show()

    @Slot(int)
    def _on_calibration_dialog_finished(self, _result: int = 0):
        self._calibration_dialog = None

    def _saved_calibration_status(self):
        try:
            import calibration_core

            return calibration_core.describe_saved_calibration(self.settings)
        except Exception as exc:  # noqa: BLE001
            write_debug_log(f"calibration: saved status check failed: {exc!r}")
            return None

    def _start_calibration_from_dialog(self, material_mode: str, real_dir: str | None) -> None:
        if self._calibration_workflow.is_running():
            self.update_log(
                self.locale_manager.get_string("Calibration", "Error_Calibration_Busy"),
                "orange")
            return
        if self._is_processing():
            self.update_log(
                self.locale_manager.get_string("Calibration", "Error_Calibration_Busy"),
                "orange")
            return
        entry = self._current_model_entry()
        if getattr(entry, "model_type", "tagger") != "tagger":
            message = self.locale_manager.get_string("Calibration", "Error_Not_Tagger")
            self.update_log(message, "red")
            if self._calibration_dialog is not None:
                self._calibration_dialog.set_status(message)
            return
        if not self._is_model_available():
            message = self.locale_manager.get_string("Calibration", "Error_Model_Not_Installed")
            self.update_log(message, "red")
            if self._calibration_dialog is not None:
                self._calibration_dialog.set_status(message)
            return
        if material_mode == "real":
            try:
                import calibration_core

                problem = calibration_core.validate_real_material_dir(real_dir)
            except Exception:  # noqa: BLE001 - validation failure blocks real material
                problem = "real_image_folder_not_found"
            if problem is not None:
                key = ("Error_Real_Folder_Required" if problem == "real_image_folder_required"
                       else "Error_Real_Folder_Not_Found")
                message = self.locale_manager.get_string("Calibration", key)
                self.update_log(message, "red")
                if self._calibration_dialog is not None:
                    self._calibration_dialog.set_status(message)
                return
        self._calibration_pending_start = False
        self._calibration_pending_snapshot = None
        self._pending_start_snapshot = None
        dialog = self._calibration_dialog
        if dialog is not None:
            dialog.set_running(True)
        started = self._calibration_workflow.start(
            material_mode=material_mode, real_dir=real_dir,
            show_progress_dialog=True)
        if not started and dialog is not None:
            dialog.set_running(False)

    def _delete_saved_calibration(self) -> None:
        try:
            import calibration_core

            ok = calibration_core.delete_stored_calibration()
        except Exception as exc:  # noqa: BLE001
            write_debug_log(f"calibration: delete failed: {exc!r}")
            ok = False
        key = "Log_Delete_Done" if ok else "Log_Delete_Failed"
        self.update_log(
            self.locale_manager.get_string("Calibration", key),
            "blue" if ok else "red")

    def _take_pending_start_context(self):
        context = self._pending_start_snapshot
        self._pending_start_snapshot = None
        return context

    @Slot(str)
    def _on_calibration_progress(self, text: str) -> None:
        dialog = self._calibration_dialog
        if dialog is not None:
            dialog.set_status(text)

    def _calibration_result_text(self, result: Mapping[str, Any]) -> str:
        status = str(result.get("status", "failed"))
        material = float(result.get("material_elapsed_s", 0.0) or 0.0)
        measurement = float(result.get("measurement_elapsed_s", 0.0) or 0.0)
        raw_payload = result.get("payload")
        payload: Mapping[str, Any] = raw_payload if isinstance(raw_payload, Mapping) else {}
        if status == "ok":
            return self.locale_manager.get_string(
                "Calibration", "Log_Result_Ok",
                batch=payload.get("batch", "?"),
                workers=payload.get("workers", "?"),
                material_seconds=material,
                measurement_seconds=measurement)
        if status == "cancelled":
            return self.locale_manager.get_string(
                "Calibration", "Log_Result_Cancelled",
                material_seconds=material, measurement_seconds=measurement)
        reason = str(result.get("reason", "") or "unknown")
        if status == "undetermined":
            return self.locale_manager.get_string(
                "Calibration", "Log_Result_Undetermined", reason=reason,
                material_seconds=material, measurement_seconds=measurement)
        return self.locale_manager.get_string(
            "Calibration", "Log_Result_Failed", reason=reason,
            material_seconds=material, measurement_seconds=measurement)

    @Slot(object)
    def _on_calibration_finished(self, result: Any) -> None:
        data = result if isinstance(result, Mapping) else {
            "status": "failed", "reason": "invalid_result", "payload": None,
            "material_elapsed_s": 0.0, "measurement_elapsed_s": 0.0,
            "problems": ["invalid calibration result"],
        }
        text = self._calibration_result_text(data)
        status = str(data.get("status", "failed"))
        color = "green" if status == "ok" else ("orange" if status in ("cancelled", "undetermined") else "red")
        self.update_log(text, color)
        if status == "failed":
            problem_texts = [str(p) for p in (data.get("problems", []) or []) if str(p)]
            if problem_texts:
                self.update_log(self.locale_manager.get_string(
                    "Calibration", "Log_Result_Problems",
                    problems="; ".join(problem_texts)), "red")
        write_debug_log(
            f"calibration result: status={status} reason={data.get('reason')} "
            f"material_s={float(data.get('material_elapsed_s', 0.0) or 0.0):.3f} "
            f"measurement_s={float(data.get('measurement_elapsed_s', 0.0) or 0.0):.3f} "
            f"problems={list(data.get('problems', []) or [])} "
            f"storage={data.get('storage_action', '')}")
        if str(data.get("storage_action", "")) == "kept_previous":
            self.update_log(
                self.locale_manager.get_string("Calibration", "Log_Result_Kept_Previous"),
                "blue")
        dialog = self._calibration_dialog
        if dialog is not None:
            dialog.set_running(False)
            dialog.set_status(text)
            dialog.refresh_saved_status()
        if self._calibration_pending_start:
            self._calibration_pending_start = False
            pending_snapshot = self._calibration_pending_snapshot
            self._calibration_pending_snapshot = None
            if not self._is_shutting_down:
                if self._is_processing():
                    # Another run started during the calibration wait; discard the
                    # stored target so a later manual start cannot reuse stale settings.
                    write_debug_log(
                        "calibration resume discarded because another run is active")
                    self.update_log(
                        self.locale_manager.get_string(
                            "Calibration", "Log_Pending_Resume_Cancelled"),
                        "orange")
                else:
                    # Whether calibration succeeded, failed, was cancelled or was
                    # undetermined, continue the original processing with the snapshot
                    # captured at proposal time (input folder changes during the
                    # cancellation wait must not retarget the pending run).
                    if pending_snapshot is not None:
                        self._pending_start_snapshot = pending_snapshot
                    self._start_tagging_thread()

    def _settings_snapshot(self):
        return self._workers._settings_snapshot()

    def _start_tagging_thread(self):
        return self._workers._start_tagging_thread()

    @Slot(int, int)
    def _on_tagging_progress(self, done: int, total: int):
        """ワーカーからの進捗通知。毎画像来るので ~0.5s に1回だけ GUI へ反映する
        （issue #10: 1画像=1ログだと Qt イベントキューが飽和して固まる）。"""
        if self._is_shutting_down:
            return
        now = time.monotonic()
        if done < total and now - self._progress_last_shown_at < 0.5:
            return
        self._progress_last_shown_at = now
        # 停止処理中はボタン文言を「停止中...」に固定したいので触らない。
        if not self.run_button.isEnabled():
            return
        base = self.locale_manager.get_string("Constants", "Stop_Tagging_Process")
        self.run_button.setText(f"{base} ({done} / {total})")

    @Slot(list)
    def _on_batch_failed(self, failed_paths: list):
        """直近の一括バッチで失敗（または停止で未処理）だった入力画像パスを
        セッション記憶する。次回「失敗のみ」モードの対象になる。成功時は空リストで
        置換される。1枚テストは batch_failed を出さないので上書きされない
        （260903_vlm-gap-fix.md todo 5）。"""
        self._batch_failed_paths = [Path(p) for p in failed_paths]
        write_debug_log(f"batch_failed: {len(self._batch_failed_paths)} 件を記憶（次回の失敗のみ実行対象）")

    @Slot(list)
    def _on_batch_completed(self, changed_files: list):
        """タギング/キャプション1回分の変更を、Undo履歴上の1エントリとして積む
        （spec.md 4.2節）。50件の履歴が大量画像処理で即座に消費されるのを防ぐ。"""
        if not changed_files:
            return
        if len(changed_files) > constants.UNDO_BATCH_SNAPSHOT_LIMIT:
            # 全ファイルの旧内容＋新内容を1つの CompositeUndoAction に抱えると、
            # 数万ファイル規模ではメモリを圧迫する（issue #10）。今回のバッチだけ
            # スナップショットを諦める。既存の Undo 履歴（別バッチ・バルク編集等）は
            # 無関係なので消さない（PR#16 レビュー指摘: 以前は clear() で全部消していた）。
            self.update_log(self.locale_manager.get_string(
                "MainWindow", "Undo_Batch_Too_Large", count=len(changed_files)), "orange")
            write_debug_log(
                f"batch_completed: {len(changed_files)} 件 > {constants.UNDO_BATCH_SNAPSHOT_LIMIT} のため今回のバッチは Undo スナップショットを作成しません（既存履歴は保持）")
            return
        actions = []
        for change in changed_files:
            if change.was_append:
                actions.append(AppendTagsActionV2(
                    file_path=change.path, previous_content=change.previous_content,
                    new_content=change.new_content, added_tags=list(change.added_tags)))
            else:
                actions.append(OverwriteFileAction(
                    file_path=change.path, previous_content=change.previous_content,
                    new_content=change.new_content))
        label = self.locale_manager.get_string(
            "MainWindow", "Undo_Batch_Tagging", count=len(actions))
        self.undo_manager.push(CompositeUndoAction(actions=actions, label=label))
        self._update_undo_redo_buttons()
        write_debug_log(f"batch_completed: {len(actions)} 件のファイル変更を1つのUndoエントリにまとめました")

    def _wait_for_tagger_thread_stop(self, thread: QThread, timeout: float = 5.0) -> bool:
        # インスタンス状態を使わない（self=None でも呼べる。既存テスト互換）。
        return worker_host.wait_for_thread_stop(thread, timeout)

    def _cleanup_tagger_thread(self):
        return self._workers._cleanup_tagger_thread()

    def _detach_running_thread(self, thread: QThread, worker) -> None:
        # インスタンス状態を使わない（self=None でも呼べる。既存テスト互換）。
        worker_host.detach_running_thread(thread, worker)

    def _stop_tagging_thread(self):
        return self._workers._stop_tagging_thread()

    def _start_download_thread(self):
        return self._workers._start_download_thread()

    def _stop_download_thread(self):
        return self._workers._stop_download_thread()
    
    def _start_bulk_tag_worker(self, mode: str, **kwargs: Any):
        return self._workers._start_bulk_tag_worker(mode, **kwargs)

    # --- Thread Finished Slots ---

    @Slot()
    def _on_tagger_finished(self):
        """Cleans up after the tagging thread has finished."""
        if self._is_shutting_down:
            return # Do not perform post-processing if the app is closing

        current_item = self.image_list.currentItem()
        path_to_reselect = None
        if current_item:
            # Store the relative path of the current file to re-select it later
            path_to_reselect = current_item.data(Qt.ItemDataRole.UserRole + 1)

        # The worker may have just fetched PixAI's selected_tags.csv on our behalf.
        # REQ-4.7: 既に非空でも、正本が現れた／更新されたなら読み直す。
        self._refresh_shared_tag_translation_map()

        self.reload_image_list(auto_select_path=path_to_reselect)
        self.reload_tags_only()

        self._update_ui_for_processing(False, 'tagging')

        # worker.finished は _on_tagger_finished（ここ）と thread.quit の両方に
        # connect されている（この順）。ここで即座に _cleanup_tagger_thread() を
        # 呼ぶと、まだキューに残っている thread.quit がこのイベントループの
        # ターンでは処理されておらず、cleanup 側の isRunning() チェックが
        # 「まだ動いている」と見えて無駄な wait/強制終了に倒れうる。
        # QTimer.singleShot(0, ...) で次のイベントループターンへ回すことで、
        # 先に thread.quit が処理される順序を保証する。
        QTimer.singleShot(0, self._cleanup_tagger_thread)

    @Slot(bool)
    def _on_download_finished(self, success: bool):
        """Cleans up after the download thread has finished."""
        if self._is_shutting_down:
            return

        write_debug_log(f"Download finished signal received with success: {success}")
        self._is_downloading = False
        self._set_main_controls_enabled(True) # Re-enable main controls

        if success:
            self.update_log(self.locale_manager.get_string("MainWindow", "Model_Download_Complete"), "green")
            # Update only the model verification status without overwriting user-modified settings
            config = load_config()
            self.settings.model.verified_models = load_settings(config).model.verified_models
            self._check_model_status_and_update_ui() # On success, check status to show "TAG" button
            
            # Reload the tag translation map now that the files are available. force=True
            # because the stamp may already match what was captured before the download.
            # Failure handling is the shared one: the current map is kept, and either the
            # next refresh retries or - if this state was already abandoned after two
            # empty reads - the retry waits for the cooldown, which a forced read does
            # not restart.
            self._refresh_shared_tag_translation_map(force=True)
        else:
            self.update_log(self.locale_manager.get_string("MainWindow", "Model_Download_Failed"), "red")
            self._check_model_status_and_update_ui(force_download=True) # On failure/stop, force "Download" button
            
        if self._download_thread:
            self._download_thread.quit()
            self._download_thread.wait()
            if self._downloader_worker:
                self._downloader_worker.deleteLater()
            self._download_thread.deleteLater()
            self._download_thread = self._downloader_worker = None

    @Slot()
    def _on_tag_loader_finished(self):
        """Cleans up after the tag loader thread has finished."""
        if self._is_shutting_down:
            return

        if self.tag_thread:
            self.tag_thread.quit()
            self.tag_thread.wait()
            if self.tag_worker:
                self.tag_worker.deleteLater()
            self.tag_thread.deleteLater()
            self.tag_thread = self.tag_worker = None

    @Slot()
    def _on_bulk_tag_finished(self):
        """Cleans up after the bulk tag worker thread has finished."""
        if self._is_shutting_down:
            return

        # REQ-2.4: 解除は処理の終了経路だけが行う。先にスレッドを畳んで一括フラグを
        # 落とし、その上で錠を開ける（逆順にすると isRunning() が真のまま再描画が走り、
        # 錠が戻らない）。
        if self._bulk_tag_thread:
            self._bulk_tag_thread.quit()
            self._bulk_tag_thread.wait()
            if self._bulk_tag_worker:
                self._bulk_tag_worker.deleteLater()
            self._bulk_tag_thread.deleteLater()
            self._bulk_tag_thread = self._bulk_tag_worker = None
        self._is_bulk_deleting = False
        self._set_main_controls_enabled(True)
        # 実行ボタンは錠の対象外（タグ付け/DL 中は「停止」として使う）なので、
        # 一括終了時にモデル状態から戻す。
        self._check_model_status_and_update_ui()
        self.reload_tags_only(preserve_page=True)
    
    @Slot(list, list, str)
    def _on_bulk_add_completed(self, file_tags: list[tuple[Path, list[str]]], added_tags: list[str], position: str):
        """Records bulk add operation for undo.

        REQ-3.3（R22-4）: 渡されるのはファイルごとの「実際に追加されたタグ」。
        全体の added_tags はログ用で、undo は file_tags を使う。
        """
        if file_tags:
            if len(file_tags) > constants.UNDO_BATCH_SNAPSHOT_LIMIT:
                # REQ-3.8（R20-4）: バッチ側と同じ上限。超えたら今回の一括だけ
                # Undo を作らない（既存履歴は保持する）。
                self.update_log(self.locale_manager.get_string(
                    "MainWindow", "Undo_Batch_Too_Large", count=len(file_tags)), "orange")
                write_debug_log(
                    f"bulk_add: {len(file_tags)} 件 > {constants.UNDO_BATCH_SNAPSHOT_LIMIT} のため Undo を作成しません")
                return
            action = BulkAddTagsAction(file_tags=file_tags, position=position)
            self.undo_manager.push(action)
            self._update_undo_redo_buttons()
            input_dir = Path(self.settings.paths.input_dir)
            for fp, _tags in file_tags:
                rel_path = str(fp.relative_to(input_dir))
                self._update_tag_cache_entry(rel_path)
            write_debug_log(f"Bulk add action recorded: {len(file_tags)} files, {len(added_tags)} tags")
    
    @Slot(str, list)
    def _on_bulk_delete_completed(self, removed_tag: str, file_tag_positions: list[tuple[Path, list[int]]]):
        """Records bulk delete operation for undo.

        REQ-3.3（R5-5）: 各ファイルの全出現位置を受け取り、undo で全部戻す。
        """
        if file_tag_positions:
            if len(file_tag_positions) > constants.UNDO_BATCH_SNAPSHOT_LIMIT:
                self.update_log(self.locale_manager.get_string(
                    "MainWindow", "Undo_Batch_Too_Large", count=len(file_tag_positions)), "orange")
                write_debug_log(
                    f"bulk_delete: {len(file_tag_positions)} 件 > {constants.UNDO_BATCH_SNAPSHOT_LIMIT} のため Undo を作成しません")
                return
            action = BulkRemoveTagsAction(removed_tag=removed_tag, file_positions=file_tag_positions)
            self.undo_manager.push(action)
            self._update_undo_redo_buttons()
            input_dir = Path(self.settings.paths.input_dir)
            for fp, _positions in file_tag_positions:
                rel_path = str(fp.relative_to(input_dir))
                self._update_tag_cache_entry(rel_path)
            write_debug_log(f"Bulk delete action recorded: {len(file_tag_positions)} files")
    
    @Slot(Path, list)
    def _on_gridview_tags_added(self, file_path: Path, added_tags: list[str]):
        """Records tag addition from GridView for undo."""
        action = AddTagsAction(file_path=file_path, added_tags=added_tags)
        self.undo_manager.push(action)
        self._update_undo_redo_buttons()
        write_debug_log(f"GridView add action recorded: {len(added_tags)} tags to {file_path.name}")
        # REQ-8A.2 / R1-5: 1 ファイルの変更で全件再構築しない（差分更新）。
        self._update_tag_cache_entry(self._relative_cache_key(file_path))
        self.grid_view_widget.update_tag_cache(self._tag_cache)
    
    @Slot(Path, str, int)
    def _on_gridview_tag_removed(self, file_path: Path, removed_tag: str, original_index: int):
        """Records tag removal from GridView for undo."""
        action = RemoveTagAction(file_path=file_path, removed_tag=removed_tag, original_index=original_index)
        self.undo_manager.push(action)
        self._update_undo_redo_buttons()
        write_debug_log(f"GridView remove action recorded: '{removed_tag}' from {file_path.name}")
        # REQ-8A.2 / R1-5: 差分更新のみ。
        self._update_tag_cache_entry(self._relative_cache_key(file_path))
        self.grid_view_widget.update_tag_cache(self._tag_cache)

    @Slot(Path, str, str, bool)
    def _on_gridview_caption_edited(self, file_path: Path, old_text: str, new_text: str, file_existed_before: bool):
        """Records a caption edit made in GridView (captioner mode) for undo. The cell has
        already written the file; this only pushes the action."""
        self.undo_manager.push(EditCaptionAction(
            file_path=file_path, old_text=old_text, new_text=new_text, file_existed_before=file_existed_before))
        self._update_undo_redo_buttons()
        write_debug_log(f"GridView caption edit recorded: {file_path.name}")

    @Slot(str)
    def _on_gridview_caption_save_failed(self, detail: str):
        self.update_log(self.locale_manager.get_string("MainWindow", "Error_Caption_Save_Failed", txt_path_name=detail, e=""), "red")

   

    def save_current_config(self):
        return self._settings_binding.save_current_config()
        # The log message can be distracting for this frequent operation, so it's commented out.
        # self.update_log(self.locale_manager.get_string("MainWindow", "Settings_Saved"), "green")

    def _current_model_entry(self) -> ModelEntry:
        """Returns the ModelEntry for the currently selected model_id (spec.md 8.4節).
        Falls back to the PixAI v0.9 pseudo-entry for an unknown/stale model_id; that
        entry is the abnormal-case receptacle, not the first entry in the picker
        (pixai-tagger-v1.0 now sorts first)."""
        entry = _engine_get_model_entry(
            self.settings.model.model_id, constants.model_roots(), constants.pixai_model_dir())
        if entry is not None:
            return entry
        # Stale / hidden-manual-download model_id: normalize the setting to the fallback
        # so the downloader and every other consumer agree on which model is active.
        # REQ-12.3: this fallback is the PixAI v0.9 pseudo-entry (the abnormal-case
        # receptacle), NOT simply the first picker entry - v1.0 now sorts first.
        fallback = _engine_pixai_fallback_entry(constants.pixai_model_dir())
        if self.settings.model.model_id != fallback.model_id:
            write_debug_log(f"Unknown model_id '{self.settings.model.model_id}'; falling back to '{fallback.model_id}'.")
            self.settings.model.model_id = fallback.model_id
        return fallback

    def _current_model_dir(self) -> Path:
        return self._current_model_entry().model_dir

    def _is_model_available(self) -> bool:
        """Checks if the currently selected model is verified and its files exist (spec.md 8.4節)."""
        entry = self._current_model_entry()
        if entry.model_id == "pixai-tagger-v0.9":
            # Unchanged from before multi-model support (NFR-3): trust file presence
            # directly rather than gating on verified_models, since installs that
            # downloaded PixAI before multi-model support (or whose config.ini was
            # ever regenerated) never get a chance to set that flag again - the
            # download flow only runs when the user clicks the button, which they
            # won't do for a model that already works.
            return constants.MODEL_PATH.is_file() and constants.TAGS_CSV_PATH.is_file()
        required_files = config_mapping(entry.config, "network", "files").keys()
        if not required_files:
            return False
        if entry.config.get("manual_download", False):
            # No in-app download to hash-verify against (gated repo): the model_registry
            # scan already hid this entry until every file was placed by hand, so file
            # presence alone is the availability signal - same trust-the-files policy as
            # the PixAI special-case above.
            return all((entry.model_dir / f).is_file() for f in required_files)
        if not self.settings.model.verified_models.get(entry.model_id, False):
            return False
        return all((entry.model_dir / f).is_file() for f in required_files)

    @Slot(int)
    def _on_model_combo_changed(self, index: int):
        """Handles the user picking a different model from model_combo (spec.md 8.2節)."""
        model_id = self.model_combo.itemData(index)
        if not model_id or model_id == self.settings.model.model_id:
            return
        self._save_current_caption()
        self.settings.model.model_id = model_id
        self.save_current_config()
        self.model_combo.setToolTip(self.locale_manager.get_string("ModelDescriptions", model_id))
        # The per-category dialog's rows are bound to the previous model's category list.
        if self._category_settings_dialog is not None:
            self._category_settings_dialog.close()
        self._model_mode.on_model_changed(self._current_model_entry())

    def _get_log_color_map(self) -> dict[str, str]:
        """Returns the appropriate color map based on the detected theme."""
        theme_colors = {
            True: {"red": constants.COLOR_LOG_ERROR_DARK, "green": constants.COLOR_LOG_SUCCESS_DARK, "blue": constants.COLOR_LOG_INFO_DARK, "orange": constants.COLOR_LOG_WARN_DARK, "black": constants.COLOR_LOG_DEFAULT_DARK},
            False: {"red": constants.COLOR_LOG_ERROR_LIGHT, "green": constants.COLOR_LOG_SUCCESS_LIGHT, "blue": constants.COLOR_LOG_INFO_LIGHT, "orange": constants.COLOR_LOG_WARN_LIGHT, "black": constants.COLOR_LOG_DEFAULT_LIGHT}
        }
        return theme_colors[self._is_dark_theme]

    def create_slider_group(self, layout: QGridLayout, section: str, min_val: float, max_val: float, step: float, keys: Mapping[str, int]):
        return self._settings_binding.create_slider_group(layout, section, min_val, max_val, step, keys)

    def _current_model_categories(self) -> list[str]:
        return self._settings_binding._current_model_categories()

    def _save_config_soon(self) -> None:
        return self._settings_binding._save_config_soon()

    def _sync_settings_sliders(self):
        return self._settings_binding._sync_settings_sliders()

    @Slot()
    def _open_category_settings_dialog(self):
        return self._settings_binding._open_category_settings_dialog()

    def update_log(self, message: str, color: str = "black"):
        """Appends a colored, timestamped message to the log output.

        REQ-8C.4 / R7-7: メッセージは必ずエスケープしてから HTML へ埋め込む
        （ファイル名や例外文に `<` `&` が含まれてもログ表示が壊れない）。
        """
        from html import escape

        html_color = self._log_color_map.get(color, self._log_color_map["black"])
        timestamp = datetime.now().strftime("[%H:%M:%S] ")
        html_message = (f'<span style="color:{html_color};">'
                        f'{escape(timestamp)}{escape(str(message))}</span>')

        self.log_output.append(html_message)

        if self.log_output.document().blockCount() > constants.MAX_LOG_LINES:
            cursor = self.log_output.textCursor()
            cursor.movePosition(cursor.MoveOperation.Start)
            cursor.movePosition(cursor.MoveOperation.NextBlock, cursor.MoveMode.KeepAnchor)
            cursor.removeSelectedText()
            cursor.deleteChar()

    def _build_tag_cache(self) -> None:
        """入力ディレクトリ内の全画像ファイルのタグキャッシュを構築する。"""
        self._tag_cache = {}
        input_dir = Path(self.settings.paths.input_dir)
        for i in range(self.image_list.count()):
            item = self.image_list.item(i)
            if item is None:
                continue
            rel_path = item.data(Qt.ItemDataRole.UserRole + 1)
            txt_path = (input_dir / rel_path).with_suffix('.txt')
            tags = tag_utils.read_tags(txt_path)
            self._tag_cache[rel_path] = set(tags)
        # REQ-3.7 / R2-10: ここは新しい dict を作るので、グリッドへも渡し直さないと
        # 検索フィルタが古いキャッシュを参照し続ける（Undo/Redo・ローダ完了の共通経路）。
        self.grid_view_widget.update_tag_cache(self._tag_cache)

    def _relative_cache_key(self, path: Path) -> str:
        """タグキャッシュのキー（入力フォルダからの相対パス）へ変換する。"""
        input_dir = Path(self.settings.paths.input_dir)
        try:
            return str(path.relative_to(input_dir))
        except ValueError:
            return path.name

    def _rescale_current_image(self) -> None:
        """保持済み pixmap から再スケールする（REQ-8A.3 / R12-1）。

        リサイズのたびにディスクから再デコードしていた経路を置き換える。
        元 pixmap が無い（未表示）ときだけ従来の読み込みへ落ちる。
        """
        pixmap = self._original_image_pixmap
        if pixmap is None or pixmap.isNull():
            current_item = self.image_list.currentItem()
            if current_item:
                self._load_and_fit_image(current_item)
            return
        self.image_label.setPixmap(pixmap.scaled(
            self.image_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))

    def _update_tag_cache_entry(self, rel_path: str) -> None:
        """指定ファイルのキャッシュエントリを更新する。"""
        input_dir = Path(self.settings.paths.input_dir)
        txt_path = (input_dir / rel_path).with_suffix('.txt')
        tags = tag_utils.read_tags(txt_path)
        self._tag_cache[rel_path] = set(tags)

    def _highlight_files_for_tag(self, tag_name: str) -> None:
        return self._tag_panel._highlight_files_for_tag(tag_name)

    def _clear_highlight(self) -> None:
        return self._tag_panel._clear_highlight()

    def _update_undo_redo_buttons(self):
        """Updates the enabled state and tooltips of undo/redo buttons."""
        can_undo = self.undo_manager.can_undo()
        can_redo = self.undo_manager.can_redo()
        
        self.undo_button.setEnabled(can_undo and self._controls_enabled)
        self.redo_button.setEnabled(can_redo and self._controls_enabled)
        
        if can_undo:
            desc = self.undo_manager.get_undo_description()
            self.undo_button.setToolTip(self.locale_manager.get_string("MainWindow", "Undo_Action", desc=desc))
        else:
            self.undo_button.setToolTip(self.locale_manager.get_string("MainWindow", "Undo_No_Actions"))
        
        if can_redo:
            desc = self.undo_manager.get_redo_description()
            self.redo_button.setToolTip(self.locale_manager.get_string("MainWindow", "Redo_Action", desc=desc))
        else:
            self.redo_button.setToolTip(self.locale_manager.get_string("MainWindow", "Redo_No_Actions"))
        
        # Update grid view buttons as well
        self.grid_view_widget.update_undo_redo_buttons(can_undo, can_redo, 
                                                        self.undo_manager.get_undo_description(),
                                                        self.undo_manager.get_redo_description())
    
    @Slot()
    def _perform_undo(self):
        """Performs an undo operation."""
        if self._is_processing():
            write_debug_log("_perform_undo ignored while processing")
            return
        if self.undo_manager.undo():
            self.update_log(self.locale_manager.get_string("MainWindow", "Undo_Success"), "green")
            self._report_partial_undo()
            self._refresh_ui_after_undo_redo()
        else:
            self.update_log(self.locale_manager.get_string("MainWindow", "Undo_Failed"), "red")
        self._update_undo_redo_buttons()

    def _report_partial_undo(self) -> None:
        """部分成功を全成功として見せない（REQ-3.1 / NFR-10）。"""
        if self.undo_manager.last_result is not UndoResult.PARTIAL:
            return
        failed = self.undo_manager.last_failed_paths
        self.update_log(self.locale_manager.get_string(
            "MainWindow", "Undo_Partial_Failure", count=len(failed)), "orange")
        for path in failed[:10]:
            write_debug_log(f"undo partial failure: {path}")
    
    @Slot()
    def _perform_redo(self):
        """Performs a redo operation."""
        if self._is_processing():
            write_debug_log("_perform_redo ignored while processing")
            return
        if self.undo_manager.redo():
            self.update_log(self.locale_manager.get_string("MainWindow", "Redo_Success"), "green")
            self._report_partial_undo()
            self._refresh_ui_after_undo_redo()
        else:
            self.update_log(self.locale_manager.get_string("MainWindow", "Redo_Failed"), "red")
        self._update_undo_redo_buttons()
    
    def _refresh_ui_after_undo_redo(self):
        """Refreshes UI elements after undo/redo operations."""
        # Refresh current image tags (preserve page to avoid jumping back to page 0)
        current_item = self.image_list.currentItem()
        if current_item:
            image_path = Path(self.settings.paths.input_dir) / current_item.data(Qt.ItemDataRole.UserRole + 1)
            self._load_image_tags(image_path, preserve_page=True)
        
        # Rebuild tag cache to reflect undo/redo changes
        # （グリッドへの反映は _build_tag_cache が行う。R2-10）
        self._build_tag_cache()
        
        # Refresh bulk tag list
        self.reload_tags_only(preserve_page=True)
        
        # Refresh grid view
        self.grid_view_widget.refresh_current_page()

    @Slot()
    def _on_model_status_changed(self):
        """REQ-4.6（U-3）: ワーカーがディスク側で変えた verified をメモリへ反映する。

        再読込はこのシグナル経由に限定する（通常の UI 更新では disk を読まない。
        NFR-4）。読み直さないと、次の無関係な設定保存が古いメモリ値でディスクを
        巻き戻す（R30-3）。
        """
        if self._is_shutting_down:
            return
        try:
            self.settings.model.verified_models = load_settings(load_config()).model.verified_models
        except Exception as e:
            write_debug_log(f"model_status_changed: could not reload verified_models: {e}")
        self._check_model_status_and_update_ui()

    def _check_model_status_and_update_ui(self, auto_start_download: bool = False, force_download: bool = False):
        """Checks for model files and updates the run button's state and appearance."""
        if not force_download and (self.settings.vlm.enabled or self._is_model_available()):
            self.run_button.setText(self.locale_manager.get_string("Constants", "Tag_Button_Text"))
            self.run_button.setStyleSheet(constants.STYLE_BTN_GREEN)
            self.run_button.setEnabled(True)
        else:
            self.run_button.setText(self.locale_manager.get_string("Constants", "Download_Start_No_Model"))
            self.run_button.setStyleSheet(constants.STYLE_BTN_ORANGE)
            self.run_button.setEnabled(True)
            if auto_start_download:
                # REQ-8D.2 / R16-2: ここでは DL を開始しない（ボタンを DL 表示に
                # するだけ）。「開始しました」と名乗らない実態どおりの 1 行にする。
                self.update_log(self.locale_manager.get_string(
                    "MainWindow", "Info_Model_NotFound_Download_Mode"), "orange")

    @Slot(int, float, float)
    def _update_download_progress(self, percentage: int, downloaded_mb: float, total_mb: float):
        """Updates the run button text with the download percentage."""
        if self._is_downloading:
            stop_text = self.locale_manager.get_string("Constants", "Stop_Button_Text")
            button_text = f"{stop_text} ({percentage}%) {downloaded_mb:.1f}/{total_mb:.1f} MB"
            self.run_button.setText(button_text)
    
    def _animate_loading_label(self):
        """Animates the loading label with dots."""
        self.loading_state = (self.loading_state + 1) % 4
        dots = '.' * self.loading_state
        self.loading_label.setText(f"{self.locale_manager.get_string('Constants', 'Loading_Tag_List')}{dots}")


    @Slot()
    def show_enlarged_image(self):
        """Shows the currently selected image in the area to the left of the tag panel,
        maximised to fit, so the tags stay visible and clickable while viewing it.
        The display is chosen from the main window's own screen (multi-monitor safe)."""
        if not self._original_image_pixmap or self._original_image_pixmap.isNull():
            return

        # マルチディスプレイ対策: 本体ウィンドウの左上が乗っているスクリーンを基準にする。
        # 左上が画面外（前回終了時のオフスクリーン位置など）なら順にフォールバック。
        anchor = self.frameGeometry().topLeft()
        target_screen = (QApplication.screenAt(anchor)
                         or self.screen()
                         or QApplication.primaryScreen())
        screen_geom = target_screen.availableGeometry()

        tag_panel_widget = self.tag_display_grid.parentWidget().parentWidget() # Get the splitter child widget
        if not tag_panel_widget:
            return

        # 画像を出す領域＝「タグパネルの左端」から「基準スクリーンの左端」までの帯。
        # ここに収まる最大サイズにフィットさせ、タグ欄には決してかぶせない（編集用途）。
        tag_panel_left_global = tag_panel_widget.mapToGlobal(QPoint(0, 0)).x()
        available_width = tag_panel_left_global - screen_geom.x()
        available_width = max(200, min(available_width, screen_geom.width()))
        available_height = screen_geom.height()

        if self._original_image_pixmap.height() == 0:
            return
        img_ratio = self._original_image_pixmap.width() / self._original_image_pixmap.height()

        dialog_width = available_width
        dialog_height = int(dialog_width / img_ratio) if img_ratio > 0 else available_height

        if dialog_height > available_height:
            dialog_height = available_height
            dialog_width = int(dialog_height * img_ratio)

        dialog_width = max(200, min(dialog_width, available_width))
        dialog_height = max(200, min(dialog_height, available_height))

        # 右辺をタグパネルの左端に合わせて配置（タグ欄に非かぶり）。基準スクリーンの
        # 左端より外へは出さない。縦は基準スクリーン内で中央寄せ。
        dialog_x = max(screen_geom.x(), tag_panel_left_global - dialog_width)
        dialog_y = screen_geom.y() + (screen_geom.height() - dialog_height) // 2

        if self._image_viewer_dialog is None:
            # Launch in navigation mode (default)
            self._image_viewer_dialog = ImageViewerDialog(self) # Removed tag_panel_global_rect
            self._image_viewer_dialog.finished.connect(self._image_viewer_dialog_closed)
            self._image_viewer_dialog.nextImageRequested.connect(lambda: self.navigate_image_list(1))
            self._image_viewer_dialog.prevImageRequested.connect(lambda: self.navigate_image_list(-1))

        self._image_viewer_dialog.show_image(self._original_image_pixmap, dialog_width, dialog_height)
        self._image_viewer_dialog.setGeometry(dialog_x, dialog_y, dialog_width, dialog_height)
        self._image_viewer_dialog.show()
        self._image_viewer_dialog.activateWindow()

    @Slot()
    def _image_viewer_dialog_closed(self):
        """Slot to clean up the reference to the image viewer dialog when it closes.

        REQ-5.6 / R6-1: 参照を落とすだけでなく破棄する（閉じるたびに親の子として
        残り、フル解像度 pixmap を抱えたまま蓄積していた）。順序を制御するため
        WA_DeleteOnClose ではなく finished 起点で deleteLater する。
        """
        dialog = self._image_viewer_dialog
        self._image_viewer_dialog = None
        if dialog is not None:
            dialog.deleteLater()

    @Slot()
    def _show_grid_view(self):
        """Switches the central widget to the GridViewWidget."""
        image_paths = self._get_image_paths(Path(self.settings.paths.input_dir))
        if not image_paths:
            QMessageBox.information(self, self.locale_manager.get_string("MainWindow", "No_Images_Found_Title"), self.locale_manager.get_string("MainWindow", "No_Images_Found_Message"))
            return

        # REQ-4.3 / R18-2: グリッドへ切り替える前に未保存のキャプションを確定する。
        self._save_current_caption()
        self.central_widget.setCurrentWidget(self.grid_view_widget)
        self.setWindowTitle(f"{constants.MSG_WINDOW_TITLE} - "
                            + self.locale_manager.get_string("GridView", "Window_Title"))
        self.grid_view_widget.set_caption_mode(self._is_text_output_mode())
        self.grid_view_widget.load_images(image_paths, self._tag_cache, Path(self.settings.paths.input_dir))
        self.showMaximized()
        self.update_log(self.locale_manager.get_string("MainWindow", "Switched_To_Grid_View"), "blue")

    @Slot()
    def _show_main_view(self):
        """Switches the central widget back to the main view."""
        # REQ-4.3: グリッド側の未保存編集も確定してから戻る。
        self.grid_view_widget.flush_pending_edits()
        self.central_widget.setCurrentWidget(self.main_view_widget)
        self.setWindowTitle(constants.MSG_WINDOW_TITLE)
        self.showNormal() # Or restore previous geometry
        self.update_log(self.locale_manager.get_string("MainWindow", "Switched_Back_To_Main_View"), "blue")
        self.reload_tags_only()
        self._load_and_fit_image(self.image_list.currentItem())

    # --- 既存ファイル処理: 追加同期機構（design.md 4.1節） ---------------------
    #
    # 旧実装（QEventLoop + 共有変数 _overwrite_response）は、ワーカースレッドと GUI
    # スレッドの間で手作りの同期を行っていたためレースが起き、大量画像の「常に上書き」で
    # 処理が凍結することがあった（Issue #12）。ここでは Qt の BlockingQueuedConnection に
    # 委ね、共有可変状態を持たない形に置き換えている。

    _SESSION_OVERRIDE_DECISION = {
        ExistingFileMode.OVERWRITE: OverwriteDecision.OVERWRITE,
        ExistingFileMode.SKIP: OverwriteDecision.SKIP,
        ExistingFileMode.APPEND: OverwriteDecision.APPEND,
    }

    @Slot(str, result=str)
    def ask_existing_file_decision(self, file_path_str: str) -> str:
        """GUI スレッドで実行され、ワーカーへ決定を文字列で返す。

        Qt のメタオブジェクト経由で Enum をそのまま渡すのは環境差があるため、
        OverwriteDecision の名前（"OVERWRITE" / "SKIP" / "APPEND"）で受け渡しする。
        """
        if self._is_shutting_down:
            return OverwriteDecision.SKIP.name
        if self._session_mode_override is not None:
            return self._SESSION_OVERRIDE_DECISION[self._session_mode_override].name
        return self._ask_overwrite_confirmation(Path(file_path_str)).name

    def _make_decision_requester(self) -> Callable[[Path], OverwriteDecision]:
        """ワーカースレッドから GUI スレッドの ask_existing_file_decision を
        同期呼び出しするブリッジを作る（design.md 4.1節）。

        ダイアログが本当に必要なのは「ASK モードで、まだ『常に〜』が押されていない」
        ときだけ。それ以外は GUI スレッドへの BlockingQueuedConnection を張らずに
        ワーカー側で即決する:
        - 終了処理中は SKIP（closeEvent が thread.wait 中だと invokeMethod がデッドロック
          しうるため、往復自体を回避する）
        - セッション内オーバーライド（「常に上書き/スキップ/追記」）が決まっていれば
          その決定を返す（10K 枚で 10K 回の同期クロススレッド呼び出しを省く）
        """
        def resolve(file_path: Path) -> OverwriteDecision:
            if self._is_shutting_down:
                return OverwriteDecision.SKIP
            override = self._session_mode_override  # GIL-atomic な単一参照の読み取り
            if override is not None:
                return self._SESSION_OVERRIDE_DECISION[override]

            result = QMetaObject.invokeMethod(
                self, "ask_existing_file_decision",
                Qt.ConnectionType.BlockingQueuedConnection,
                Q_RETURN_ARG(str), Q_ARG(str, str(file_path)),
            )
            try:
                return OverwriteDecision[str(result)]
            except KeyError:
                # 戻り値取得に失敗した環境では、既存ファイルに触れない側へ倒す
                write_debug_log(f"ask_existing_file_decision: 想定外の戻り値 {result!r} -> SKIP として扱います")
                return OverwriteDecision.SKIP
        return resolve

    def _ask_overwrite_confirmation(self, file_path: Path) -> OverwriteDecision:
        """実際にダイアログを表示する。GUI スレッドで実行されること（spec.md 6.2節）。

        上段 [上書き] [スキップ] [追記] / 下段 [常に上書き] [常にスキップ] [常に追記]。
        「常に〜」を選ぶとセッション内オーバーライドを設定し、以降は確認を省略する。
        追記系のボタンはテキスト出力モード（captioner / VLM）では表示しない
        （追記の可否は「キャプション挿入位置」トグルが担うため、ここでは出さない）。
        """
        is_captioner = self._is_text_output_mode()

        msg = QMessageBox(self)
        msg.setWindowTitle(self.locale_manager.get_string("MainWindow", "Overwrite_Confirmation_Title"))
        # REQ-8B.6 / R25-2: どのファイルか分かるよう、入力フォルダからの相対パスで示す。
        try:
            shown_path = str(file_path.relative_to(Path(self.settings.paths.input_dir)))
        except ValueError:
            shown_path = str(file_path)
        msg.setText(self.locale_manager.get_string(
            "MainWindow", "Overwrite_Confirmation_Message", path_name=shown_path))
        msg.setIcon(QMessageBox.Icon.Question)

        btn_yes = msg.addButton(self.locale_manager.get_string("MainWindow", "Overwrite"), QMessageBox.ButtonRole.YesRole)
        btn_skip = msg.addButton(self.locale_manager.get_string("MainWindow", "Skip"), QMessageBox.ButtonRole.NoRole)
        btn_append = None if is_captioner else msg.addButton(
            self.locale_manager.get_string("MainWindow", "Append_Button"), QMessageBox.ButtonRole.AcceptRole)
        btn_yes_all = msg.addButton(self.locale_manager.get_string("MainWindow", "Always_Overwrite"), QMessageBox.ButtonRole.YesRole)
        btn_no_all = msg.addButton(self.locale_manager.get_string("MainWindow", "Always_Skip"), QMessageBox.ButtonRole.NoRole)
        btn_append_all = None if is_captioner else msg.addButton(
            self.locale_manager.get_string("MainWindow", "Always_Append_Button"), QMessageBox.ButtonRole.AcceptRole)

        msg.exec()
        clicked = msg.clickedButton()
        # REQ-5.6 / R20-3: ファイルごとに作るので、使い終わったら破棄する
        # （親の子として残り続け、大量ファイルで蓄積していた）。
        msg.deleteLater()

        if clicked == btn_yes_all:
            self._session_mode_override = ExistingFileMode.OVERWRITE
            return OverwriteDecision.OVERWRITE
        if clicked == btn_no_all:
            self._session_mode_override = ExistingFileMode.SKIP
            return OverwriteDecision.SKIP
        if btn_append_all is not None and clicked == btn_append_all:
            self._session_mode_override = ExistingFileMode.APPEND
            return OverwriteDecision.APPEND
        if clicked == btn_yes:
            return OverwriteDecision.OVERWRITE
        if btn_append is not None and clicked == btn_append:
            return OverwriteDecision.APPEND
        # btn_skip、ダイアログを閉じた場合（clicked is None）はいずれもスキップ扱い
        return OverwriteDecision.SKIP

    @Slot(str)
    def _update_input_dir(self, text: str):
        """Updates the input directory path in the settings.

        REQ-8D.1 / R26-1: 相対パスは永続化前に絶対化する（起動時の CWD で意味が
        変わらないように）。
        """
        if not text:
            self.settings.paths.input_dir = text
            return
        path = Path(text).expanduser()
        self.settings.paths.input_dir = str(path if path.is_absolute() else path.absolute())
