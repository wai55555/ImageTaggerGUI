"""VLM 設定ダイアログ（260901_VLM_design.md 6.3節 / implement_plan 7章）。

通常画面に複雑な HTTP 設定は出さず、ここで管理する:
  - キャプションプロファイル（表示のみ）
  - 実行モード（内蔵経路 / カスタム接続単独）
  - 経路（内蔵接続の有効・APIキー・診断）と、失敗時のプロバイダー切替可否
  - 接続経路とプロバイダー側の料金注意
  - 詳細な出力設定（プロンプトモード・詳細度・文数・キャラクター名・Markdown・最大トークン）
  - カスタム接続の追加・編集・削除
"""
from __future__ import annotations

import dataclasses
from typing import Callable

from PySide6.QtCore import Qt, QThread, QTimer, Slot
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
    QFrame, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QInputDialog, QMessageBox, QPushButton, QRadioButton, QScrollArea, QSizePolicy,
    QSpinBox, QVBoxLayout, QWidget,
)

import vlm_catalog_update
import vlm_config
import vlm_connections
import vlm_models
import vlm_profiles
import vlm_secrets
import app_settings
from utils import write_debug_log
from custom_connection_dialog import CustomConnectionDialog
from vlm_connections import ConnectionKind, VlmConnection
from vlm_diagnostics import DiagStatus, format_report_lines, status_label
from vlm_errors import VlmAttemptError, attempt_error_text
from vlm_model_list import (
    ModelCatalogEntry, catalog_entry_from_id, filter_vlm_catalog,
)
from vlm_prompt_preview import PromptPreviewRoute, build_prompt_preview
from vlm_prompt_preview_dialog import VlmPromptPreviewDialog
from vlm_worker import VlmDiagnosticsWorker, VlmModelListWorker

GetString = Callable[..., str]

# 出力設定コンボの選択肢。表示ラベルは locale（[Vlm] Opt_*）から引くので、ここは
# 保存値（config.ini に書く文字列）だけを持つ。
# 出力言語は今は "en" 固定（プロンプトが英語前提）。将来対応言語が増えたらここへ
# 足せば UI に出る。当面はコンボを無効化してグレー表示する。
_LANGUAGE_KEYS = ["en"]
_DETAIL_KEYS = ["standard", "detailed", "maximum_detail"]
_SENTENCE_KEYS = ["automatic_long_detailed", "1", "2", "3", "4", "5"]
_CHARNAME_KEYS = ["do_not_identify", "explicit_only", "allow_guessing"]
_MARKDOWN_KEYS = ["disabled", "allowed"]
_PROMPT_MODE_KEYS = ["standard", "dataset_long", "short_tags"]

# フォールバック経路グリッドの列。up/down は1セルに横並びで入れる。
(_ROUTE_COL_UPDOWN, _ROUTE_COL_ENABLED, _ROUTE_COL_NAME, _ROUTE_COL_MODEL,
 _ROUTE_COL_LIST, _ROUTE_COL_REGISTER, _ROUTE_COL_STATUS, _ROUTE_COL_DIAG) = range(8)

# 「おすすめ / すべて表示」切替ボタンをタブ風に見せるQSS。palette(highlight)/palette(mid)は
# OSのテーマ(ダーク/ライト)へ自動追従するため、決め打ちの色コードは使わない。
_ROUTES_MODE_BTN_QSS = """
QPushButton#routesModeBtn {
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0px;
    padding: 4px 12px;
    background: transparent;
}
QPushButton#routesModeBtn:checked {
    border-bottom: 2px solid palette(highlight);
    font-weight: 600;
}
QPushButton#routesModeBtn:hover:!checked {
    border-bottom: 2px solid palette(mid);
}
"""

# 経路グリッドの行間隔(px)。「おすすめ」は1〜2行想定で余白を広めに、
# 「すべて表示」は10行を詰めて並べるため現行の4pxを維持する。
_ROUTES_GRID_VSPACING = {"recommended": 10, "all": 4}

# カスタム接続リストの各項目に connection_id を持たせるための data role。
# Qt.ItemDataRole.UserRole は 0x0100(256) で、アプリ独自 role はそこから数える。
# 生の 1000 を直接渡していたので、Qt の標準 role なのか独自 role なのかコードから
# 判別できなかった（1000 自体は標準 role とは衝突しないが、名前が無いのが問題）。
_CUSTOM_CONNECTION_ID_ROLE = Qt.ItemDataRole.UserRole + 1

# ダイアログの下限サイズと、画面に対して残す余白(タスクバー・ウィンドウ枠ぶん)。
# 初期サイズのクランプ(__init__)と、後から経路欄に合わせて動かす最小幅
# (_sync_min_width_to_content)の両方で同じ値を使う。片方だけが画面サイズを
# 考慮していると「画面より広く、しかも縮められない」状態になる。
_DIALOG_MIN_WIDTH = 520
_DIALOG_MIN_HEIGHT = 400
_SCREEN_MARGIN = 80

# REQ-5.9 / R18-7: 正本は vlm_connections.BUILTIN_SECRET_REFS（二重定義しない）。
_BUILTIN_SECRET_REF = vlm_connections.BUILTIN_SECRET_REFS
# 各サービスの「APIキー取得ページ」。key_url が直接キー作成ページ、login_url は
# 未ログイン時に案内する入口。instructions_key は locale の説明文キー。
_PROVIDER_KEY_INFO = {
    "gemini": {
        "key_url": "https://aistudio.google.com/app/api-keys",
        "login_url": "https://aistudio.google.com/",
        "instructions_key": "ApiKey_Steps_Gemini",
    },
    "openrouter": {
        "key_url": "https://openrouter.ai/workspaces/default/keys",
        "login_url": "https://openrouter.ai/",
        "instructions_key": "ApiKey_Steps_OpenRouter",
    },
    "cloudflare": {
        "key_url": "https://dash.cloudflare.com/?to=/:account/ai/workers-ai",
        "login_url": "https://dash.cloudflare.com/sign-up",
        "instructions_key": "ApiKey_Steps_Cloudflare",
    },
    "groq": {
        "key_url": "https://console.groq.com/keys",
        "login_url": "https://console.groq.com/login",
        "instructions_key": "ApiKey_Steps_Groq",
    },
    "nvidia": {
        "key_url": "https://build.nvidia.com/settings/api-keys",
        "login_url": "https://build.nvidia.com/login",
        "instructions_key": "ApiKey_Steps_Nvidia",
    },
    # "mistral": {  # Pixtral内蔵経路は一時停止
    #     "key_url": "https://console.mistral.ai/api-keys",
    #     "login_url": "https://console.mistral.ai/",
    #     "instructions_key": "ApiKey_Steps_Mistral",
    # },
    "huggingface": {
        "key_url": "https://huggingface.co/settings/tokens",
        "login_url": "https://huggingface.co/login",
        "instructions_key": "ApiKey_Steps_HuggingFace",
    },
    "vercel": {
        # Team slugを含むキー画面URLはアカウントごとに異なるため、共通のDashboard入口。
        "key_url": "https://vercel.com/dashboard",
        "login_url": "https://vercel.com/login",
        "instructions_key": "ApiKey_Steps_Vercel",
    },
    "openai": {
        "key_url": "https://platform.openai.com/api-keys",
        "login_url": "https://platform.openai.com/login",
        "instructions_key": "ApiKey_Steps_OpenAI",
    },
    "anthropic": {
        "key_url": "https://console.anthropic.com/settings/keys",
        "login_url": "https://console.anthropic.com/",
        "instructions_key": "ApiKey_Steps_Anthropic",
    },
    "xai": {
        "key_url": "https://console.x.ai/welcome?path=%2Fapi-keys",
        "login_url": "https://console.x.ai/",
        "instructions_key": "ApiKey_Steps_Xai",
    },
    # OVHcloud は日本居住者環境で実機検証できるまで無効。
    # "ovhcloud": {
    #     "key_url": "https://www.ovh.com/manager/#/public-cloud/",
    #     "login_url": "https://www.ovh.com/auth/",
    #     "instructions_key": "ApiKey_Steps_OVHcloud",
    # },
}


class VlmSettingsDialog(QDialog):
    def __init__(self, settings, get_string: GetString, parent: QWidget | None = None):
        super().__init__(parent)
        self._settings = settings
        self._vlm = settings.vlm
        self._vlm_before_dialog = dataclasses.replace(self._vlm)
        self._dialog_saved = False
        self._immediate_settings_saved = False
        self._t = get_string
        self._custom_connections: list[dict] = vlm_config.load_custom_connections()
        self._diag_thread: QThread | None = None
        self._diag_worker: VlmDiagnosticsWorker | None = None
        self._diag_pending_profile_id: str | None = None
        self._pending_done: int | None = None
        # 空の model_profile_id を表示上の既定プロファイルで埋めても、
        # 利用者が選択を変えるまでは「明示選択」として保存しない。
        self._profile_selection_changed = False
        # タブ選択(おすすめ/すべて表示)はconfig.iniへ永続化しない。ダイアログを
        # 開くたびに常に「おすすめ」から始める(260922_vlm_fallback_ui_candidate_c_plan.md 3節)。
        self._routes_view_mode: str = "recommended"
        # REQ-19/REQ-20: 「モデル一覧を取得」で見つけた未登録 ID と、束ね候補に使う
        # プロバイダー別 VLM ID 一覧（ダイアログを開いている間だけ保持）。
        self._new_model_ids: list[tuple[str, str]] = []
        self._recent_catalogs: dict[str, list[str]] = {}
        self.setWindowTitle(get_string("Vlm", "Settings_Title"))
        self.setMinimumWidth(_DIALOG_MIN_WIDTH)
        self._build()
        self._load()
        self._warn_about_broken_config_files()
        # スクロール領域は使わない(過去に導入したが、ウィンドウの手動拡縮に内容が
        # 追従しない・幅も高さも self.sizeHint() が中身の自然なサイズを反映しなく
        # なる等の表示バグの元だった)。自然なサイズのまま開き、画面より大きい
        # 場合だけ縮小する(ダイアログ自体はユーザーが手でリサイズ・移動できる)。
        screen = self.screen() or QApplication.primaryScreen()
        hint = self.sizeHint()
        if screen:
            avail = screen.availableGeometry()
            target_w = min(hint.width(), max(avail.width() - _SCREEN_MARGIN,
                                             _DIALOG_MIN_WIDTH))
            target_h = min(hint.height(), max(avail.height() - _SCREEN_MARGIN,
                                              _DIALOG_MIN_HEIGHT))
        else:
            target_w, target_h = hint.width(), hint.height()
        self.resize(target_w, target_h)

    def _opts(self, prefix: str, keys: list[str]) -> list[tuple[str, str]]:
        """保存値 key と locale から引いた表示ラベルの組にする（[Vlm] <prefix>_<key>）。"""
        return [(k, self._t("Vlm", f"{prefix}_{k}")) for k in keys]

    def _warn_about_broken_config_files(self) -> None:
        """REQ-4.2: 壊れた VLM JSON を「空として開いた」ように見せない。

        読み込めなかったファイル名を明示し、保存時にはバックアップすることを伝える。
        """
        problems = vlm_config.load_problems()
        if not problems:
            return
        names = ", ".join(sorted(problems))
        QMessageBox.warning(
            self, self._t("Vlm", "Settings_Title"),
            self._t("Vlm", "Config_Broken_Message", names=names))

    def _build(self) -> None:
        root = QVBoxLayout(self)

        prof = QGroupBox(self._t("Vlm", "Settings_Profile"))
        pf = QFormLayout(prof)
        prow = QHBoxLayout()
        self.profile_combo = QComboBox()
        prow.addWidget(self.profile_combo, 1)
        self.profile_new_btn = QPushButton(self._t("Vlm", "Profile_New"))
        self.profile_dup_btn = QPushButton(self._t("Vlm", "Profile_Duplicate"))
        self.profile_edit_btn = QPushButton(self._t("Vlm", "Profile_Edit"))
        self.profile_del_btn = QPushButton(self._t("Vlm", "Profile_Delete"))
        self.profile_draft_btn = QPushButton(self._t("Vlm", "Profile_Draft_From_Model"))
        self.profile_draft_btn.setToolTip(self._t("Vlm", "Profile_Draft_From_Model_Tooltip"))
        self.profile_draft_btn.setEnabled(False)
        self.profile_draft_btn.clicked.connect(self._draft_profile)
        self.profile_new_btn.clicked.connect(self._new_profile)
        self.profile_dup_btn.clicked.connect(self._dup_profile)
        self.profile_edit_btn.clicked.connect(self._edit_profile)
        self.profile_del_btn.clicked.connect(self._del_profile)
        for b in (self.profile_new_btn, self.profile_dup_btn, self.profile_edit_btn,
                  self.profile_del_btn, self.profile_draft_btn):
            prow.addWidget(b)
        pf.addRow(self._t("Vlm", "Settings_Caption_Profile"), prow)
        self.profile_canon_label = QLabel()
        self.profile_canon_label.setStyleSheet("color: gray;")
        self.profile_canon_label.setWordWrap(True)
        pf.addRow("", self.profile_canon_label)
        root.addWidget(prof)
        self._reload_profiles()

        mode = QGroupBox(self._t("Vlm", "Settings_Exec_Mode"))
        mv = QVBoxLayout(mode)
        self.mode_builtin = QRadioButton(self._t("Vlm", "Settings_Mode_Builtin"))
        self.mode_custom = QRadioButton(self._t("Vlm", "Settings_Mode_Custom"))
        row = QHBoxLayout()
        row.addWidget(self.mode_custom)
        self.custom_select = QComboBox()
        row.addWidget(self.custom_select, 1)
        mv.addWidget(self.mode_builtin)
        mv.addLayout(row)
        root.addWidget(mode)

        routes = QGroupBox(self._t("Vlm", "Settings_Routes"))
        rv = QVBoxLayout(routes)
        self._route_rows: dict[str, dict] = {}
        # 経路の優先順位はこのリストの順。▲▼ ボタンで並べ替える。
        self._route_order: list[str] = []

        # 「おすすめ / すべて表示」切替(260922_vlm_fallback_ui_candidate_c_plan.md 2.1節)。
        # 本物のQTabWidgetで行ウィジェットを複製せず、同じ _routes_grid の表示フィルタを
        # 切り替えるだけにする(状態の二重管理を避けるため、同計画1節)。
        mode_row = QHBoxLayout()
        mode_row.setContentsMargins(0, 0, 0, 0)
        mode_row.setSpacing(4)
        self.routes_mode_recommended = QPushButton(self._t("Vlm", "Settings_Routes_Mode_Recommended"))
        self.routes_mode_all = QPushButton(self._t("Vlm", "Settings_Routes_Mode_All"))
        for b in (self.routes_mode_recommended, self.routes_mode_all):
            b.setObjectName("routesModeBtn")
            b.setStyleSheet(_ROUTES_MODE_BTN_QSS)
            b.setCheckable(True)
            mode_row.addWidget(b)
        mode_row.addStretch(1)
        self.routes_mode_recommended.setChecked(True)
        self._routes_mode_group = QButtonGroup(self)
        self._routes_mode_group.setExclusive(True)
        self._routes_mode_group.addButton(self.routes_mode_recommended)
        self._routes_mode_group.addButton(self.routes_mode_all)
        self.routes_mode_recommended.toggled.connect(
            lambda on: on and self._set_routes_view_mode("recommended"))
        self.routes_mode_all.toggled.connect(
            lambda on: on and self._set_routes_view_mode("all"))
        rv.addLayout(mode_row)
        rv.addSpacing(6)

        # 経路行は QGridLayout で組む。行ごとに別レイアウトにすると、プロバイダー名や
        # モデルID・状態ラベルの文字幅の違いで列がガタガタにずれるため（グリッドなら
        # 各列が全行の最大幅にそろう）。モデルID列だけ伸縮させて余白を吸わせる。
        self._routes_grid = QGridLayout()
        self._routes_grid.setContentsMargins(0, 0, 0, 0)
        self._routes_grid.setHorizontalSpacing(6)
        self._routes_grid.setVerticalSpacing(_ROUTES_GRID_VSPACING[self._routes_view_mode])
        self._routes_grid.setColumnStretch(_ROUTE_COL_MODEL, 1)
        # 「すべて表示」(最大10行)をそのまま並べるとダイアログの縦がとても長くなる
        # (実測: プロファイルによっては1000px近い)。経路欄だけを約4行分の高さで
        # 固定し、それを超える分はここだけスクロールさせる(ダイアログ全体は
        # スクロールさせない - 過去にダイアログ全体を包んで幅・高さとも
        # self.sizeHint() が壊れた反省から、ここでは高さ・幅とも
        # _relayout_routes() で明示的に設定し、QScrollArea自身の自動サイズ計算には
        # 頼らない)。
        routes_content = QWidget()
        routes_content.setLayout(self._routes_grid)
        self._routes_scroll = QScrollArea()
        self._routes_scroll.setWidgetResizable(True)
        self._routes_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._routes_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._routes_scroll.setWidget(routes_content)
        rv.addWidget(self._routes_scroll)
        # REQ-18: 選択中プロファイルの全 binding が未確認（vlm_capable が真でない）
        # 場合、選択は維持したまま生成できない。黙って失敗させず理由を出す。
        self.profile_route_warning = QLabel()
        self.profile_route_warning.setStyleSheet("color: #b45f06;")
        self.profile_route_warning.setWordWrap(True)
        self.profile_route_warning.setVisible(False)
        rv.addWidget(self.profile_route_warning)
        self._routes_empty_label = QLabel()
        self._routes_empty_label.setStyleSheet("color: gray;")
        self._routes_empty_label.setWordWrap(True)
        self._routes_empty_label.setVisible(False)
        rv.addWidget(self._routes_empty_label)
        self.profile_combo.currentIndexChanged.connect(self._on_profile_changed)
        # REQ-23: 同一性判定を廃止し、判定なしの単純切替だけを設定で選べるようにする。
        # 既定オフ（切替先が有料経路だと課金されうるため）。説明文に課金の可能性を明記する。
        self.fallback_check = QCheckBox(self._t("Vlm", "Settings_Provider_Fallback"))
        self.fallback_check.setToolTip(self._t("Vlm", "Settings_Provider_Fallback_Tooltip"))
        rv.addWidget(self.fallback_check)
        self.route_cost_note = QLabel(self._t("Vlm", "Settings_Route_Cost_Note"))
        self.route_cost_note.setStyleSheet("color: gray;")
        self.route_cost_note.setToolTip(self._t("Vlm", "Settings_Route_Cost_Note"))
        rv.addWidget(self.route_cost_note)
        root.addWidget(routes)

        self._build_catalog_group(root)

        det = QGroupBox(self._t("Vlm", "Settings_Detail"))
        dfrm = QFormLayout(det)
        self.prompt_mode_combo = _combo(self._opts("Opt_PromptMode", _PROMPT_MODE_KEYS))
        self.prompt_mode_combo.setToolTip(self._t("Vlm", "Settings_PromptMode_Tooltip"))
        self.detail_combo = _combo(self._opts("Opt_Detail", _DETAIL_KEYS))
        self.sentence_combo = _combo(self._opts("Opt_Sentence", _SENTENCE_KEYS))
        self.charname_combo = _combo(self._opts("Opt_CharName", _CHARNAME_KEYS))
        self.markdown_combo = _combo(self._opts("Opt_Markdown", _MARKDOWN_KEYS))
        self.language_combo = _combo(self._opts("Opt_Language", _LANGUAGE_KEYS))
        # 当面は English 固定。選択式にしておくが操作不可（グレー）にする。
        self.language_combo.setEnabled(len(_LANGUAGE_KEYS) > 1)
        self.language_combo.setToolTip(self._t("Vlm", "Settings_Language_Fixed_Tooltip"))
        self.max_tokens = QSpinBox()
        # 入力範囲は GenerationProfile.from_mapping() の補正と同じ境界にする
        # （UIで入れられる値が保存時に黙って丸められる、の逆も起きないように）。
        self.max_tokens.setRange(vlm_profiles.MIN_MAX_OUTPUT_TOKENS,
                                 vlm_profiles.MAX_MAX_OUTPUT_TOKENS)
        dfrm.addRow(self._t("Vlm", "Settings_PromptMode"), self.prompt_mode_combo)
        dfrm.addRow(self._t("Vlm", "Settings_Language"), self.language_combo)
        dfrm.addRow(self._t("Vlm", "Settings_DetailLevel"), self.detail_combo)
        dfrm.addRow(self._t("Vlm", "Settings_SentenceMode"), self.sentence_combo)
        dfrm.addRow(self._t("Vlm", "Settings_CharName"), self.charname_combo)
        dfrm.addRow(self._t("Vlm", "Settings_Markdown"), self.markdown_combo)
        dfrm.addRow(self._t("Vlm", "Settings_MaxTokens"), self.max_tokens)
        self.prompt_preview_btn = QPushButton(self._t("Vlm", "PromptPreview_Button"))
        self.prompt_preview_btn.setToolTip(self._t("Vlm", "PromptPreview_Button_Tooltip"))
        self.prompt_preview_btn.clicked.connect(self._open_prompt_preview)
        dfrm.addRow("", self.prompt_preview_btn)
        root.addWidget(det)
        self.prompt_mode_combo.currentIndexChanged.connect(self._on_prompt_mode_changed)

        cust = QGroupBox(self._t("Vlm", "Settings_Custom"))
        cvv = QVBoxLayout(cust)
        self.custom_list = QListWidget()
        cvv.addWidget(self.custom_list)
        cbtns = QHBoxLayout()
        self.add_custom_btn = QPushButton(self._t("Vlm", "Settings_Custom_Add"))
        self.edit_custom_btn = QPushButton(self._t("Vlm", "Settings_Custom_Edit"))
        self.del_custom_btn = QPushButton(self._t("Vlm", "Settings_Custom_Delete"))
        self.add_custom_btn.clicked.connect(self._add_custom)
        self.edit_custom_btn.clicked.connect(self._edit_custom)
        self.del_custom_btn.clicked.connect(self._delete_custom)
        for b in (self.add_custom_btn, self.edit_custom_btn, self.del_custom_btn):
            cbtns.addWidget(b)
        cvv.addLayout(cbtns)
        root.addWidget(cust)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Save).clicked.connect(self._on_save)
        buttons.button(QDialogButtonBox.StandardButton.Close).clicked.connect(self.reject)
        root.addWidget(buttons)

        self.mode_custom.toggled.connect(lambda on: self.custom_select.setEnabled(on))

    # --- モデルカタログ（REQ-7/REQ-10/REQ-11/REQ-12） -------------------------
    def _build_catalog_group(self, root: QVBoxLayout) -> None:
        catalog = QGroupBox(self._t("Vlm", "Settings_Catalog"))
        cl = QFormLayout(catalog)
        self.catalog_auto_check = QCheckBox(self._t("Vlm", "Settings_Catalog_AutoUpdate"))
        self.catalog_auto_check.setToolTip(
            self._t("Vlm", "Settings_Catalog_AutoUpdate_Tooltip"))
        cl.addRow(self.catalog_auto_check)
        self.catalog_url_edit = QLineEdit()
        self.catalog_url_edit.setPlaceholderText(vlm_catalog_update.DEFAULT_CATALOG_URL)
        self.catalog_url_edit.setToolTip(self._t("Vlm", "Settings_Catalog_Url_Tooltip"))
        cl.addRow(self._t("Vlm", "Settings_Catalog_Url"), self.catalog_url_edit)
        self.catalog_info_label = QLabel()
        self.catalog_info_label.setWordWrap(True)
        cl.addRow(self._t("Vlm", "Settings_Catalog_Info"), self.catalog_info_label)
        check_row = QHBoxLayout()
        self.catalog_check_btn = QPushButton(self._t("Vlm", "Settings_Catalog_CheckNow"))
        self.catalog_check_btn.clicked.connect(self._check_catalog_now)
        check_row.addWidget(self.catalog_check_btn)
        self.catalog_status_label = QLabel()
        self.catalog_status_label.setWordWrap(True)
        self.catalog_status_label.setStyleSheet("color: gray;")
        check_row.addWidget(self.catalog_status_label, 1)
        cl.addRow("", check_row)
        root.addWidget(catalog)

    def _refresh_catalog_info(self) -> None:
        info = vlm_catalog_update.catalog_info(self._vlm)
        source_key = ("Settings_Catalog_Source_Remote" if info["source"] == "remote"
                      else "Settings_Catalog_Source_Bundled")
        updated = info["updated_at"] or "-"
        self.catalog_info_label.setText(
            self._t("Vlm", "Settings_Catalog_Version",
                    version=info["version"], source=self._t("Vlm", source_key))
            + " / " + self._t("Vlm", "Settings_Catalog_Updated", date=updated))
        self.catalog_status_label.setText(
            self._t("Vlm", "Settings_Catalog_LastCheck",
                    result=self._catalog_check_text(info["last_check"])))

    def _catalog_check_text(self, record: dict) -> str:
        if not record:
            return self._t("Vlm", "Catalog_Status_None")
        status = str(record.get("status", ""))
        key = {
            vlm_catalog_update.STATUS_ADOPTED: "Catalog_Status_Adopted",
            vlm_catalog_update.STATUS_UNCHANGED: "Catalog_Status_Unchanged",
            vlm_catalog_update.STATUS_NOT_NEWER: "Catalog_Status_NotNewer",
            vlm_catalog_update.STATUS_INVALID: "Catalog_Status_Invalid",
            vlm_catalog_update.STATUS_NETWORK_ERROR: "Catalog_Status_NetworkError",
            vlm_catalog_update.STATUS_SKIPPED: "Catalog_Status_Skipped",
        }.get(status)
        if key is None:
            return status or self._t("Vlm", "Catalog_Status_None")
        return self._t("Vlm", key, version=str(record.get("version", "")),
                       detail=str(record.get("detail", "")))

    def _check_catalog_now(self) -> None:
        """手動確認（TTL を無視する強制更新。採用判定は迂回しない。REQ-7）。"""
        if getattr(self, "_catalog_thread", None) is not None:
            return
        from workers import VlmCatalogUpdateWorker
        self.catalog_check_btn.setEnabled(False)
        self.catalog_status_label.setText(self._t("Vlm", "Settings_Catalog_Checking"))
        self._catalog_thread = QThread(self)
        self._catalog_worker = VlmCatalogUpdateWorker(
            self._vlm, url=self.catalog_url_edit.text().strip(),
            selection_id=self._vlm_before_dialog.model_profile_id)
        self._catalog_worker.moveToThread(self._catalog_thread)
        self._catalog_thread.started.connect(self._catalog_worker.run)
        self._catalog_worker.finished.connect(self._on_catalog_checked)
        self._catalog_worker.finished.connect(self._catalog_thread.quit)
        self._catalog_thread.finished.connect(self._catalog_cleanup)
        self._catalog_thread.start()

    @Slot(object)
    def _on_catalog_checked(self, result) -> None:
        self._vlm.catalog_last_check = result.as_check_record()
        # ETag / 最終取得成功時刻はカタログ本体ではなく設定側に記録する（REQ-7）。
        self._persist_immediate_settings()
        self._refresh_catalog_info()

    def _catalog_cleanup(self) -> None:
        if getattr(self, "_catalog_worker", None) is not None:
            self._catalog_worker.deleteLater()
            self._catalog_worker = None
        if getattr(self, "_catalog_thread", None) is not None:
            self._catalog_thread.deleteLater()
            self._catalog_thread = None
        if hasattr(self, "catalog_check_btn"):
            self.catalog_check_btn.setEnabled(True)
        self._finish_pending_done_if_ready()

    def _make_route_row(self, conn) -> dict:
        # up/down は1つのグリッドセルに収めるため小さなコンテナにまとめる。
        updown = QWidget()
        ud = QHBoxLayout(updown)
        ud.setContentsMargins(0, 0, 0, 0)
        ud.setSpacing(2)
        up = QPushButton("▲")
        down = QPushButton("▼")
        up.setFixedWidth(28)
        down.setFixedWidth(28)
        ud.addWidget(up)
        ud.addWidget(down)
        up.clicked.connect(lambda _=False, cid=conn.connection_id: self._move_route(cid, -1))
        down.clicked.connect(lambda _=False, cid=conn.connection_id: self._move_route(cid, +1))
        enabled = QCheckBox()
        name = QLabel(conn.display_name)
        # プロバイダー名は全行の左端をそろえる。Cloudflareの表示名は短い固定名にする。
        name.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        model_combo = QComboBox()
        model_combo.setEditable(True)
        model_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        model_combo.setMinimumWidth(190)
        model_combo.lineEdit().setPlaceholderText(self._t("Vlm", "Settings_Route_ModelId"))
        model_combo.setToolTip(self._t("Vlm", "Settings_Route_ModelId_Tooltip"))
        if conn.model_id:
            model_combo.addItem(conn.model_id)
            model_combo.setCurrentText(conn.model_id)
        else:
            model_combo.setCurrentText("")
        model_combo.lineEdit().editingFinished.connect(
            lambda cid=conn.connection_id: self._on_model_id_edited(cid))
        model_combo.activated.connect(
            lambda _i, cid=conn.connection_id: self._on_model_id_edited(cid))
        list_btn = QPushButton(self._t("Vlm", "Settings_Route_FetchModels"))
        list_btn.setToolTip(self._t("Vlm", "Settings_Route_FetchModels_Tooltip"))
        list_btn.clicked.connect(lambda _=False, cid=conn.connection_id: self._fetch_models(cid))
        register_btn = QPushButton(self._t("Vlm", "Settings_Register_ApiKey"))
        register_btn.clicked.connect(lambda _=False, cid=conn.connection_id: self._open_api_key_dialog(cid))
        status = QLabel()
        # 状態文は言語・保存場所・確認済み表示の組み合わせで長さが変わるため、
        # 「すべて表示」(10行)では列幅を文字列に追従させない。全文はツールチップへ残し、
        # 表示は必要なら省略する。「おすすめ」(1〜2行)では逆に幅を解放し、_relayout_routes()
        # がモードに応じて最大幅とsizePolicyを切り替える(260922_vlm_fallback_ui_candidate_c_plan.md 2.2節)。
        status.setMinimumWidth(180)
        status.setMaximumWidth(180)
        status.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        status.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        diag_btn = QPushButton(self._t("Vlm", "Settings_Diagnose"))
        diag_btn.clicked.connect(lambda _=False, cid=conn.connection_id: self._diagnose_one(cid))
        return {
            "updown": updown, "up": up, "down": down, "name": name,
            "enabled": enabled, "model_edit": model_combo, "list_btn": list_btn,
            "register": register_btn,
            "status": status, "diag_btn": diag_btn,
            "secret_ref": _BUILTIN_SECRET_REF.get(conn.connection_id, conn.auth.secret_ref),
            "conn": conn,
        }

    _ROUTE_CELLS = (
        ("updown", _ROUTE_COL_UPDOWN), ("enabled", _ROUTE_COL_ENABLED),
        ("name", _ROUTE_COL_NAME), ("model_edit", _ROUTE_COL_MODEL),
        ("list_btn", _ROUTE_COL_LIST), ("register", _ROUTE_COL_REGISTER),
        ("status", _ROUTE_COL_STATUS), ("diag_btn", _ROUTE_COL_DIAG),
    )

    def _rebuild_routes(self) -> None:
        """内蔵経路の行を作り直す。全プロバイダーを出し、選択プロファイルに binding が
        あるものはその model_id を、無いものは空欄（＝ここに実 ID を入れて接続を試す）。"""
        for r in self._route_rows.values():
            for key in ("updown", "enabled", "name", "model_edit", "list_btn",
                        "register", "status", "diag_btn"):
                w = r[key]
                w.setParent(None)
                w.deleteLater()
        self._route_rows.clear()
        self._route_order.clear()
        profile = vlm_config.resolve_model_profile(self._vlm)
        if hasattr(self, "profile_canon_label"):
            self.profile_canon_label.setText(
                self._t("Vlm", "Settings_Profile_Canonical",
                        id=profile.canonical_model_id) if profile is not None else "")
        if hasattr(self, "profile_route_warning"):
            capable = profile is not None and profile.has_capable_binding()
            self.profile_route_warning.setVisible(not capable)
            if not capable:
                self.profile_route_warning.setText(self._t(
                    "Vlm", "Settings_Profile_No_Capable_Route",
                    profile=(profile.display_name if profile is not None
                             else self._vlm.model_profile_id)))
        conns = [c for c in vlm_config.build_connection_map(self._vlm, profile).values()
                 if c.kind is ConnectionKind.BUILTIN]
        order = vlm_config.ordered_builtin_provider_ids(self._vlm, profile)
        conns.sort(key=lambda c: order.index(c.provider_id) if c.provider_id in order else 99)
        overrides = self._vlm.model_id_override_map()
        for conn in conns:
            row = self._make_route_row(conn)
            # このプロファイルに binding が無い経路でも、APIキー登録後に公式のVLM一覧を
            # 探索・診断できるようにする。bindingがない経路は同一モデルの自動フォール
            # バックには入れないため、実行対象チェックは既定で無効化する。
            has_binding = profile is None or profile.binding_for(conn.provider_id) is not None
            row["has_binding"] = has_binding
            # ただし「モデル一覧を取得」で明示的にモデルIDを選び、手動上書きとして
            # 保存済みの経路は例外。同一モデルの保証は無くなる(=フォールバックの
            # 自動選定ロジックには乗らない)が、それを承知の上で利用者が能動的に
            # 選んだ経路なのでチェック自体は押せるようにする(過去にOpenRouter等、
            # モデル一覧に実在するIDを選んでもグレーアウトのままチェックできない
            # という報告があった)。
            has_override = bool(
                profile is not None
                and overrides.get(f"{profile.profile_id}:{conn.provider_id}"))
            row["has_override"] = has_override
            if not has_binding:
                row["name"].setStyleSheet("color: gray;")
                row["name"].setToolTip(self._t(
                    "Vlm", "Settings_Route_No_Binding_Override"
                    if has_override else "Settings_Route_No_Binding"))
                row["enabled"].setEnabled(has_override)
            self._route_rows[conn.connection_id] = row
            self._route_order.append(conn.connection_id)
        self._apply_route_states()
        # 「おすすめ」タブ表示中にチェックを外すと、その行は表示条件を満たさなくなり
        # 消える(空メッセージへ切り替わる)。_apply_route_states() の初期チェック設定が
        # 終わった後に配線し、初期化中の余分な再レイアウトを避ける。
        for r in self._route_rows.values():
            r["enabled"].toggled.connect(lambda _checked: self._relayout_routes())
        self._relayout_routes()

    def _apply_route_states(self) -> None:
        profile = vlm_config.resolve_model_profile(self._vlm)
        order = set(vlm_config.ordered_builtin_provider_ids(self._vlm, profile))
        for cid, r in self._route_rows.items():
            provider = r["conn"].provider_id
            r["enabled"].setChecked(provider in order)
            self._refresh_route_status(cid)

    def _on_profile_changed(self) -> None:
        pid = self.profile_combo.currentData()
        is_user = vlm_config.is_user_profile(pid or "")
        self.profile_edit_btn.setEnabled(is_user)
        self.profile_del_btn.setEnabled(is_user)
        if not pid or pid == self._vlm.model_profile_id:
            return
        self._profile_selection_changed = True
        self._vlm.model_profile_id = pid
        self._rebuild_routes()

    @staticmethod
    def _profile_is_selectable(profile, *, selected: bool) -> bool:
        """REQ-17/REQ-18: 新規の選択肢に出してよいプロファイルか。

        - archived とカタログ外（複写）は、選択中のときだけ表示する
        - 全 binding が未確認のプロファイルは、選択中のときだけ表示する
          （選択は維持するが、生成できる経路が無い）
        - deprecated は一覧に残す（グレー表示）
        """
        if not selected:
            if profile.status == "archived":
                return False
            if profile.origin == vlm_models.CATALOG_COPY_ORIGIN:
                return False
            if not profile.has_capable_binding():
                return False
        return True

    def _successor_name(self, profile) -> str:
        """REQ-17: 表示してよい後継名だけを返す（無ければ空）。"""
        if not profile.successor_profile_id:
            return ""
        successor = next((p for p in vlm_config.all_profiles()
                          if p.profile_id == profile.successor_profile_id), None)
        if (successor is None or successor.status != "active"
                or not successor.has_capable_binding()):
            return ""
        return successor.display_name

    def _style_profile_item(self, index: int, profile) -> None:
        """deprecated／archived／カタログ外をグレー表示し、理由をツールチップに出す。"""
        model = self.profile_combo.model()
        item = model.item(index)
        if item is None:
            return
        label_key = ""
        tip_key = ""
        if profile.status == "deprecated":
            label_key, tip_key = "Settings_Profile_Label_Deprecated", "Settings_Profile_Tip_Deprecated"
        elif profile.status == "archived":
            label_key, tip_key = "Settings_Profile_Label_Archived", "Settings_Profile_Tip_Archived"
        elif profile.origin == vlm_models.CATALOG_COPY_ORIGIN:
            label_key, tip_key = "Settings_Profile_Label_CatalogOut", "Settings_Profile_Tip_CatalogOut"
        if not label_key:
            return
        item.setText(self._t("Vlm", label_key, name=profile.display_name))
        tip = self._t("Vlm", tip_key)
        successor = self._successor_name(profile)
        if successor:
            # configparser は値前後の空白を落とすので、区切りの空白はコード側で入れる。
            tip += " " + self._t("Vlm", "Settings_Profile_Tip_Successor", name=successor)
        item.setToolTip(tip)
        item.setForeground(QBrush(QColor("gray")))

    def _reload_profiles(self, select_id: str | None = None) -> None:
        # 保存値が空（未選択）なら、表示だけ既定プロファイルに合わせる。共有設定は
        # 書き換えない（REQ-16/REQ-18: 既定解決を「明示選択」にしない）。
        want = select_id or self._vlm.model_profile_id
        if not want:
            default = vlm_config.default_model_profile()
            want = default.profile_id if default is not None else ""
        current = self._vlm.model_profile_id
        profiles = vlm_config.all_profiles()
        # A catalog copy whose save failed is resolved from the snapshot for
        # generation but is not part of all_profiles(). Show that same profile in
        # the combo so the displayed selection matches what will actually run.
        resolved = vlm_config.resolve_model_profile(self._vlm)
        if resolved is not None and not any(
                p.profile_id == resolved.profile_id for p in profiles):
            profiles.append(resolved)
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        for p in profiles:
            if not self._profile_is_selectable(p, selected=(p.profile_id == current)):
                continue
            self.profile_combo.addItem(p.display_name, p.profile_id)
            self._style_profile_item(self.profile_combo.count() - 1, p)
        i = self.profile_combo.findData(want)
        self.profile_combo.setCurrentIndex(i if i >= 0 else 0)
        self.profile_combo.blockSignals(False)
        pid = self.profile_combo.currentData() or ""
        is_user = vlm_config.is_user_profile(pid)
        self.profile_edit_btn.setEnabled(is_user)
        self.profile_del_btn.setEnabled(is_user)

    def _profile_dict_for(self, profile_id: str) -> dict:
        p = next((x for x in vlm_config.all_profiles() if x.profile_id == profile_id), None)
        if p is None:
            return {}
        payload = {
            "profile_id": p.profile_id, "display_name": p.display_name,
            "canonical_model_id": p.canonical_model_id,
            "bindings": {prov: {"model_id": b.model_id,
                                 "vlm_capable": b.vlm_capable}
                         for prov, b in p.bindings.items()},
        }
        # REQ-16: カタログ外複写の由来印を編集保存でも落とさない。
        if p.origin:
            payload["origin"] = p.origin
        return payload

    def _open_profile_editor(self, src: dict | None, *, read_only: bool = False,
                             is_draft: bool = False) -> None:
        from vlm_profile_editor import ProfileEditorDialog
        dlg = ProfileEditorDialog(self._t, src, read_only=read_only, draft=is_draft,
                                  parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted or dlg.result_profile() is None:
            return
        result = dlg.result_profile()
        with vlm_config.user_profiles_transaction():
            users = [d for d in vlm_config.load_user_profiles()
                     if d.get("profile_id") != result["profile_id"]]
            users.append(result)
            saved = vlm_config.save_user_profiles(users)
        if not saved:
            # 書き込みに失敗したのに未保存のプロファイルを選択・永続化しない。
            QMessageBox.critical(self, self._t("Vlm", "Settings_Title"),
                                 self._t("Vlm", "Settings_Save_Failed"))
            return
        self._vlm.model_profile_id = result["profile_id"]
        self._reload_profiles(result["profile_id"])
        self._rebuild_routes()

    def _new_profile(self) -> None:
        self._open_profile_editor(None)

    def _draft_profile(self) -> None:
        """REQ-19/REQ-20: 未登録 ID を選び、エディタで下書きを開く（自動登録しない）。"""
        if not self._new_model_ids:
            QMessageBox.information(self, self._t("Vlm", "Profile_Draft_From_Model"),
                                    self._t("Vlm", "Profile_Draft_None"))
            return
        labels = [f"{provider}: {model_id}" for provider, model_id in self._new_model_ids]
        choice, accepted = QInputDialog.getItem(
            self, self._t("Vlm", "Profile_Draft_From_Model"),
            self._t("Vlm", "Profile_Draft_Pick_Label"), labels, 0, False)
        if not accepted or not choice:
            return
        provider, _, model_id = choice.partition(": ")
        draft = vlm_config.draft_profile_from_model_id(
            model_id, provider, self._recent_catalogs)
        self._open_profile_editor(draft, is_draft=True)

    def _dup_profile(self) -> None:
        src = self._profile_dict_for(self.profile_combo.currentData() or "")
        if src:
            src.pop("profile_id", None)   # 新規 ID を振らせる
            # 複製は新しい利用者プロファイルであり、カタログ外複写の由来印は継がない
            # （継ぐと、選択するまで選択肢に出ない「カタログ外」扱いになる）。
            src.pop("origin", None)
            src["display_name"] = f'{src.get("display_name", "")} (copy)'
        self._open_profile_editor(src)

    def _edit_profile(self) -> None:
        pid = self.profile_combo.currentData() or ""
        if vlm_config.is_user_profile(pid):
            self._open_profile_editor(self._profile_dict_for(pid))

    def _del_profile(self) -> None:
        pid = self.profile_combo.currentData() or ""
        if not vlm_config.is_user_profile(pid):
            return
        if QMessageBox.question(self, self._t("Vlm", "Settings_Profile"),
                                self._t("Vlm", "Profile_Delete_Confirm")) != QMessageBox.StandardButton.Yes:
            return
        previous_snapshot = self._vlm.selected_profile_snapshot
        before_snapshot = self._vlm_before_dialog.selected_profile_snapshot
        with vlm_config.user_profiles_transaction():
            previous_users = vlm_config.load_user_profiles()
            deleted_profile = next(
                (d for d in previous_users if d.get("profile_id") == pid), None)
            users = [d for d in previous_users if d.get("profile_id") != pid]
            deleted_ok = vlm_config.save_user_profiles(users)
        if not deleted_ok:
            QMessageBox.critical(self, self._t("Vlm", "Settings_Title"),
                                 self._t("Vlm", "Settings_Save_Failed"))
            return
        deleted_selected = self._vlm.model_profile_id == pid
        # REQ-16: 複写を利用者が削除したら、控えも選択 ID も消す。控えが残っていると
        # 次の起動時に複写し直し、ID が残っていると削除したプロファイルへ戻ろうとする。
        # どちらも REQ-18 の既定解決に任せる（表示は既定プロファイル）。
        if deleted_selected:
            self._vlm.model_profile_id = ""
            self._vlm.selected_profile_snapshot = ""
        if self._vlm_before_dialog.model_profile_id == pid:
            self._vlm_before_dialog.selected_profile_snapshot = ""
        self._reload_profiles()
        if self._vlm_before_dialog.model_profile_id == pid:
            # Profile deletion is immediate. Persist its fallback and move the
            # cancellation snapshot too, so Cancel cannot resurrect a deleted ID.
            if not self._persist_immediate_settings():
                with vlm_config.user_profiles_transaction():
                    # Re-read under the lock: a catalog worker may have added a copy
                    # while the settings save was running. Restore only the deleted
                    # profile instead of overwriting that concurrent addition.
                    current_users = vlm_config.load_user_profiles()
                    if (deleted_profile is not None
                            and not any(d.get("profile_id") == pid
                                        for d in current_users)):
                        current_users.append(deleted_profile)
                    vlm_config.save_user_profiles(current_users)
                self._vlm.model_profile_id = pid
                self._vlm.selected_profile_snapshot = previous_snapshot
                self._vlm_before_dialog.selected_profile_snapshot = before_snapshot
                self._reload_profiles(pid)
                QMessageBox.critical(self, self._t("Vlm", "Settings_Title"),
                                     self._t("Vlm", "Settings_Save_Failed"))
                return
            self._vlm_before_dialog.model_profile_id = self._vlm.model_profile_id
        # 削除で未選択に戻った状態を、表示上の既定プロファイルとして
        # 明示選択に変えない。
        if deleted_selected:
            self._profile_selection_changed = False
        self._rebuild_routes()

    def _on_model_id_edited(self, cid: str) -> None:
        r = self._route_rows.get(cid)
        if r is None:
            return
        text = r["model_edit"].currentText().strip()
        profile = vlm_config.resolve_model_profile(self._vlm)
        if text and not vlm_models.is_vlm_model_id(profile, r["conn"].provider_id, text):
            # 手入力でも非VLM／別プロファイルのモデルを採用しない。build_connection_map
            # が使う現在の安全なIDへ表示を戻し、既存の有効なoverrideは保持する。
            combo = r["model_edit"]
            combo.blockSignals(True)
            combo.setCurrentText(r["conn"].model_id)
            combo.blockSignals(False)
            self._set_route_status(r, self._t(
                "Vlm", "Settings_Route_ModelId_NotVlm",
                profile=(profile.display_name if profile else self._vlm.model_profile_id)))
            return
        vlm_config.set_model_id_override(self._vlm, r["conn"].provider_id, text,
                                         profile_id=self._vlm.model_profile_id)
        if text:
            r["conn"].model_id = text   # 診断・キー登録がこの場で新IDを使えるように
            # このIDが「モデル一覧を取得」で拾ったVLM（出荷カタログに無いかもしれない）
            # なら、能力判定を再起動後も引き継げるよう保存する。プロセス内登録
            # （register_discovered_vlm_ids）だけでは再起動後に非VLM扱いへ戻り、
            # 利用者が選んだ経路が黙って別経路へ差し替わっていた。
            if text in (r.get("model_ids") or ()):
                vlm_config.mark_override_vlm_capable(
                    self._vlm, r["conn"].provider_id, text,
                    profile_id=self._vlm.model_profile_id)
        # bindingが無い経路でも、有効なオーバーライドを設定した直後ならチェックを
        # 押せるようにする(次にダイアログを開き直すまで待たせない)。
        if not r.get("has_binding", True):
            has_override = bool(text)
            r["has_override"] = has_override
            r["enabled"].setEnabled(has_override)
            r["name"].setToolTip(self._t(
                "Vlm", "Settings_Route_No_Binding_Override"
                if has_override else "Settings_Route_No_Binding"))

    # --- モデル一覧の取得 -------------------------------------------------------
    def _fetch_models(self, cid: str) -> None:
        if getattr(self, "_ml_thread", None) is not None:
            return
        r = self._route_rows.get(cid)
        if r is None:
            return
        conn_map = vlm_config.build_connection_map(
            self._vlm, vlm_config.resolve_model_profile(self._vlm))
        conn = conn_map.get(cid)
        if conn is None:
            return
        api_key = vlm_secrets.get_secret(conn.auth.secret_ref) if conn.auth.type != "none" else None
        self._set_route_status(r, self._t("Vlm", "Settings_Route_FetchModels_Busy"))
        self._ml_pending_cid = cid
        self._ml_thread = QThread(self)
        self._ml_worker = VlmModelListWorker(conn, api_key)
        self._ml_worker.moveToThread(self._ml_thread)
        self._ml_thread.started.connect(self._ml_worker.run)
        self._ml_worker.result_ready.connect(self._on_model_list)
        self._ml_worker.finished.connect(self._ml_thread.quit)
        self._ml_thread.finished.connect(self._ml_cleanup)
        for rr in self._route_rows.values():
            rr["list_btn"].setEnabled(False)
        self._ml_thread.start()

    @Slot(str, object)
    def _on_model_list(self, connection_id: str, result) -> None:
        cid = connection_id or getattr(self, "_ml_pending_cid", "")
        r = self._route_rows.get(cid)
        if r is None:
            return
        if not isinstance(result, list):
            # VlmAttemptError なら理由ラベル＋翻訳済み本文へ。message_key を持たない
            # （＝サーバー本文そのまま等）ものは英語のまま出す。
            detail = (attempt_error_text(result, self._t)
                      if isinstance(result, VlmAttemptError)
                      else (getattr(result, "message", "") or str(result)))
            self._set_route_status(r, self._t("Vlm", "Settings_Route_FetchModels_Fail", detail=detail))
            return

        provider_id = r["conn"].provider_id
        entries = [entry if isinstance(entry, ModelCatalogEntry)
                   else catalog_entry_from_id(provider_id, str(entry))
                   for entry in result]
        vlm_entries = filter_vlm_catalog(entries)
        vlm_ids = [entry.model_id for entry in vlm_entries]
        new_ids = vlm_models.new_vlm_model_ids(provider_id, vlm_ids)
        vlm_models.register_discovered_vlm_ids(provider_id, vlm_ids)
        # REQ-19/REQ-20: 通知だけでなく、選んで下書きを作れるように候補を控える。
        self._recent_catalogs[provider_id] = list(vlm_ids)
        # 同じプロバイダーを再取得したとき、前回の候補を残すと、一覧から消えた ID を
        # 下書きの起点にできてしまう。そのプロバイダー分だけ最新結果へ置き換える。
        kept = [(pid, mid) for pid, mid in self._new_model_ids if pid != provider_id]
        known = set(kept)
        for model_id in new_ids:
            if (provider_id, model_id) not in known:
                kept.append((provider_id, model_id))
                known.add((provider_id, model_id))
        self._new_model_ids = kept
        self.profile_draft_btn.setEnabled(bool(self._new_model_ids))
        self.profile_draft_btn.setToolTip(self._t(
            "Vlm", "Profile_Draft_From_Model_Tooltip") + "\n" + "\n".join(
                f"{p}: {m}" for p, m in self._new_model_ids[:5]))
        r["model_ids"] = vlm_ids
        combo = r["model_edit"]
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(vlm_ids)
        combo.blockSignals(False)

        profile = vlm_config.resolve_model_profile(self._vlm)
        # フォールバックは「同一モデルを多プロバイダーで回す」設計。一覧全体は
        # VLMと確認できたものを表示し、その中から選択プロファイルに一番合うものを
        # 自動で当てる。別モデルを使う場合はプロファイル編集で明示的に割り当てる。
        best, score = vlm_models.match_model_id(profile, r["conn"].provider_id, vlm_ids) \
            if profile is not None else (None, 0.0)
        okmsg = self._t("Vlm", "Settings_Route_FetchModels_Ok", n=len(vlm_ids))
        if best is not None:
            combo.blockSignals(True)
            combo.setCurrentText(best)
            combo.blockSignals(False)
            self._on_model_id_edited(cid)
            key = "Settings_Route_FetchModels_Exact" if score >= 0.999 \
                else "Settings_Route_FetchModels_Matched"
            status = f"{okmsg} — " + self._t("Vlm", key, id=best)
        else:
            combo.blockSignals(True)
            combo.setCurrentText("")
            combo.blockSignals(False)
            status = f"{okmsg} — " + self._t(
                "Vlm", "Settings_Route_FetchModels_NoMatch",
                profile=(profile.display_name if profile else self._vlm.model_profile_id))
        if new_ids:
            # 出荷カタログ（同梱＋採用済みリモート）と _KNOWN_VISION_MODEL_IDS に未登録の
            # VLM対応モデルが見つかった場合、自動でプロファイルへ追加はせず、通知だけ行う
            # (過去にGroqの偽バインディングを誤って登録した反省から、未検証IDの自動採用はしない)。
            status += " — " + self._t(
                "Vlm", "Settings_Route_NewModelsDetected",
                n=len(new_ids), ids=", ".join(new_ids[:5]))
        self._set_route_status(r, status)

    def _ml_cleanup(self) -> None:
        if getattr(self, "_ml_worker", None) is not None:
            self._ml_worker.deleteLater()
            self._ml_worker = None
        if getattr(self, "_ml_thread", None) is not None:
            self._ml_thread.deleteLater()
            self._ml_thread = None
        for rr in self._route_rows.values():
            rr["list_btn"].setEnabled(True)
        self._finish_pending_done_if_ready()

    def _visible_route_cids(self) -> list[str]:
        """現在のモードで表示すべき経路のcid一覧(260922_vlm_fallback_ui_candidate_c_plan.md 1節)。

        「すべて表示」は常に全行。「おすすめ」は、現在チェックが入っている行だけ。
        bindingが無い経路でも、利用者が「モデル一覧を取得」等で明示的にIDを選び
        override登録済み(has_override)ならチェックを押せる(_on_model_id_edited参照)ので、
        そのチェックも「おすすめ」に反映する。has_bindingだけを条件にすると、override
        済みでチェックした経路が「おすすめ」タブに一生出てこず、チェックしたのに反映され
        ないように見えるバグになる。
        """
        if self._routes_view_mode == "all":
            return list(self._route_order)
        return [cid for cid in self._route_order
                if self._route_rows[cid]["enabled"].isChecked()
                and (self._route_rows[cid].get("has_binding", True)
                     or self._route_rows[cid].get("has_override", False))]

    def _set_routes_view_mode(self, mode: str) -> None:
        self._routes_view_mode = mode
        self._relayout_routes()
        # 経路欄自体は_relayout_routes()内で高さを約4行分に固定しているため、
        # モード切替で行数が変わってもダイアログ本体を明示的にリサイズする必要は
        # ない。ただし、_relayout_routes()が更新する最小幅(・付随して最小高さ)を
        # 現在のダイアログの実サイズが下回っている場合、Qtがその最小サイズを
        # 満たすよう自動でウィンドウを広げることがある(例: 狭い画面向けに縮めた
        # 状態から「すべて表示」へ切り替え、経路欄が必要とする幅が今の幅を
        # 超えた場合)。これは経路欄が必要とする分だけの意図した広がりであり、
        # 10行分フルに広がるような不具合ではない。

    def _relayout_routes(self) -> None:
        # 最大10行分の setVisible/addWidget をまとめて行う間、ダイアログの再描画を止める。
        # 行ごとに逐次再描画されると、Windows環境で「切替のたびに小さなウィンドウが
        # 何度もちらつく」ように見える(取り外し→追加を1行ずつ繰り返すため、Qtが
        # 都度ジオメトリ再計算・再描画を挟みうる)。setUpdatesEnabled(False)で
        # 一括変更後にまとめて1回だけ描画させる。
        self.setUpdatesEnabled(False)
        try:
            # グリッドから全セルを外す（ウィジェットは消さない）。表示対象だけを
            # _route_order の順に詰めて並べ直す。
            while self._routes_grid.count():
                self._routes_grid.takeAt(0)
            recommended = self._routes_view_mode == "recommended"
            self._routes_grid.setVerticalSpacing(_ROUTES_GRID_VSPACING[self._routes_view_mode])
            # 「おすすめ」は1〜2行想定のため▲▼列を隠し、status列の固定幅も解いて
            # モデルID・ステータスへ余白を回す(2.2節)。「すべて表示」は現行のまま。
            self._routes_grid.setColumnStretch(_ROUTE_COL_STATUS, 1 if recommended else 0)
            visible_cids = self._visible_route_cids()
            visible_set = set(visible_cids)
            # 重要: setVisible(True) は必ず addWidget() の後に呼ぶ。行ウィジェットは
            # _make_route_row() 生成時点では親を持たず、レイアウトに addWidget() されて
            # 初めて親(routes グループボックス)が付く。もし取り外し直後・再追加前の
            # まだ親なしの状態で setVisible(True) を呼ぶと、その一瞬だけ「親なし=
            # トップレベルウィンドウ」としてOSに実ウィンドウが生成されてしまう
            # (実機のウィンドウ列挙で、"すべて表示"切替のたびにタイトル無しの"python"
            # ウィンドウが多数生成・破棄されていることを確認して特定した)。
            #
            # 手順: 1) 非表示にする行は先に setVisible(False)(親の有無に関係なく安全)。
            #       2) 表示する行は先に addWidget() で親を確定させてから setVisible(True)。
            for cid in self._route_order:
                r = self._route_rows[cid]
                if cid not in visible_set:
                    for key, _col in self._ROUTE_CELLS:
                        r[key].setVisible(False)
                if recommended:
                    r["status"].setMaximumWidth(16777215)
                    r["status"].setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
                else:
                    r["status"].setMaximumWidth(180)
                    r["status"].setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            pos = 0
            for cid in self._route_order:
                r = self._route_rows[cid]
                if cid not in visible_set:
                    continue
                for key, col in self._ROUTE_CELLS:
                    self._routes_grid.addWidget(r[key], pos, col)
                    r[key].setVisible(False if (key == "updown" and recommended) else True)
                pos += 1
            for idx, cid in enumerate(visible_cids):
                r = self._route_rows[cid]
                r["up"].setEnabled(idx > 0)
                r["down"].setEnabled(idx < len(visible_cids) - 1)
        finally:
            self.setUpdatesEnabled(True)
        self._routes_empty_label.setVisible(not visible_cids)
        if not visible_cids:
            self._routes_empty_label.setText(self._t("Vlm", "Settings_Routes_Recommended_Empty"))
        self._routes_scroll.setVisible(bool(visible_cids))
        if visible_cids:
            # QScrollArea自身のsizeHint()はウィジェット内容の自然なサイズを反映しない
            # (widgetResizable(True)でも小さい既定値を返す)ため、幅・高さとも
            # 中身のQGridLayoutのsizeHint()から明示的に決める。高さは約4行分に
            # 固定し(1行あたりの高さ = 現在の行数から逆算)、それを超える行数分は
            # スクロールで見せる。
            grid_hint = self._routes_grid.sizeHint()
            row_count = len(visible_cids)
            per_row_height = grid_hint.height() / row_count
            max_visible_rows = 4
            capped_height = int(per_row_height * max_visible_rows) + 8
            needs_scroll = grid_hint.height() > capped_height
            self._routes_scroll.setFixedHeight(
                max(min(grid_hint.height(), capped_height), 1))
            # Windows既定の「触るまで見えない」自動非表示スクロールバーだと、隠れた
            # 行があること自体に気付けない(実機フィードバック)。実際にスクロールが
            # 必要な時だけ、常時表示のスクロールバーに切り替えて明示する。
            self._routes_scroll.setVerticalScrollBarPolicy(
                Qt.ScrollBarPolicy.ScrollBarAlwaysOn if needs_scroll
                else Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            # 幅は原則として中身の自然な幅を確保する(横スクロールバーを出さない)。
            # ただし経路欄の自然幅は実測で「すべて表示」時に1700px超まで伸びるため、
            # そのまま最小幅に流すと狭い画面では画面幅を超えたまま縮小もできなく
            # なり、右端の「診断」列に手が届かない。画面に収まる分で打ち切り、
            # 切り詰めた時だけ横スクロールで残りへ到達できるようにする。
            natural_width = max(grid_hint.width(), 1)
            if needs_scroll:
                # 縦スクロールバーを常時表示にした分だけビューポートが狭くなる。
                # 足しておかないと最終列がその幅ぶん欠ける。
                natural_width += self._routes_scroll.verticalScrollBar().sizeHint().width()
            cap = self._width_cap()
            if cap is not None:
                # _width_cap() は「ダイアログ全体に許される幅」。経路欄はグループ
                # ボックスとルートレイアウトの内側にあるので、その左右余白ぶんを
                # 引かないと子だけがダイアログの外へはみ出し、右端の縦スクロール
                # バーがクリップされる（実測: 800px画面でダイアログ幅720に対し
                # 経路欄が x=23, width=720 で右端が23pxはみ出す。260922 レビュー指摘）。
                cap = max(cap - self._routes_horizontal_inset(), _DIALOG_MIN_WIDTH // 2)
            capped_width = natural_width if cap is None else min(natural_width, cap)
            self._routes_scroll.setMinimumWidth(capped_width)
            self._routes_scroll.setHorizontalScrollBarPolicy(
                Qt.ScrollBarPolicy.ScrollBarAlwaysOn if capped_width < natural_width
                else Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # __init__ で setMinimumWidth(520) を1度だけ設定したきりだと、後から
        # 「すべて表示」でroutes_scrollの必要幅が広がっても、その明示済みの
        # 最小幅を上書きしてくれない(Qtは一度setMinimumWidthされると、レイアウト
        # 側が計算した本来の最小幅(minimumSizeHint)へ自動では追従しない)。
        # 実機で「幅方向だけウィンドウを縮められ、経路欄のスクロールバーが
        # ダイアログの外に出て見えなくなる」不具合として確認された。
        #
        # minimumSizeHint()は子ウィジェットの幅変更(updateGeometry())を
        # 即座には反映しない(実際の再計算はQtがLayoutRequestイベントを処理する
        # 次のイベントループの巡目まで遅延する)。そのためここで同期的に問い合わせ
        # ても古い値のままになる。QTimer.singleShot(0, ...)でイベントループが
        # 一巡した直後まで遅延させ、その時点の正しい値で最小幅を追従させる。
        QTimer.singleShot(0, self._sync_min_width_to_content)

    def _routes_horizontal_inset(self) -> int:
        """経路欄がダイアログ内側で失う左右の幅（余白・枠ぶん）。

        `_routes_scroll` からダイアログまでの祖先をたどり、各レイアウトの左右
        マージンとフレーム幅を積む。実測値を定数で決め打ちするとスタイルや DPI で
        ずれるため、実際のウィジェット構成から求める。
        """
        inset = 0
        widget = self._routes_scroll
        while widget is not None and widget is not self:
            parent = widget.parentWidget()
            if parent is None:
                break
            layout = parent.layout()
            if layout is not None:
                left, _top, right, _bottom = layout.getContentsMargins()
                inset += left + right
            if parent is not self:
                # QGroupBox の枠・タイトルぶんは contentsMargins に出る。
                margins = parent.contentsMargins()
                inset += margins.left() + margins.right()
            widget = parent
        return max(inset, 0)

    def _width_cap(self) -> int | None:
        """この画面に収まる最大幅。画面が取れなければ None(＝上限なし)。

        __init__ の初期クランプは resize() にしか効かず、後から
        setMinimumWidth() された値には勝てない(最小幅は resize より強い)。
        最小幅を触る側でも同じ上限を掛けないと、「すべて表示」で経路欄が
        必要とする幅がそのまま縮小下限になり、1366/1600px幅の画面では
        はみ出したまま縮められなくなる。
        """
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            return None
        return max(screen.availableGeometry().width() - _SCREEN_MARGIN,
                   _DIALOG_MIN_WIDTH)

    def _sync_min_width_to_content(self) -> None:
        width = max(_DIALOG_MIN_WIDTH, self.minimumSizeHint().width())
        cap = self._width_cap()
        if cap is not None:
            width = min(width, cap)
        self.setMinimumWidth(width)

    def _move_route(self, cid: str, delta: int) -> None:
        i = self._route_order.index(cid)
        j = i + delta
        if 0 <= j < len(self._route_order):
            self._route_order[i], self._route_order[j] = self._route_order[j], self._route_order[i]
            self._relayout_routes()

    # --- load / save ---
    def _load(self) -> None:
        want = self._vlm.model_profile_id
        if not want:
            default = vlm_config.default_model_profile()
            want = default.profile_id if default is not None else ""
        idx = self.profile_combo.findData(want)
        self.profile_combo.blockSignals(True)
        self.profile_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.profile_combo.blockSignals(False)
        # REQ-16/REQ-18: 保存値が未選択（空）のときにコンボ先頭をそのまま共有設定へ
        # 書き込まない。既定は resolve_model_profile / default_model_profile が解決し、
        # 「利用者が明示的に選んだ」状態にはしない（キャンセル時も空のまま）。
        self._rebuild_routes()

        self.mode_builtin.setChecked(self._vlm.execution_mode != "custom_single")
        self.mode_custom.setChecked(self._vlm.execution_mode == "custom_single")
        self._refresh_custom_list()
        self.custom_select.setEnabled(self.mode_custom.isChecked())

        self.fallback_check.setChecked(bool(getattr(self._vlm, "provider_fallback", False)))
        self.catalog_auto_check.setChecked(bool(getattr(self._vlm, "catalog_auto_update", True)))
        self.catalog_url_edit.setText(str(getattr(self._vlm, "catalog_url", "") or ""))
        self._refresh_catalog_info()

        _select(self.prompt_mode_combo, getattr(self._vlm, "prompt_mode", "standard"))
        _select(self.detail_combo, self._vlm.detail_level)
        _select(self.sentence_combo, self._vlm.sentence_mode)
        _select(self.charname_combo, self._vlm.character_name_mode)
        _select(self.markdown_combo, self._vlm.markdown)
        # REQ-5.8 / R5-6: ダイアログが知らない言語（手編集された値）は、選択肢に
        # 足して往復させる。保存のついでに "en" へ戻さない。
        _wanted_language = self._vlm.language or "en"
        if self.language_combo.findData(_wanted_language) < 0:
            self.language_combo.addItem(str(_wanted_language), _wanted_language)
        _select(self.language_combo, _wanted_language)
        self.max_tokens.setValue(int(self._vlm.max_output_tokens))
        self._on_prompt_mode_changed()
        # 経路行の有効状態は _rebuild_routes -> _apply_route_states で反映済み。

    def _current_generation_profile(self) -> vlm_profiles.GenerationProfile:
        """Build a preview profile from current widgets, including unsaved values."""
        return vlm_profiles.GenerationProfile.from_mapping({
            "profile_id": self._vlm.generation_profile_id,
            "language": self.language_combo.currentData() or "en",
            "detail_level": self.detail_combo.currentData(),
            "sentence_mode": self.sentence_combo.currentData(),
            "character_name_mode": self.charname_combo.currentData(),
            "markdown": self.markdown_combo.currentData(),
            "prompt_mode": self.prompt_mode_combo.currentData(),
            "max_output_tokens": self.max_tokens.value(),
            "custom_system_prompt": getattr(self._vlm, "custom_system_prompt", ""),
            "temperature": getattr(self._vlm, "temperature", None),
            "top_p": getattr(self._vlm, "top_p", None),
            "image_max_long_edge": getattr(self._vlm, "image_max_long_edge", 1536),
            "image_format": getattr(self._vlm, "image_format", "auto"),
            "image_jpeg_quality": getattr(self._vlm, "image_jpeg_quality", 90),
        })

    def _prompt_preview_routes(self) -> list[PromptPreviewRoute]:
        """Collect only visible route metadata; never read or expose credentials."""
        routes: list[PromptPreviewRoute] = []
        if self.mode_custom.isChecked():
            connection_id = self.custom_select.currentData()
            raw = next((c for c in self._custom_connections
                        if c.get("connection_id") == connection_id), None)
            try:
                conn = VlmConnection.from_mapping(raw) if raw is not None else None
            except (KeyError, ValueError, TypeError):
                conn = None
            if conn is not None:
                routes.append(PromptPreviewRoute(
                    conn.display_name, conn.model_id, conn.protocol))
            return routes

        for cid in self._route_order:
            row = self._route_rows[cid]
            if not row["enabled"].isChecked():
                continue
            routes.append(PromptPreviewRoute(
                row["name"].text(),
                row["model_edit"].currentText().strip() or row["conn"].model_id,
                row["conn"].protocol,
            ))
        return routes

    def _open_prompt_preview(self) -> None:
        preview = build_prompt_preview(
            self._current_generation_profile(), routes=self._prompt_preview_routes())
        VlmPromptPreviewDialog(preview, self._t, self).exec()

    def _on_prompt_mode_changed(self) -> None:
        """Only standard mode consumes the fine-grained prompt clauses."""
        standard = self.prompt_mode_combo.currentData() == "standard"
        for widget in (self.detail_combo, self.sentence_combo,
                       self.charname_combo, self.markdown_combo):
            widget.setEnabled(standard)

    def _refresh_route_status(self, cid: str) -> None:
        r = self._route_rows[cid]
        st = vlm_secrets.secret_status(r["secret_ref"]) if r["secret_ref"] else "missing"
        text = self._t("Vlm", f"Settings_Key_Status_{st}")
        token = f"{self._vlm.model_profile_id}:{r['conn'].provider_id}"
        profile = vlm_config.resolve_model_profile(self._vlm)
        binding = profile.binding_for(r["conn"].provider_id) if profile is not None else None
        if binding is not None and not binding.vlm_capable:
            # REQ-23: 未確認 binding は生成候補から除外される。
            text += "  " + self._t("Vlm", "Settings_Route_Unconfirmed")
        override = self._vlm.model_id_override_map().get(token)
        if override and not vlm_models.is_vlm_model_id(profile, r["conn"].provider_id, override):
            text += "  " + self._t("Vlm", "Settings_Route_ModelId_NotVlm",
                                     profile=(profile.display_name if profile else self._vlm.model_profile_id))
        self._set_route_status(r, text)

    @staticmethod
    def _set_route_status(row: dict, text: str) -> None:
        """固定幅の状態欄へ表示し、全文はツールチップで確認できるようにする。"""
        label = row["status"]
        full_text = str(text or "")
        label.setToolTip(full_text)
        label.setText(label.fontMetrics().elidedText(
            full_text, Qt.TextElideMode.ElideRight, label.width()))

    def _refresh_custom_list(self) -> None:
        self.custom_list.clear()
        self.custom_select.clear()
        for c in self._custom_connections:
            label = f'{c.get("display_name", c["connection_id"])}  [{c.get("kind", "?")}]'
            item = QListWidgetItem(label)
            item.setData(_CUSTOM_CONNECTION_ID_ROLE, c["connection_id"])
            self.custom_list.addItem(item)
            self.custom_select.addItem(label, c["connection_id"])
        if self._vlm.selected_connection_id:
            idx = self.custom_select.findData(self._vlm.selected_connection_id)
            if idx >= 0:
                self.custom_select.setCurrentIndex(idx)
            else:
                # REQ-5.8 / R7-11: 一覧に無い id を先頭項目へ黙って差し替えない。
                # 選択なしのままにし、保存時に検証で止める（利用者に明示される）。
                self.custom_select.setCurrentIndex(-1)

    def _remember_new_secret(self, ref: str) -> None:
        """新しく作られた secret_ref を「変更前は未登録」として控える（R4-3）。"""
        if not ref:
            return
        if not hasattr(self, "_secret_snapshots"):
            self._secret_snapshots: dict[str, tuple[str | None, str | None, bool]] = {}
        # 新規接続の ref は一意なので「変更前は未登録」と確認できている扱い。
        self._secret_snapshots.setdefault(ref, (None, None, True))

    @staticmethod
    def _secret_ref_of(connection: dict | None) -> str:
        if not isinstance(connection, dict):
            return ""
        auth = connection.get("auth")
        return str(auth.get("secret_ref") or "") if isinstance(auth, dict) else ""

    def _snapshot_secret(self, *connections: dict | None) -> None:
        """REQ-5.3 / R4-3: 子ダイアログが keyring へ書く前の値を控える。

        親をキャンセルしたら元へ戻せるようにする（子の OK 時点で確定した鍵が
        親のキャンセルで宙に浮く不整合を防ぐ）。
        """
        if not hasattr(self, "_secret_snapshots"):
            self._secret_snapshots: dict[str, tuple[str | None, str | None, bool]] = {}
        for connection in connections:
            if not isinstance(connection, dict):
                continue
            auth = connection.get("auth")
            ref = str(auth.get("secret_ref") or "") if isinstance(auth, dict) else ""
            if not ref or ref in self._secret_snapshots:
                continue
            # セッション値と keyring 値を別々に控える（get_secret はセッション優先で
            # keyring の実値を隠すため、persisted_secret で直接読む）。
            keyring_known, keyring_value = vlm_secrets.read_persisted_secret(ref)
            # セッションは「生の値」を控える（get_secret は keyring の値を返すことがあり、
            # それをセッションへ書き戻すと keyring 更新後も古い値が優先されてしまう）。
            self._secret_snapshots[ref] = (
                vlm_secrets.session_secret(ref),
                keyring_value,
                keyring_known,
            )

    def _restore_touched_secrets(self) -> None:
        """キャンセル時に、子ダイアログが触った secret_ref を元へ戻す（R4-3）。

        セッション値と keyring 値の両方を編集前の状態へ戻す（子は accept 前に
        keyring へ書くため、片方だけ戻すと再起動後に取り消した鍵が使われる）。
        戻せなかった ref は記録として残し、次のキャンセルで再試行できるようにする。
        """
        remaining: dict[str, tuple[str | None, str | None, bool]] = {}
        for ref, (session_value, keyring_value, keyring_known) in getattr(
                self, "_secret_snapshots", {}).items():
            try:
                restored = vlm_secrets.restore_secret(
                    ref, session_value=session_value, keyring_value=keyring_value,
                    keyring_known=keyring_known)
            except Exception as e:  # noqa: BLE001 - 後始末は失敗しても続行する
                write_debug_log(f"vlm settings: could not restore secret {ref}: {e}")
                restored = False
            if not restored:
                remaining[ref] = (session_value, keyring_value, keyring_known)
                write_debug_log(
                    f"vlm settings: secret {ref} could not be fully restored; keeping the record")
        self._secret_snapshots = remaining

    def _add_custom(self) -> None:
        dlg = CustomConnectionDialog(self._t, None, self)
        added = None
        if dlg.exec() == QDialog.DialogCode.Accepted:
            added = dlg.result_connection()
        if added:
            # REQ-5.3 / R4-3: 子は accept 前に keyring へ書くため、事後に値を読むと
            # 「書き込み後」を控えてしまう。新規接続の secret_ref は一意なので、
            # 変更前は必ず未登録（None）として扱えばキャンセル時に削除できる。
            self._remember_new_secret(self._secret_ref_of(added))
            self._custom_connections.append(added)
            self._refresh_custom_list()

    def _edit_custom(self) -> None:
        cid = self._selected_custom_id()
        if cid is None:
            return
        current = next((c for c in self._custom_connections if c["connection_id"] == cid), None)
        if current is None:
            return
        # 子は accept 前に keyring を書き換えるので、exec の前に控える。
        self._snapshot_secret(current)
        dlg = CustomConnectionDialog(self._t, current, self)
        updated = None
        if dlg.exec() == QDialog.DialogCode.Accepted:
            updated = dlg.result_connection()
        if updated:
            # 新しい ref に切り替わった場合に備え、未知の ref だけを「未登録」として控える
            # （既に exec 前に控えた ref は上書きしない）。
            self._remember_new_secret(self._secret_ref_of(updated))
            self._custom_connections = [updated if c["connection_id"] == cid else c
                                        for c in self._custom_connections]
            self._refresh_custom_list()

    def _delete_custom(self) -> None:
        cid = self._selected_custom_id()
        if cid is None:
            return
        if QMessageBox.question(self, self._t("Vlm", "Settings_Custom"),
                                self._t("Vlm", "Settings_Custom_Delete_Confirm")) != QMessageBox.StandardButton.Yes:
            return
        self._custom_connections = [c for c in self._custom_connections if c["connection_id"] != cid]
        if self._vlm.selected_connection_id == cid:
            self._vlm.selected_connection_id = ""
        self._refresh_custom_list()

    def _selected_custom_id(self) -> str | None:
        item = self.custom_list.currentItem()
        return item.data(_CUSTOM_CONNECTION_ID_ROLE) if item else None

    def _diagnose_one(self, cid: str) -> None:
        # 通信は UI スレッドで行わない（NFR-002）。ボタンを無効化してワーカーへ。
        if getattr(self, "_diag_thread", None) is not None:
            return
        conn_map = vlm_config.build_connection_map(
            self._vlm, vlm_config.resolve_model_profile(self._vlm))
        conn = conn_map.get(cid)
        if conn is None:
            return
        api_key = vlm_secrets.get_secret(conn.auth.secret_ref) if conn.auth.type != "none" else None

        # report_ready はワーカースレッドから飛ぶ。lambda など QObject でないスロットへ
        # つなぐと Qt が受け手のスレッド親和性を判定できず Direct 接続になり、_show_diag_report
        # （QWidget を作り exec() する）がワーカースレッドで走ってクラッシュする。
        # 必ず QObject のバウンドメソッドへつなぎ、対象 conn は self に持たせる。
        self._diag_pending_conn = conn
        self._diag_pending_profile_id = self._vlm.model_profile_id
        self._diag_thread = QThread(self)
        self._diag_worker = VlmDiagnosticsWorker(conn, api_key)
        self._diag_worker.moveToThread(self._diag_thread)
        self._diag_thread.started.connect(self._diag_worker.run)
        self._diag_worker.report_ready.connect(self._on_diag_report)
        self._diag_worker.finished.connect(self._diag_thread.quit)
        self._diag_thread.finished.connect(self._diag_cleanup)
        self._set_diag_buttons_enabled(False)
        self._diag_thread.start()

    @Slot(object)
    def _on_diag_report(self, report) -> None:
        conn = getattr(self, "_diag_pending_conn", None)
        if conn is None:
            return
        # REQ-24: 診断結果から「確認済み（VERIFIED）」を永続化する導線は撤去した。
        # 診断は現状の疎通確認を表示するだけ（同一性の昇格は行わない）。
        self._show_diag_report(conn, report)

    def _open_api_key_dialog(self, cid: str) -> None:
        from api_key_dialog import ApiKeyDialog
        conn_map = vlm_config.build_connection_map(
            self._vlm, vlm_config.resolve_model_profile(self._vlm))
        conn = conn_map.get(cid)
        r = self._route_rows.get(cid)
        if conn is None or r is None:
            return
        info = _PROVIDER_KEY_INFO.get(conn.provider_id, {})
        dlg = ApiKeyDialog(
            self._t,
            display_name=conn.display_name,
            secret_ref=r["secret_ref"] or conn.auth.secret_ref,
            conn=conn,
            key_url=info.get("key_url", ""),
            login_url=info.get("login_url", ""),
            instructions=self._t("Vlm", info.get("instructions_key", "ApiKey_Steps_Generic")),
            cloudflare_account_id=(self._vlm.cloudflare_account_id
                                   if conn.provider_id == "cloudflare" else ""),
            on_cloudflare_verified=(self._on_cloudflare_verified
                                    if conn.provider_id == "cloudflare" else None),
            anthropic_workspace_id=(self._vlm.anthropic_workspace_id
                                    if conn.provider_id == "anthropic" else ""),
            on_anthropic_workspace_saved=(self._on_anthropic_workspace_saved
                                           if conn.provider_id == "anthropic" else None),
            parent=self,
        )
        dlg.exec()
        self._refresh_route_status(cid)

    def _on_cloudflare_verified(self, account_id: str) -> None:
        """接続確認に使えた Account ID を保存する。

        ここを通る確認はモデル一覧GETだけで、プロファイルが実際に使うモデルへは
        到達していない（Cloudflareにそのモデルが存在しなくても、アカウント自体は
        認証を通る）。そのためここでは binding の「検証済み」を立てない。検証済みへ
        昇格させるのは、実際にそのモデルへリクエストを送って確認する「接続診断」
        （フル診断、_on_diag_report）か、実際のキャプション生成成功
        （利用者の明示操作で保存したとき）だけにする。
        """
        self._vlm.cloudflare_account_id = account_id
        self._persist_immediate_settings()

    def _on_anthropic_workspace_saved(self, workspace_id: str) -> None:
        """検証に使えた任意のWorkspace IDを保存する。空は単一Workspaceキーを表す。"""
        self._vlm.anthropic_workspace_id = workspace_id
        self._persist_immediate_settings()

    def _set_diag_buttons_enabled(self, enabled: bool) -> None:
        for r in self._route_rows.values():
            r["diag_btn"].setEnabled(enabled)

    def _has_running_background_work(self) -> bool:
        return any(
            thread is not None and thread.isRunning()
            for thread in (getattr(self, "_diag_thread", None),
                           getattr(self, "_ml_thread", None),
                           getattr(self, "_catalog_thread", None))
        )

    def _defer_done_until_background_finishes(self, result: int) -> bool:
        """Disconnect UI results and close only after every worker thread exits."""
        if not self._has_running_background_work():
            return False
        if self._pending_done is None:
            self._pending_done = result
        diag_thread = getattr(self, "_diag_thread", None)
        if diag_thread is not None and diag_thread.isRunning():
            try:
                self._diag_worker.report_ready.disconnect()
            except (RuntimeError, TypeError, AttributeError):
                pass
            diag_thread.quit()
        ml_thread = getattr(self, "_ml_thread", None)
        if ml_thread is not None and ml_thread.isRunning():
            try:
                self._ml_worker.result_ready.disconnect()
            except (RuntimeError, TypeError, AttributeError):
                pass
            ml_thread.quit()
        catalog_thread = getattr(self, "_catalog_thread", None)
        catalog_worker = getattr(self, "_catalog_worker", None)
        if catalog_thread is not None and catalog_thread.isRunning():
            try:
                if catalog_worker is not None:
                    catalog_worker.finished.disconnect()
            except (RuntimeError, TypeError, AttributeError):
                pass
            try:
                if catalog_worker is not None:
                    catalog_worker.stop()
            except (RuntimeError, TypeError, AttributeError):
                pass
            catalog_thread.quit()
            # A blocking HTTP request cannot be interrupted from here. Stop checking
            # means the worker will not write after it returns; detach it so closing
            # the dialog does not wait for the network timeout.
            try:
                catalog_thread.setParent(None)
            except (RuntimeError, TypeError, AttributeError):
                pass
            import worker_host
            worker_host.detach_running_thread(catalog_thread, catalog_worker)
            self._catalog_thread = None
            self._catalog_worker = None
        self.setEnabled(False)
        return True

    def _finish_pending_done_if_ready(self) -> None:
        if self._pending_done is None or self._has_running_background_work():
            return
        result = self._pending_done
        self._pending_done = None
        if result != QDialog.DialogCode.Accepted and not self._dialog_saved:
            self._restore_unsaved_vlm()
        QDialog.done(self, result)

    def done(self, r: int) -> None:
        # accept() / reject() 双方の通り道。Close ボタンも X も window X もここを通る。
        if self._defer_done_until_background_finishes(r):
            return
        if r != QDialog.DialogCode.Accepted and not self._dialog_saved:
            self._restore_unsaved_vlm()
        QDialog.done(self, r)

    def closeEvent(self, event) -> None:
        if self._defer_done_until_background_finishes(QDialog.DialogCode.Rejected):
            event.ignore()
            return
        if not self._dialog_saved:
            self._restore_unsaved_vlm()
        super().closeEvent(event)

    def _diag_cleanup(self) -> None:
        if getattr(self, "_diag_worker", None) is not None:
            self._diag_worker.deleteLater()
            self._diag_worker = None
        if getattr(self, "_diag_thread", None) is not None:
            self._diag_thread.deleteLater()
            self._diag_thread = None
        self._diag_pending_conn = None
        self._diag_pending_profile_id = None
        self._set_diag_buttons_enabled(True)
        self._finish_pending_done_if_ready()

    def _show_diag_report(self, conn, report) -> None:
        # 項目名・状態・詳細はすべて表示時に訳す（report 側は英語のまま保つ:
        # デバッグログと api_key_dialog の文字列判定がそれに依存している）。
        lines = format_report_lines(report, self._t)
        if getattr(report, "can_mark_binding_verified", False):
            http_item = report.item("HTTP response")
            extraction_item = report.item("Caption extraction")
            content_verified = (
                not getattr(report, "lightweight", False)
                and http_item is not None and http_item.status is DiagStatus.PASS
                and extraction_item is not None
                and extraction_item.status is DiagStatus.PASS
            )
            summary_key = ("Settings_Diagnose_Content_Verified"
                           if content_verified
                           else "Settings_Diagnose_Reachability_Verified")
            lines.append(f"[{status_label(DiagStatus.PASS, self._t)}] "
                         + self._t("Vlm", summary_key))
        icon = {DiagStatus.PASS: QMessageBox.Icon.Information,
                DiagStatus.WARN: QMessageBox.Icon.Warning,
                DiagStatus.FAIL: QMessageBox.Icon.Critical}.get(report.overall, QMessageBox.Icon.Information)
        box = QMessageBox(self)
        box.setIcon(icon)
        box.setWindowTitle(self._t("Vlm", "Settings_Diagnose"))
        box.setText(f"{conn.display_name}: {status_label(report.overall, self._t)}")
        box.setDetailedText("\n".join(lines))
        box.exec()

    def _on_save(self) -> None:
        v = self._vlm
        custom_mode = self.mode_custom.isChecked()
        selected_custom_id = self.custom_select.currentData() if custom_mode else None
        if custom_mode and not any(
                c.get("connection_id") == selected_custom_id for c in self._custom_connections):
            QMessageBox.warning(self, self._t("Vlm", "Settings_Exec_Mode"),
                                self._t("Vlm", "Settings_Custom_Select_Required"))
            return
        # 経路の順序＝有効集合。▲▼ で決めた self._route_order のうち、有効チェックが
        # 入っている provider だけを、その順で connection_order に書く。
        enabled_providers = [self._route_rows[cid]["conn"].provider_id
                             for cid in self._route_order
                             if self._route_rows[cid]["enabled"].isChecked()]
        if not custom_mode and not enabled_providers:
            QMessageBox.warning(self, self._t("Vlm", "Settings_Routes"),
                                self._t("Vlm", "Settings_Route_Select_Required"))
            return

        # REQ-5.3 / R7-10・R11-9: 検証が全て通るまで共有オブジェクトを変更しない。
        # 変更はすべてローカルの pending に溜め、保存成功時にだけ適用する。
        pending = {
            "model_profile_id": (
                (self.profile_combo.currentData() or v.model_profile_id)
                if (self._profile_selection_changed or v.model_profile_id)
                else ""
            ),
            "execution_mode": "custom_single" if custom_mode else "builtin_fallback",
            "selected_connection_id": (
                (selected_custom_id or "") if custom_mode else v.selected_connection_id),
            "provider_fallback": self.fallback_check.isChecked(),
            "catalog_auto_update": self.catalog_auto_check.isChecked(),
            "catalog_url": self.catalog_url_edit.text().strip(),
            "prompt_mode": self.prompt_mode_combo.currentData() or "standard",
            "detail_level": self.detail_combo.currentData(),
            "sentence_mode": self.sentence_combo.currentData(),
            "character_name_mode": self.charname_combo.currentData(),
            "markdown": self.markdown_combo.currentData(),
            "language": self.language_combo.currentData() or "en",
            "max_output_tokens": int(self.max_tokens.value()),
        }
        if enabled_providers:
            pending["connection_order"] = ",".join(enabled_providers)
        # API キーは「APIキー登録」ボタン経由で即時保存されるので、ここでは扱わない。

        before = {name: getattr(v, name) for name in pending}
        for name, value in pending.items():
            setattr(v, name, value)
        # REQ-16: 選択中プロファイルの控えを、選択の保存と同時に更新する。起動時・
        # カタログ採用時だけでなく、選択直後にカタログが消えた場合にも複写できる。
        previous_snapshot = v.selected_profile_snapshot
        if vlm_config.update_selected_profile_snapshot(v):
            pending["selected_profile_snapshot"] = v.selected_profile_snapshot
            before["selected_profile_snapshot"] = previous_snapshot
        saved = vlm_config.save_settings_transaction(
            self._custom_connections,
            config_path=app_settings.CONFIG_PATH,
            save_config_callback=lambda: app_settings.save_config(self._settings),
        )
        if not saved:
            # ファイル側はトランザクションが巻き戻す。メモリ側も同じ状態へ戻す。
            for name, value in before.items():
                setattr(v, name, value)
            QMessageBox.critical(self, self._t("Vlm", "Settings_Title"),
                                 self._t("Vlm", "Settings_Save_Failed"))
            return
        self._dialog_saved = True
        self.accept()

    def _restore_unsaved_vlm(self) -> None:
        """Close/Cancelでダイアログだけの変更を元へ戻す。

        APIキー登録・接続確認は即時保存の操作なので、その結果を保持する。
        REQ-5.3 / R4-3: 子ダイアログが keyring へ書いた分は、ここで元へ戻す。
        """
        self._restore_touched_secrets()
        immediate = {"cloudflare_account_id", "anthropic_workspace_id",
                     # 手動確認で取得・採用した結果（キャッシュ・検証子・最終確認）は
                     # ダイアログを閉じても保持する（REQ-7）。
                     "catalog_last_success", "catalog_etag", "catalog_last_modified",
                     "catalog_etag_version", "catalog_last_check"}
        ordered_profiles = vlm_config.all_profiles()
        valid_profile_ids = {p.profile_id for p in ordered_profiles}
        fallback_profile_id = self._vlm_before_dialog.model_profile_id
        # 空は「未選択（REQ-18 の既定解決に任せる）」なので、先頭へ固定しない。
        if fallback_profile_id and fallback_profile_id not in valid_profile_ids:
            fallback_profile_id = next(
                (p.profile_id for p in ordered_profiles), self._vlm.model_profile_id)
        for field in dataclasses.fields(self._vlm):
            if field.name not in immediate:
                value = getattr(self._vlm_before_dialog, field.name)
                if field.name == "model_profile_id":
                    value = fallback_profile_id
                setattr(self._vlm, field.name, value)
        # A diagnostic/API-key callback may have saved the whole in-memory
        # dataclass while regular dialog edits were still pending. Re-save the
        # restored snapshot plus the intentionally retained immediate fields.
        if self._immediate_settings_saved and app_settings.save_config(self._settings):
            self._immediate_settings_saved = False

    def _persist_immediate_settings(self) -> bool:
        saved = app_settings.save_config(self._settings)
        if saved:
            self._immediate_settings_saved = True
        return saved


def _combo(pairs) -> QComboBox:
    c = QComboBox()
    for value, label in pairs:
        c.addItem(label, value)
    return c


def _select(combo: QComboBox, value) -> None:
    idx = combo.findData(str(value))
    combo.setCurrentIndex(idx if idx >= 0 else 0)
