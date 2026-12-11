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
import json
from collections.abc import Callable

from PySide6.QtCore import Qt, QThread, QTimer, Slot
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import app_settings
import vlm_config
import vlm_connections
import vlm_models
import vlm_profiles
import vlm_secrets
from custom_connection_dialog import CustomConnectionDialog
from utils import write_debug_log
from vlm_connections import ConnectionKind, VlmConnection
from vlm_diagnostics import DiagStatus, format_report_lines, status_label
from vlm_errors import VlmAttemptError, attempt_error_text
from vlm_model_list import (
    ModelCatalogEntry,
    catalog_entry_from_id,
    filter_vlm_catalog,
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
 _ROUTE_COL_PICK, _ROUTE_COL_LIST, _ROUTE_COL_REGISTER, _ROUTE_COL_STATUS,
 _ROUTE_COL_DIAG) = range(9)

# 経路グリッドの行間隔(px)。全行を詰めて並べる。
_ROUTES_GRID_VSPACING = 4
# 経路欄より下（実行モード・詳細設定・カスタム接続・ボタン）の高さの目安。
# 画面が低いときに経路欄だけを内側スクロールへ戻すための余白。
_ROUTES_OTHER_CONTENT_RESERVE = 560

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
        self._config_load_broken = app_settings.config_load_was_broken()
        self._legacy_profile_id = ""
        self._legacy_selection: tuple[str, str] | None = None
        self._draft_models = vlm_config.route_model_map(self._vlm)
        self._draft_primary_cid = str(self._vlm.model_connection_id or "")
        self._draft_primary_model = str(self._vlm.selected_model_id or "")
        self._draft_primary_provider = str(self._vlm.selected_provider_id or "")
        self._vlm_before_dialog = dataclasses.replace(self._vlm)
        self._dialog_saved = False
        self._immediate_settings_saved = False
        self._t = get_string
        self._custom_connections: list[dict] = vlm_config.load_custom_connections()
        self._diag_thread: QThread | None = None
        self._diag_worker: VlmDiagnosticsWorker | None = None
        self._diag_pending_profile_id: str | None = None
        self._pending_done: int | None = None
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

        mode = QGroupBox(self._t("Vlm", "Settings_Exec_Mode"))
        mv = QVBoxLayout(mode)
        self.mode_builtin = QRadioButton(self._t("Vlm", "Settings_Mode_Builtin"))
        self.mode_custom = QRadioButton(self._t("Vlm", "Settings_Mode_Custom"))
        row = QHBoxLayout()
        row.addWidget(self.mode_custom)
        self.custom_select = QComboBox()
        # 経路欄が広いため、モード行のコンボがダイアログ幅いっぱいに伸びないようにする。
        self.custom_select.setMaximumWidth(420)
        row.addWidget(self.custom_select, 0)
        row.addStretch(1)
        mv.addWidget(self.mode_builtin)
        mv.addLayout(row)
        root.addWidget(mode)

        routes = QGroupBox(self._t("Vlm", "Settings_Routes"))
        rv = QVBoxLayout(routes)
        self._route_rows: dict[str, dict] = {}
        # 経路の優先順位はこのリストの順。▲▼ ボタンで並べ替える。
        self._route_order: list[str] = []

        rv.addSpacing(4)

        # 経路行は QGridLayout で組む。行ごとに別レイアウトにすると、プロバイダー名や
        # モデルID・状態ラベルの文字幅の違いで列がガタガタにずれるため（グリッドなら
        # 各列が全行の最大幅にそろう）。モデルID列だけ伸縮させて余白を吸わせる。
        self._routes_grid = QGridLayout()
        self._routes_grid.setContentsMargins(0, 0, 0, 0)
        self._routes_grid.setHorizontalSpacing(6)
        self._routes_grid.setVerticalSpacing(_ROUTES_GRID_VSPACING)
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
        self._routes_empty_label = QLabel()
        self._routes_empty_label.setStyleSheet("color: gray;")
        self._routes_empty_label.setWordWrap(True)
        self._routes_empty_label.setVisible(False)
        rv.addWidget(self._routes_empty_label)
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

        det = QGroupBox(self._t("Vlm", "Settings_Detail"))
        dfrm = QFormLayout(det)
        self.prompt_mode_combo = QComboBox()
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
        self.custom_prompt_btn = QPushButton(self._t("Vlm", "Settings_CustomPrompts"))
        self.custom_prompt_btn.setToolTip(self._t("Vlm", "Settings_CustomPrompts"))
        self.custom_prompt_btn.clicked.connect(self._open_prompt_preview)
        dfrm.addRow("", self.custom_prompt_btn)
        self.detail_mode_hint = QLabel(self._t("Vlm", "Settings_Detail_Mode_Hint"))
        self.detail_mode_hint.setWordWrap(True)
        self.detail_mode_hint.setStyleSheet("color: gray;")
        self.detail_mode_hint.setVisible(False)
        dfrm.addRow("", self.detail_mode_hint)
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
        # 数が増えてもダイアログを横に広げず、リスト内をホイール／スクロールバーで
        # 移動できる高さに固定する。
        self.custom_list.setMinimumWidth(260)
        self.custom_list.setMaximumWidth(520)
        self.custom_list.setMinimumHeight(90)
        self.custom_list.setMaximumHeight(160)
        self.custom_list.setVerticalScrollMode(
            QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.custom_list.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded)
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
        cbtns.addStretch(1)
        cvv.addLayout(cbtns)
        root.addWidget(cust)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Save).clicked.connect(self._on_save)
        buttons.button(QDialogButtonBox.StandardButton.Close).clicked.connect(self.reject)
        root.addWidget(buttons)

        self.mode_custom.toggled.connect(lambda on: self.custom_select.setEnabled(on))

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
        # The searchable list is opened by pick_btn. This combo only holds the
        # currently selected id; it must not be a flat all-models combo.
        model_combo.setEditable(False)
        model_combo.setMinimumWidth(190)
        model_combo.setToolTip(self._t("Vlm", "Settings_Route_ModelId_Tooltip"))
        if conn.model_id:
            model_combo.addItem(conn.model_id)
            model_combo.setCurrentText(conn.model_id)
        else:
            model_combo.addItem("")
        pick_btn = QPushButton(self._t("Vlm", "Settings_Route_PickModel"))
        pick_btn.setToolTip(self._t("Vlm", "Settings_Route_PickModel_Tooltip"))
        pick_btn.clicked.connect(lambda _=False, cid=conn.connection_id: self._open_model_picker(cid))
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
            "enabled": enabled, "model_edit": model_combo, "pick_btn": pick_btn,
            "list_btn": list_btn,
            "register": register_btn,
            "status": status, "diag_btn": diag_btn,
            "secret_ref": _BUILTIN_SECRET_REF.get(conn.connection_id, conn.auth.secret_ref),
            "conn": conn,
        }

    _ROUTE_CELLS = (
        ("updown", _ROUTE_COL_UPDOWN), ("enabled", _ROUTE_COL_ENABLED),
        ("name", _ROUTE_COL_NAME), ("model_edit", _ROUTE_COL_MODEL),
        ("pick_btn", _ROUTE_COL_PICK), ("list_btn", _ROUTE_COL_LIST),
        ("register", _ROUTE_COL_REGISTER),
        ("status", _ROUTE_COL_STATUS), ("diag_btn", _ROUTE_COL_DIAG),
    )

    def _route_model(self, cid: str) -> str:
        if cid in self._draft_models:
            return self._draft_models[cid]
        if cid == self._draft_primary_cid:
            return self._draft_primary_model
        return ""

    def _set_route_model(self, cid: str, model_id: str) -> None:
        r = self._route_rows.get(cid)
        if r is None:
            return
        model_id = str(model_id or "").strip()
        if model_id == self._route_model(cid):
            r["conn"].model_id = model_id
            self._refresh_primary_style()
            return
        combo = r["model_edit"]
        combo.blockSignals(True)
        combo.clear()
        combo.addItem(model_id)
        combo.setCurrentText(model_id)
        combo.blockSignals(False)
        r["conn"].model_id = model_id
        if model_id:
            self._draft_models[cid] = model_id
            r["enabled"].setChecked(True)
            # Choosing a model on any route makes that route the primary one.
            self._draft_primary_cid = cid
            self._draft_primary_model = model_id
            self._draft_primary_provider = r["conn"].provider_id
            self._legacy_profile_id = ""
            self._legacy_selection = None
        else:
            self._draft_models.pop(cid, None)
            if self._draft_primary_cid == cid:
                self._draft_primary_cid = ""
                self._draft_primary_model = ""
                self._draft_primary_provider = ""
        self._refresh_primary_style()
        self._refresh_route_status(cid)
        self._relayout_routes()

    def _effective_primary_cid(self) -> str:
        row_models = {
            cid: row["model_edit"].currentText().strip()
            for cid, row in self._route_rows.items()
            if row["model_edit"].currentText().strip()
        }
        enabled = [cid for cid in self._route_order
                   if self._route_rows[cid]["enabled"].isChecked()]
        if self._draft_primary_cid in enabled and self._draft_primary_cid in row_models:
            return self._draft_primary_cid
        return next((cid for cid in enabled if cid in row_models), "")

    def _refresh_primary_style(self) -> None:
        """Bold the effective route that Save will use for generation."""
        effective = self._effective_primary_cid()
        for cid, row in self._route_rows.items():
            font = row["name"].font()
            font.setBold(cid == effective)
            row["name"].setFont(font)

    def _open_model_picker(self, cid: str) -> None:
        r = self._route_rows.get(cid)
        if r is None:
            return
        provider = r["conn"].provider_id
        models = list(vlm_models.live_models(provider))
        selected = self._route_model(cid)
        if not models and not selected:
            QMessageBox.information(
                self, self._t("Vlm", "Settings_Routes"),
                self._t("Vlm", "Settings_Route_PickModel_NoList"))
            return
        from vlm_model_picker_dialog import VlmModelPickerDialog
        dlg = VlmModelPickerDialog(
            r["conn"].display_name, provider, models, selected, self._t, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._set_route_model(cid, dlg.selected_model_id())

    def _rebuild_routes(self) -> None:
        """Build one row per built-in connection. The row owns its model choice."""
        for r in self._route_rows.values():
            for key in ("updown", "enabled", "name", "model_edit", "pick_btn",
                        "list_btn", "register", "status", "diag_btn"):
                w = r[key]
                w.setParent(None)
                w.deleteLater()
        self._route_rows.clear()
        self._route_order.clear()
        conns = [c for c in vlm_config.build_connection_map(self._vlm, None).values()
                 if c.kind is ConnectionKind.BUILTIN]
        # The saved display order covers disabled rows too. For older settings
        # (no display order yet), keep the enabled providers first and then use
        # the category default order.
        display = [p.strip() for p in
                   str(getattr(self._vlm, "route_display_order", "") or "").split(",")
                   if p.strip()]
        if not display:
            display = list(self._vlm.order_list())
            display += [p for p in vlm_connections.builtin_display_order()
                        if p not in display]
        display += [p for p in vlm_connections.builtin_display_order()
                    if p not in display]
        display += [c.provider_id for c in conns if c.provider_id not in display]
        conns.sort(key=lambda c: display.index(c.provider_id)
                   if c.provider_id in display else 10 ** 6)
        for conn in conns:
            mid = self._route_model(conn.connection_id)
            conn.model_id = mid
            row = self._make_route_row(conn)
            self._route_rows[conn.connection_id] = row
            self._route_order.append(conn.connection_id)
        self._refresh_primary_style()
        self._apply_route_states()
        for r in self._route_rows.values():
            r["enabled"].toggled.connect(lambda _checked: self._relayout_routes())
        self._relayout_routes()

    def _apply_route_states(self) -> None:
        order = set(self._vlm.order_list())
        for cid, r in self._route_rows.items():
            r["enabled"].setChecked(r["conn"].provider_id in order)
            self._refresh_route_status(cid)

    def _connection_for(self, cid: str):
        conn_map = vlm_config.build_connection_map(self._vlm, None)
        conn = conn_map.get(cid)
        if conn is not None:
            conn.model_id = self._route_model(cid)
        return conn

    # --- モデル一覧の取得 -------------------------------------------------------
    def _fetch_models(self, cid: str) -> None:
        if getattr(self, "_ml_thread", None) is not None:
            return
        r = self._route_rows.get(cid)
        if r is None:
            return
        conn = self._connection_for(cid)
        if conn is None:
            return
        api_key = vlm_secrets.get_secret(conn.auth.secret_ref) if conn.auth.type != "none" else None
        self._set_route_status(r, self._t("Vlm", "Settings_Route_FetchModels_Busy"))
        self._ml_pending_cid = cid
        self._ml_pending_account = str(
            getattr(self._vlm, "cloudflare_account_id", "") or "")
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
        if (provider_id == "cloudflare"
                and str(getattr(self._vlm, "cloudflare_account_id", "") or "")
                != getattr(self, "_ml_pending_account", "")):
            # The account changed while the request was in flight. Do not apply the
            # old account's list to memory, disk, or this route.
            self._set_route_status(r, self._t(
                "Vlm", "Settings_Route_FetchModels_AccountChanged"))
            return
        entries = [entry if isinstance(entry, ModelCatalogEntry)
                   else catalog_entry_from_id(provider_id, str(entry))
                   for entry in result]
        vlm_entries = filter_vlm_catalog(entries)
        vlm_ids = [entry.model_id for entry in vlm_entries]
        # A successful fetch is authoritative even when it contains no VLM rows.
        # Save the empty list too, keep the selected id, and let the route/picker
        # show it as unlisted.
        cache_saved = vlm_models.set_live_models(provider_id, vlm_entries)
        if vlm_ids:
            vlm_models.register_discovered_vlm_ids(provider_id, vlm_ids)
        if not vlm_ids:
            status = self._t("Vlm", "Settings_Route_FetchModels_NoMatch")
            if cache_saved is False:
                status += " — " + self._t("Vlm", "Settings_Route_FetchModels_CacheFailed")
            self._set_route_status(r, status)
            return
        # Keep the row's current choice (even if it is now unlisted). The picker
        # owns the searchable list; do not flatten every id into this combo.
        current = self._route_model(cid)
        combo = r["model_edit"]
        combo.blockSignals(True)
        combo.clear()
        combo.addItem(current)
        combo.setCurrentText(current)
        combo.blockSignals(False)
        status = self._t("Vlm", "Settings_Route_FetchModels_Ok", n=len(vlm_ids))
        if current:
            if current in vlm_ids:
                status += " — " + self._t("Vlm", "Settings_Route_FetchModels_Exact",
                                          id=current)
            else:
                status += " — " + self._t("Vlm", "Settings_Model_Unlisted",
                                          name=current)
        if cache_saved is False:
            status += " — " + self._t("Vlm", "Settings_Route_FetchModels_CacheFailed")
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
        """Rows shown in the routes area: every built-in route, in order."""
        return list(self._route_order)

    def _relayout_routes(self) -> None:
        """Re-add every route row in order.

        All routes are always shown (the recommended/all toggle was removed).
        The area grows to the full grid height when the screen has room; on a
        short screen it falls back to an inner scrollbar so the dialog buttons
        stay reachable.
        """
        self._refresh_primary_style()
        self.setUpdatesEnabled(False)
        try:
            while self._routes_grid.count():
                self._routes_grid.takeAt(0)
            self._routes_grid.setVerticalSpacing(_ROUTES_GRID_VSPACING)
            self._routes_grid.setColumnStretch(_ROUTE_COL_STATUS, 0)
            visible_cids = list(self._route_order)
            for cid in self._route_order:
                r = self._route_rows[cid]
                r["status"].setMaximumWidth(180)
                r["status"].setSizePolicy(QSizePolicy.Policy.Fixed,
                                          QSizePolicy.Policy.Preferred)
            for pos, cid in enumerate(visible_cids):
                r = self._route_rows[cid]
                for key, col in self._ROUTE_CELLS:
                    self._routes_grid.addWidget(r[key], pos, col)
                    r[key].setVisible(True)
            for idx, cid in enumerate(visible_cids):
                r = self._route_rows[cid]
                r["up"].setEnabled(idx > 0)
                r["down"].setEnabled(idx < len(visible_cids) - 1)
        finally:
            self.setUpdatesEnabled(True)

        self._routes_empty_label.setVisible(not visible_cids)
        if not visible_cids:
            self._routes_empty_label.setText(
                self._t("Vlm", "Settings_Routes_Recommended_Empty"))
        self._routes_scroll.setVisible(bool(visible_cids))
        if not visible_cids:
            return

        grid_hint = self._routes_grid.sizeHint()
        natural_height = max(grid_hint.height(), 1)
        row_count = len(visible_cids)
        per_row_height = max(natural_height / row_count, 1)
        max_height = natural_height
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            available = (screen.availableGeometry().height() - _SCREEN_MARGIN
                         - _ROUTES_OTHER_CONTENT_RESERVE)
            # 狭い画面でも最低4行は見えるようにする。
            max_height = max(available, int(per_row_height * 4) + 8)
        capped_height = min(natural_height, max_height)
        needs_scroll = natural_height > capped_height
        self._routes_scroll.setFixedHeight(max(capped_height, 1))
        self._routes_scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOn if needs_scroll
            else Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        natural_width = max(grid_hint.width(), 1)
        if needs_scroll:
            # 縦スクロールバーを常時表示にした分だけビューポートが狭くなる。
            natural_width += self._routes_scroll.verticalScrollBar().sizeHint().width()
        cap = self._width_cap()
        if cap is not None:
            cap = max(cap - self._routes_horizontal_inset(),
                      _DIALOG_MIN_WIDTH // 2)
        capped_width = natural_width if cap is None else min(natural_width, cap)
        self._routes_scroll.setMinimumWidth(capped_width)
        self._routes_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOn if capped_width < natural_width
            else Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        if capped_width < natural_width:
            # The horizontal bar consumes viewport height; reserve its height so
            # the last row remains reachable on short screens.
            extra = self._routes_scroll.horizontalScrollBar().sizeHint().height()
            self._routes_scroll.setFixedHeight(max(capped_height, 1) + extra)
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
        old_profile = str(getattr(self._vlm, "model_profile_id", "") or "").strip()
        self._legacy_profile_id = old_profile
        if old_profile:
            legacy = vlm_config._legacy_selection(self._vlm)
            self._legacy_selection = legacy
            if legacy is not None and not self._draft_primary_cid:
                cid, model_id = legacy
                self._draft_primary_cid = cid
                self._draft_primary_model = model_id
                self._draft_primary_provider = vlm_config._builtin_connection_provider(cid)
                self._draft_models.setdefault(cid, model_id)
        self._rebuild_routes()

        self.mode_builtin.setChecked(self._vlm.execution_mode != "custom_single")
        self.mode_custom.setChecked(self._vlm.execution_mode == "custom_single")
        self._refresh_custom_list()
        self.custom_select.setEnabled(self.mode_custom.isChecked())

        self.fallback_check.setChecked(bool(getattr(self._vlm, "provider_fallback", False)))
        self._migrate_legacy_custom_prompt()
        self._reload_prompt_modes()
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

    def _custom_prompt_list(self) -> list[dict]:
        return vlm_profiles.parse_custom_prompts(
            getattr(self._vlm, "custom_prompts", ""))

    def _selected_custom_prompt(self) -> dict | None:
        value = self.prompt_mode_combo.currentData()
        if not isinstance(value, str) or not value.startswith("custom:"):
            return None
        preset_id = value.split(":", 1)[1]
        return next((p for p in self._custom_prompt_list()
                     if p["id"] == preset_id), None)

    def _default_prompt_name(self, prompts: list[dict]) -> str:
        base = self._t("Vlm", "CustomPrompt_DefaultName")
        names = {str(p.get("name", "")) for p in prompts}
        index = 1
        while f"{base} {index}" in names:
            index += 1
        return f"{base} {index}"

    @staticmethod
    def _unique_prompt_name(prompts: list[dict], name: str,
                            exclude_id: str = "") -> str:
        names = {str(p.get("name", "")) for p in prompts if p["id"] != exclude_id}
        if name not in names:
            return name
        index = 2
        while f"{name} ({index})" in names:
            index += 1
        return f"{name} ({index})"

    def _migrate_legacy_custom_prompt(self) -> None:
        """Turn a legacy single custom prompt into a named preset (in memory)."""
        if getattr(self._vlm, "prompt_mode", "standard") != "custom":
            return
        prompts = self._custom_prompt_list()
        current_id = str(getattr(self._vlm, "custom_prompt_id", "") or "").strip()
        current = next((p for p in prompts if p["id"] == current_id), None)
        system_prompt = str(getattr(self._vlm, "custom_system_prompt", "") or "")
        user_prompt = str(getattr(self._vlm, "custom_user_prompt", "") or "")
        if current is not None:
            # Keep the raw generation fields in sync with the selected preset, even
            # when a hand-edited config left them stale.
            self._vlm.custom_system_prompt = current["system_prompt"]
            self._vlm.custom_user_prompt = current["user_prompt"]
            return
        if not system_prompt.strip() and not user_prompt.strip():
            # A missing/stale id with no legacy text cannot select a preset; avoid
            # showing a preset while generation still uses custom mode.
            self._vlm.custom_prompt_id = ""
            self._vlm.prompt_mode = "standard"
            return
        existing = next(
            (p for p in prompts
             if p["system_prompt"] == system_prompt
             and p["user_prompt"] == user_prompt), None)
        if existing is None:
            existing = {
                "id": vlm_profiles.new_custom_prompt_id(),
                "name": self._default_prompt_name(prompts),
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
            prompts.append(existing)
            self._vlm.custom_prompts = vlm_profiles.custom_prompts_to_json(prompts)
        self._vlm.custom_prompt_id = existing["id"]
        self._vlm.custom_system_prompt = existing["system_prompt"]
        self._vlm.custom_user_prompt = existing["user_prompt"]

    def _reload_prompt_modes(self, select_value: str | None = None) -> None:
        """Rebuild the mode combo: built-ins followed by named custom presets."""
        current = (select_value if select_value is not None
                   else self.prompt_mode_combo.currentData())
        self.prompt_mode_combo.blockSignals(True)
        self.prompt_mode_combo.clear()
        for value, label in self._opts("Opt_PromptMode", _PROMPT_MODE_KEYS):
            self.prompt_mode_combo.addItem(label, value)
        presets = self._custom_prompt_list()
        for preset in presets:
            self.prompt_mode_combo.addItem(preset["name"], f"custom:{preset['id']}")
        wanted = current or ""
        saved_mode = str(getattr(self._vlm, "prompt_mode", "standard") or "standard")
        if not wanted and saved_mode in _PROMPT_MODE_KEYS:
            wanted = saved_mode
        if not wanted and saved_mode == "custom":
            selected_id = str(getattr(self._vlm, "custom_prompt_id", "") or "")
            wanted = f"custom:{selected_id}" if selected_id else ""
        if wanted.startswith("custom:"):
            index = self.prompt_mode_combo.findData(wanted)
            if index < 0:
                # Never silently select a different preset for a stale id.
                wanted = "standard"
                index = self.prompt_mode_combo.findData(wanted)
        else:
            index = self.prompt_mode_combo.findData(wanted or "standard")
        self.prompt_mode_combo.setCurrentIndex(max(index, 0))
        self.prompt_mode_combo.blockSignals(False)

    def _save_custom_prompt_preset(self, preset_id: str | None, name: str,
                                   system_prompt: str, user_prompt: str
                                   ) -> str | None:
        """Create or update a named custom prompt and persist it immediately."""
        prompts = self._custom_prompt_list()
        name = name.strip() or self._default_prompt_name(prompts)
        pid = (preset_id or "").strip()
        entry = next((p for p in prompts if p["id"] == pid), None)
        if entry is None:
            pid = vlm_profiles.new_custom_prompt_id()
            entry = {"id": pid, "name": name}
            prompts.append(entry)
        name = self._unique_prompt_name(prompts, name, exclude_id=pid)
        entry.update({"name": name, "system_prompt": system_prompt,
                      "user_prompt": user_prompt})
        previous = (self._vlm.custom_prompts, self._vlm.custom_prompt_id,
                    self._vlm.prompt_mode, self._vlm.custom_system_prompt,
                    self._vlm.custom_user_prompt)
        self._vlm.custom_prompts = vlm_profiles.custom_prompts_to_json(prompts)
        self._vlm.custom_prompt_id = pid
        self._vlm.prompt_mode = "custom"
        self._vlm.custom_system_prompt = system_prompt
        self._vlm.custom_user_prompt = user_prompt
        if not self._persist_prompt_settings():
            (self._vlm.custom_prompts, self._vlm.custom_prompt_id,
             self._vlm.prompt_mode, self._vlm.custom_system_prompt,
             self._vlm.custom_user_prompt) = previous
            QMessageBox.critical(self, self._t("Vlm", "Settings_Title"),
                                 self._t("Vlm", "Settings_Save_Failed"))
            return None
        self._vlm_before_dialog.custom_prompts = self._vlm.custom_prompts
        self._vlm_before_dialog.custom_prompt_id = pid
        self._vlm_before_dialog.prompt_mode = "custom"
        self._vlm_before_dialog.custom_system_prompt = system_prompt
        self._vlm_before_dialog.custom_user_prompt = user_prompt
        self._reload_prompt_modes(f"custom:{pid}")
        self._on_prompt_mode_changed()
        return pid

    def _delete_custom_prompt(self, preset_id: str) -> bool:
        """Delete a named custom prompt and persist immediately."""
        prompts = [p for p in self._custom_prompt_list() if p["id"] != preset_id]
        was_selected = self._vlm.custom_prompt_id == preset_id
        previous = (self._vlm.custom_prompts, self._vlm.custom_prompt_id,
                    self._vlm.prompt_mode, self._vlm.custom_system_prompt,
                    self._vlm.custom_user_prompt)
        self._vlm.custom_prompts = vlm_profiles.custom_prompts_to_json(prompts)
        selected = ""
        if prompts:
            if was_selected:
                entry = prompts[0]
                selected = entry["id"]
                self._vlm.custom_prompt_id = entry["id"]
                self._vlm.custom_system_prompt = entry["system_prompt"]
                self._vlm.custom_user_prompt = entry["user_prompt"]
            else:
                # Deleting a non-selected preset must not rewrite the selected
                # preset or the prompt mode.
                selected = self._vlm.custom_prompt_id
        elif was_selected:
            self._vlm.custom_prompt_id = ""
            self._vlm.custom_system_prompt = ""
            self._vlm.custom_user_prompt = ""
            if self._vlm.prompt_mode == "custom":
                self._vlm.prompt_mode = "standard"
        if not self._persist_prompt_settings():
            (self._vlm.custom_prompts, self._vlm.custom_prompt_id,
             self._vlm.prompt_mode, self._vlm.custom_system_prompt,
             self._vlm.custom_user_prompt) = previous
            QMessageBox.critical(self, self._t("Vlm", "Settings_Title"),
                                 self._t("Vlm", "Settings_Save_Failed"))
            return False
        self._vlm_before_dialog.custom_prompts = self._vlm.custom_prompts
        self._vlm_before_dialog.custom_prompt_id = self._vlm.custom_prompt_id
        self._vlm_before_dialog.prompt_mode = self._vlm.prompt_mode
        self._vlm_before_dialog.custom_system_prompt = self._vlm.custom_system_prompt
        self._vlm_before_dialog.custom_user_prompt = self._vlm.custom_user_prompt
        if was_selected and selected:
            self._reload_prompt_modes(f"custom:{selected}")
        else:
            self._reload_prompt_modes()
        self._on_prompt_mode_changed()
        return True

    def _current_generation_profile(self) -> vlm_profiles.GenerationProfile:
        """Build a preview profile from current widgets, including unsaved values."""
        value = self.prompt_mode_combo.currentData() or "standard"
        preset = self._selected_custom_prompt()
        if preset is not None:
            prompt_mode = "custom"
            custom_system = preset["system_prompt"]
            custom_user = preset["user_prompt"]
        else:
            prompt_mode = "custom" if value == "custom" else value
            # A named preset's mirrored text must not override built-in modes.
            if getattr(self._vlm, "custom_prompt_id", ""):
                custom_system = ""
                custom_user = ""
            else:
                custom_system = getattr(self._vlm, "custom_system_prompt", "")
                custom_user = getattr(self._vlm, "custom_user_prompt", "")
        return vlm_profiles.GenerationProfile.from_mapping({
            "profile_id": self._vlm.generation_profile_id,
            "language": self.language_combo.currentData() or "en",
            "detail_level": self.detail_combo.currentData(),
            "sentence_mode": self.sentence_combo.currentData(),
            "character_name_mode": self.charname_combo.currentData(),
            "markdown": self.markdown_combo.currentData(),
            "prompt_mode": prompt_mode,
            "max_output_tokens": self.max_tokens.value(),
            "custom_system_prompt": custom_system,
            "custom_user_prompt": custom_user,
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
        value = self.prompt_mode_combo.currentData()
        selected_id = ""
        if isinstance(value, str) and value.startswith("custom:"):
            selected_id = value.split(":", 1)[1]
        VlmPromptPreviewDialog(
            preview, self._t, self,
            on_save=self._save_custom_prompt_preset,
            on_delete=self._delete_custom_prompt,
            custom_prompts=self._custom_prompt_list(),
            selected_prompt_id=selected_id).exec()

    def _on_prompt_mode_changed(self) -> None:
        """Only standard mode consumes the fine-grained prompt clauses."""
        value = self.prompt_mode_combo.currentData()
        standard = value == "standard"
        for widget in (self.detail_combo, self.sentence_combo,
                       self.charname_combo, self.markdown_combo):
            widget.setEnabled(standard)
        if hasattr(self, "detail_mode_hint"):
            self.detail_mode_hint.setVisible(not standard)

    def _refresh_route_status(self, cid: str) -> None:
        r = self._route_rows[cid]
        st = vlm_secrets.secret_status(r["secret_ref"]) if r["secret_ref"] else "missing"
        text = self._t("Vlm", f"Settings_Key_Status_{st}")
        model_id = self._route_model(cid)
        if model_id and not vlm_models.is_vlm_model_id(
                None, r["conn"].provider_id, model_id):
            text += "  " + self._t("Vlm", "Settings_Route_ModelId_NotVlm")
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
        conn = self._connection_for(cid)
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
        conn = self._connection_for(cid)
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
        account_changed = str(getattr(self._vlm, "cloudflare_account_id", "") or "") != account_id
        self._vlm.cloudflare_account_id = account_id
        self._vlm_before_dialog.cloudflare_account_id = account_id
        if account_changed:
            # The previous account's model list is not evidence for the new account.
            vlm_models.clear_live_models("cloudflare")
            vlm_models.remove_saved_live_models("cloudflare")
            # Keep the user's in-progress route order/checks; only the Cloudflare
            # status depends on the account change.
            if "builtin-cloudflare" in self._route_rows:
                self._refresh_route_status("builtin-cloudflare")
        self._persist_immediate_settings()

    def _on_anthropic_workspace_saved(self, workspace_id: str) -> None:
        """検証に使えた任意のWorkspace IDを保存する。空は単一Workspaceキーを表す。"""
        self._vlm.anthropic_workspace_id = workspace_id
        self._vlm_before_dialog.anthropic_workspace_id = workspace_id
        self._persist_immediate_settings()

    def _set_diag_buttons_enabled(self, enabled: bool) -> None:
        for r in self._route_rows.values():
            r["diag_btn"].setEnabled(enabled)

    def _has_running_background_work(self) -> bool:
        return any(
            thread is not None and thread.isRunning()
            for thread in (getattr(self, "_diag_thread", None),
                           getattr(self, "_ml_thread", None))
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

    def _prompt_mode_for_save(self) -> str:
        value = self.prompt_mode_combo.currentData() or "standard"
        return "custom" if value == "custom" or value.startswith("custom:") else value

    def _custom_prompt_id_for_save(self) -> str:
        preset = self._selected_custom_prompt()
        return preset["id"] if preset is not None else ""

    def _custom_system_for_save(self) -> str:
        preset = self._selected_custom_prompt()
        if preset is not None:
            return preset["system_prompt"]
        if getattr(self._vlm, "custom_prompt_id", ""):
            return ""
        return getattr(self._vlm, "custom_system_prompt", "")

    def _custom_user_for_save(self) -> str:
        preset = self._selected_custom_prompt()
        if preset is not None:
            return preset["user_prompt"]
        if getattr(self._vlm, "custom_prompt_id", ""):
            return ""
        return getattr(self._vlm, "custom_user_prompt", "")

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
        # An empty enabled set is a valid saved state: the dialog shows the
        # recommended-tab empty message, and no route may remain primary.

        # REQ-5.3 / R7-10・R11-9: 検証が全て通るまで共有オブジェクトを変更しない。
        # 変更はすべてローカルの pending に溜め、保存成功時にだけ適用する。
        row_models = {
            cid: self._route_rows[cid]["model_edit"].currentText().strip()
            for cid in self._route_order
            if self._route_rows[cid]["model_edit"].currentText().strip()
        }
        enabled_cids = [
            cid for cid in self._route_order
            if self._route_rows[cid]["enabled"].isChecked()]
        primary_cid = self._effective_primary_cid()
        primary_model = row_models.get(primary_cid, "")
        keep_legacy = not primary_cid and bool(self._legacy_profile_id)
        pending = {
            # Preserve the old profile id until a new primary is actually saved.
            "model_profile_id": (self._legacy_profile_id if keep_legacy else ""),
            "selected_provider_id": (
                self._route_rows[primary_cid]["conn"].provider_id if primary_cid else ""),
            "selected_model_id": primary_model,
            "model_connection_id": primary_cid,
            "route_models": json.dumps(row_models, ensure_ascii=False, sort_keys=True),
            "execution_mode": "custom_single" if custom_mode else "builtin_fallback",
            "selected_connection_id": (
                (selected_custom_id or "") if custom_mode else v.selected_connection_id),
            "provider_fallback": self.fallback_check.isChecked(),
            "prompt_mode": self._prompt_mode_for_save(),
            "custom_prompt_id": self._custom_prompt_id_for_save(),
            "custom_prompts": v.custom_prompts,
            "custom_system_prompt": self._custom_system_for_save(),
            "custom_user_prompt": self._custom_user_for_save(),
            "detail_level": self.detail_combo.currentData(),
            "sentence_mode": self.sentence_combo.currentData(),
            "character_name_mode": self.charname_combo.currentData(),
            "markdown": self.markdown_combo.currentData(),
            "language": self.language_combo.currentData() or "en",
            "max_output_tokens": int(self.max_tokens.value()),
        }
        if (keep_legacy and self._legacy_selection is not None):
            legacy_cid, legacy_model = self._legacy_selection
            # Restore the legacy route only if it is still enabled and still has
            # a model in this dialog. Otherwise keep only the old profile id so a
            # route the user just disabled/cleared cannot become primary again.
            if legacy_cid in enabled_cids and legacy_cid in row_models:
                pending["model_connection_id"] = legacy_cid
                pending["selected_provider_id"] = (
                    vlm_config._builtin_connection_provider(legacy_cid))
                pending["selected_model_id"] = legacy_model
        pending["connection_order"] = ",".join(enabled_providers)
        # ▲▼ の並びは無効行も含めて保存する（connection_order は有効集合専用）。
        pending["route_display_order"] = ",".join(
            self._route_rows[cid]["conn"].provider_id for cid in self._route_order)
        # API キーは「APIキー登録」ボタン経由で即時保存されるので、ここでは扱わない。

        before = {name: getattr(v, name) for name in pending}
        for name, value in pending.items():
            setattr(v, name, value)
        saved = vlm_config.save_settings_transaction(
            self._custom_connections,
            config_path=app_settings.CONFIG_PATH,
            save_config_callback=lambda: app_settings.save_config(
                self._settings, allow_broken=True),
        )
        if not saved:
            # ファイル側はトランザクションが巻き戻す。メモリ側も同じ状態へ戻す。
            for name, value in before.items():
                setattr(v, name, value)
            QMessageBox.critical(self, self._t("Vlm", "Settings_Title"),
                                 self._t("Vlm", "Settings_Save_Failed"))
            return
        self._dialog_saved = True
        # The explicit save repaired the file; resume normal automatic saves.
        app_settings._CONFIG_LOAD_BROKEN = False
        self._config_load_broken = False
        parent = self.parentWidget()
        if parent is not None and hasattr(parent, "_config_load_broken"):
            parent._config_load_broken = False
        self.accept()

    def _restore_unsaved_vlm(self) -> None:
        """Close/Cancelでダイアログだけの変更を元へ戻す。

        APIキー登録・接続確認は即時保存の操作なので、その結果を保持する。
        REQ-5.3 / R4-3: 子ダイアログが keyring へ書いた分は、ここで元へ戻す。
        """
        self._restore_touched_secrets()
        immediate = {"cloudflare_account_id", "anthropic_workspace_id"}
        for field in dataclasses.fields(self._vlm):
            if field.name not in immediate:
                # Restore the exact pre-dialog snapshot, including a legacy
                # model_profile_id. Migration happens on resolve/save, not here.
                setattr(self._vlm, field.name,
                        getattr(self._vlm_before_dialog, field.name))
        # A diagnostic/API-key callback or the main window's autosave may have
        # written the in-memory dataclass while this modal dialog was open. Put the
        # restored snapshot back on disk, unless config.ini itself was unreadable:
        # in that case keep the broken file (and its backup) untouched.
        if (not self._config_load_broken
                and app_settings.save_config(self._settings)):
            self._immediate_settings_saved = False

    def _persist_prompt_settings(self) -> bool:
        """Persist prompt edits without flushing unsaved model/route drafts."""
        prompt_vlm = dataclasses.replace(
            self._vlm_before_dialog,
            custom_prompts=self._vlm.custom_prompts,
            custom_prompt_id=self._vlm.custom_prompt_id,
            prompt_mode=self._vlm.prompt_mode,
            custom_system_prompt=self._vlm.custom_system_prompt,
            custom_user_prompt=self._vlm.custom_user_prompt,
        )
        prompt_settings = dataclasses.replace(self._settings, vlm=prompt_vlm)
        saved = app_settings.save_config(prompt_settings)
        if saved:
            self._immediate_settings_saved = True
        return saved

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
    combo.setCurrentIndex(max(idx, 0))
