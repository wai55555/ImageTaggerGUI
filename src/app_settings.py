import configparser
import io
import math
import os
import threading
import time
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

from text_io import atomic_write_text
from utils import GetString, default_get_string_fallback, write_debug_log
from vlm_profiles import DEFAULT_MAX_OUTPUT_TOKENS

_get_string: GetString = default_get_string_fallback
_CONFIG_LOAD_BROKEN = False


def config_load_was_broken() -> bool:
    """Whether the last load_config() had to fall back from a broken config.ini."""
    return _CONFIG_LOAD_BROKEN

# VLM の既定値。新規設定だけでなく、欠落した [Vlm] キーのフォールバックにも
# 同じ値を使う。既存ユーザーが明示的に選んだモデル／順序は上書きしない。
# 接続順序は既定プロファイル(gemma-4-31b-it)の本来の1社であるGeminiだけにする。
# OpenRouter/Cloudflareを既定で並べても、どちらも利用者自身のAPIキー登録が無ければ
# 認証すら通らず「複数社に自動フォールバックする」という体感上のメリットが無い
# (実機検証: OpenRouterの無料枠はキー登録前提、Cloudflareも同様)。かつては複数社を
# 既定で並べていたが、無料枠フォールバックの実態(readme/free_fallback_notes_ja.md)を
# 踏まえ、初回起動時は単一の実用的な接続だけを見せる方針にした
# (260922_vlm_fallback_ui_candidate_c_plan.md)。
DEFAULT_WINDOW_GEOMETRY = "986x976+50+50"
# REQ-18: 既定プロファイル ID の直書きは持たない。未選択（空）で起動し、
# 合成後レジストリの並び順から「最初の active かつ vlm_capable な binding を持つ
# プロファイル」を解決する（vlm_config.selected_route_profile）。
DEFAULT_VLM_CONNECTION_ORDER = "gemini"

# PixAI v0.9 の character しきい値の単一の正本（R18-4 / REQ-D4）。
# かつて 0.65（このファイルの既定と load の fallback、model_mode_controller の
# フォールバック）と 0.85（model_registry の _PIXAI_CONFIG）が併存していたが、
# `_apply_threshold_defaults` が未編集カテゴリをモデル側既定で上書きするため
# 実効値は常時 0.85 だった。現在の実効挙動を変えない側に倒し、参照箇所は
# すべてこの定数から引く。general の 0.40 は全箇所一致しており対象外。
DEFAULT_CHARACTER_THRESHOLD: float = 0.85

def set_get_string_func(func: GetString):
    global _get_string
    _get_string = func

# --- AppSettings Models (from settings_model.py) ---
@dataclass
class Paths:
    input_dir: str
    model_dir: str
    model_filename: str

# The tag categories that can carry their own threshold / max-count. Order is the
# order rows appear in the "詳細" (per-category) dialog. "general" and "character"
# also have sliders in the main window; the rest are dialog-only.
TAG_CATEGORY_NAMES: tuple[str, ...] = (
    "general", "character", "rating", "copyright", "style", "artist", "meta", "model", "quality", "year",
)


def parse_touched(raw: str) -> set[str]:
    """Splits a `Thresholds.touched` / `Limits.touched` comma list into a set."""
    return {c.strip() for c in raw.split(",") if c.strip()}


def add_touched(raw: str, category: str) -> str:
    """Returns `raw` with `category` added to its comma list (sorted, de-duped)."""
    marked = parse_touched(raw)
    marked.add(category)
    return ",".join(sorted(marked))

@dataclass
class Thresholds:
    general: float
    character: float
    rating: float = 0.50
    copyright: float = 0.50
    artist: float = 0.50
    meta: float = 0.50
    model: float = 0.50
    quality: float = 0.50
    year: float = 0.50
    # Comma-separated category names the user has adjusted by hand. On a model switch
    # a category NOT listed here is reset to the new model's recommended default; a
    # listed one is left as the user set it (design: 2026-08-31 user decision).
    touched: str = ""
    style: float = 0.50

@dataclass
class Limits:
    general: int
    character: int
    rating: int = 0
    copyright: int = 0
    artist: int = 0
    meta: int = 0
    model: int = 0
    quality: int = 0
    year: int = 0
    touched: str = ""
    style: int = 0

@dataclass
class Behavior:
    enable_solo_character_limit: bool
    convert_underscore_to_space: bool
    # 既存 .txt が存在する場合の処理方針: ASK / OVERWRITE / SKIP / APPEND。
    # 既定値により、このキーを持たない旧 config.ini でも従来どおり動作する。
    existing_file_mode: str = "ASK"
    # ONNX Runtime の intra-op スレッド数。0 = 既定（全物理コア＝このオプション追加前と同じ）。
    # 正の N を指定すると N に制限し、大量枚数のタグ付けでマシンが張り付くのを避けられる。
    # GUI には出さない隠し設定（config.ini を手で編集する人向け）。
    onnx_threads: int = 0
    # ONNX タグ付けパイプラインの隠し設定（GUI には出さない）。
    # onnx_batch_size: 0 = 自動、1〜64 にクランプ。
    # onnx_preprocess_workers: 0 = 自動、1〜16 にクランプ。
    onnx_batch_size: int = 0
    onnx_preprocess_workers: int = 0
    # 一括処理の対象選択。既定 ALL によりこのキーを持たない旧 config.ini でも
    # 従来どおり全画像を処理する（260903_vlm-gap-fix.md todo 5）。
    target_mode: str = "ALL"
    # ローカル ONNX 推論のデバイス希望。auto / cpu / cuda。
    # 既定 auto は「GPU コンポーネント（gpu_runtime/）が揃っていれば CUDA、無ければ CPU」で、
    # 未整備の環境では従来どおり CPU 動作になる（docs/260910_gpu_acceleration_impl_plan.md）。
    onnx_device: str = "auto"
    # 初回に NVIDIA GPU を検出したときの「GPU コンポーネントをダウンロードしますか」
    # ダイアログを出すか。ask / dismissed。dismissed は「使わない・次回から聞かない」。
    # 設定画面のボタンからはいつでもダウンロードできる。
    gpu_setup_prompt: str = "ask"
    # 起動時の新バージョン確認（GitHub Releases）を行うか。ask / dismissed。
    # dismissed は「二度と確認しない」。バージョン単位のスキップ（update_skip_version）とは別
    # （docs/260917_updater_impl_plan.md）。
    update_check: str = "ask"
    # 直近の確認を試みた日時（ISO 8601, UTC）。空文字は「未確認」。
    # 起動のたびに通信しないための24時間スロットルに使う。
    update_check_last: str = ""
    # ユーザーが「このバージョンはスキップ」を選んだ場合のタグ名（例 "v1.9.0"）。
    # 次回以降、これ以下のバージョンでは再プロンプトしない。より新しい版が出れば再びプロンプトされる。
    update_skip_version: str = ""

@dataclass
class Window:
    geometry: str
    tag_display_rows: int = 6
    tag_display_cols: int = 5

@dataclass
class Model:
    model_id: str = "pixai-tagger-v1.0"
    verified_models: dict[str, bool] = field(default_factory=dict)

# 生成キャプションを既存 .txt の内容とどう組み合わせるか。
# danbooru タグ＋自然言語を1ファイルに同居させるモデルがあるため、単純な上書き以外に
# 前後への挿入が必要になる（2026-08-31 ユーザー要望）。
CAPTION_PLACEMENTS: tuple[str, ...] = ("PREPEND", "APPEND", "OVERWRITE")


def parse_caption_placement(raw: str) -> str:
    """config.ini の文字列を検証する。不正値は OVERWRITE（従来動作）へフォールバック。"""
    value = str(raw).strip().upper()
    return value if value in CAPTION_PLACEMENTS else "OVERWRITE"


# 一括処理の対象選択（すべて / 未生成のみ / 失敗のみ / 選択画像のみ）。
# tagging_core.TargetMode と同じ4値。ワーカーは tagging_core.parse_target_mode()
# で enum へ変換するため、ここでは文字列のまま保持・検証する。
TARGET_MODES: tuple[str, ...] = ("ALL", "UNPROCESSED", "FAILED", "SELECTED")


def parse_target_mode_setting(raw: str) -> str:
    """[Behavior] target_mode を検証する。空文字・不正値は ALL（全画像＝この項目を
    持たない旧 config.ini と同じ挙動）へフォールバックする。"""
    value = str(raw).strip().upper()
    return value if value in TARGET_MODES else "ALL"


ONNX_DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")
GPU_SETUP_PROMPT_STATES: tuple[str, ...] = ("ask", "dismissed")


def parse_onnx_device(raw: str) -> str:
    """[Behavior] onnx_device を検証する。空文字・不正値は auto（＝GPU コンポーネントが
    無ければ CPU、というこのキーを持たない旧 config.ini と同じ実効挙動）へ。"""
    value = str(raw).strip().lower()
    return value if value in ONNX_DEVICES else "auto"


def parse_gpu_setup_prompt(raw: str) -> str:
    """[Behavior] gpu_setup_prompt を検証する。空文字・不正値は ask へ。
    off / false / 0 等の「オフ」らしい値は dismissed 扱い（REQ-D3）。"""
    value = str(raw).strip().lower()
    if value in _OFF_ALIASES:
        return "dismissed"
    return value if value in GPU_SETUP_PROMPT_STATES else "ask"


UPDATE_CHECK_STATES: tuple[str, ...] = ("ask", "dismissed")


# 手で config.ini を編集する人が「無効化」のつもりで書きがちな値。これらを ask に
# 丸めると「オフにしたのに毎回訊かれる」になるので dismissed として受け付ける。
# gpu_setup_prompt と update_check は同じ「オフ意図」の別名を共用する（REQ-D3）。
_OFF_ALIASES: frozenset[str] = frozenset(
    {"false", "no", "off", "0", "never", "disabled", "disable", "none"})


def parse_update_check(raw: str) -> str:
    """[Behavior] update_check を検証する。空文字・不正値は ask へ。
    false / no / off / 0 / never / disabled 等の「オフ」らしい値は dismissed 扱い。"""
    value = str(raw).strip().lower()
    if value in _OFF_ALIASES:
        return "dismissed"
    return value if value in UPDATE_CHECK_STATES else "ask"


def normalize_hidden_onnx_value(value, maximum: int) -> int:
    """隠し設定（バッチサイズ／前処理ワーカー数）の共通正規化。

    config.ini の文字列、settings_dict の数値、計測スクリプトの引数の全経路で
    同じ規則を使う: 不正値・負値・小数は 0（自動）へフォールバックし、bool も
    不正値として扱う。正の値は上限へクランプする。
    """
    if isinstance(value, bool):
        return 0
    if isinstance(value, float):
        if not float(value).is_integer():
            return 0
        n = int(value)
    elif isinstance(value, int):
        n = value
    elif isinstance(value, str):
        try:
            n = int(value.strip())
        except (TypeError, ValueError):
            return 0
    else:
        return 0
    if n <= 0:
        return 0
    return min(n, int(maximum))


def _parse_onnx_threads(raw: str) -> int:
    """[Behavior] onnx_threads を検証する。手書きの想定なので空文字・非数値・小数・
    負値は全て 0（= ONNX Runtime 既定 = 全コア）へフォールバックする。

    実コア数を超える値をそのまま ONNX Runtime の SessionOptions.intra_op_num_threads に
    渡すとセッション生成に失敗しうる（タガー/キャプショナーが起動しなくなる）ので、
    実コア数（取得できなければ 32）でクランプする（PR#16 レビュー指摘）。"""
    try:
        n = int(str(raw).strip())
    except (TypeError, ValueError):
        return 0
    if n <= 0:
        return 0
    return min(n, os.cpu_count() or 32)


@dataclass
class Caption:
    task: str = "MORE_DETAILED_CAPTION"
    # PREPEND / APPEND / OVERWRITE。既定は OVERWRITE で、この項目を持たない
    # 旧 config.ini はこれまでと同じ挙動になる。
    placement: str = "OVERWRITE"

@dataclass
class Debug:
    debug_log: bool


@dataclass
class Vlm:
    """VLM 生成機能の基本設定（260901_VLM_spec.md 16章）。

    複雑なカスタム接続定義は config.ini ではなく vlm_connections.json 側に持つ。
    この項目を持たない旧 config.ini でも enabled=False の未設定状態として動く。
    """
    # True のとき、選択中のローカルモデルの代わりにネットワーク VLM で生成する。
    # 出力の形式（標準文 / モデル学習用長文 / 短いタグ）は VLM プロンプトモードで選ぶ。
    enabled: bool = False
    # Legacy model-profile selection, read only for one-time migration (REQ-8).
    model_profile_id: str = ""
    # REQ-4: the actual model selection is connection id + live model id.
    model_connection_id: str = ""
    # JSON object: connection id -> selected model id for each route row.
    route_models: str = ""
    # Display order of every built-in provider (comma-separated provider ids),
    # including disabled rows. Kept separate from connection_order, which is the
    # enabled set used for generation.
    route_display_order: str = ""
    # Previous live-only shape, read only for migration.
    selected_provider_id: str = ""
    selected_model_id: str = ""
    generation_profile_id: str = "default-caption-en"
    # builtin_fallback / custom_single
    execution_mode: str = "builtin_fallback"
    selected_connection_id: str = ""
    connection_order: str = DEFAULT_VLM_CONNECTION_ORDER
    # One-time seed marker for the example custom connection. Once set, deleting
    # the example never recreates it.
    custom_connections_seeded: bool = False
    # Cloudflare Workers AI はアカウント ID を URL に含むため別途保持する。
    cloudflare_account_id: str = ""
    # 複数Workspace対象のAnthropic APIキーで必要。単一Workspaceキーなら空でよい。
    anthropic_workspace_id: str = ""
    # 生成プロファイルの内訳（フラットに保持。vlm_profiles.GenerationProfile へ写す）
    language: str = "en"
    detail_level: str = "maximum_detail"
    sentence_mode: str = "automatic_long_detailed"
    character_name_mode: str = "explicit_only"
    markdown: str = "disabled"
    # standard / dataset_long / short_tags
    prompt_mode: str = "standard"
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    image_max_long_edge: int = 1536
    # REQ-23: 失敗時に同一モデルの別プロバイダーへ切り替える（既定オフ）。
    # オンのとき、切替先が有料経路なら課金が発生しうる。
    provider_fallback: bool = False
    # プロバイダーのモデル一覧メタデータで「画像入力に対応」と確認できた override の
    # モデルID。`<profile_id>:<provider_id>=<model_id>` をカンマ区切りで保持する。
    # 出荷カタログに無いIDはプロセス内登録（vlm_models.register_discovered_vlm_ids）
    # にしか残らないため、これが無いと再起動後に同じIDが非VLM扱いへ戻り、利用者が
    # 明示的に選んだ経路が黙って別の経路へ差し替わる（260922 レビュー指摘）。
    vlm_capable_overrides: str = ""
    # 内蔵経路のモデル ID 上書き。`<profile_id>:<provider_id>=<model_id>` をカンマ区切り。
    # 出荷時の推定 ID が実サービスと違うとき、接続診断で確認しつつここで直せる。
    model_id_overrides: str = ""
    # 生成プロファイルの詳細設定（REQ-D5 / R14-3）。
    # GenerationProfile の消費側は既に実装済みなのに、config.ini からの入力経路が
    # 無いため手書き値が黙って無視されていた。ここでコア側の配線だけ行う
    # （入力 UI の新設は CUT-2、二次改修の判断に委ねる）。
    # temperature / top_p は None（未設定）を空文字で往復させる。
    custom_system_prompt: str = ""
    custom_user_prompt: str = ""
    # Named user-defined prompts. JSON list; `custom_prompt_id` selects one.
    custom_prompts: str = ""
    custom_prompt_id: str = ""
    temperature: float | None = None
    top_p: float | None = None
    image_format: str = "auto"
    image_jpeg_quality: int = 90

    def order_list(self) -> list[str]:
        return [p.strip() for p in self.connection_order.split(",") if p.strip()]

    def model_id_override_map(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for tok in self.model_id_overrides.split(","):
            tok = tok.strip()
            if "=" in tok:
                k, _, v = tok.partition("=")
                if k.strip() and v.strip():
                    out[k.strip()] = v.strip()
        return out


@dataclass
class AppSettings:
    paths: Paths
    thresholds: Thresholds
    limits: Limits
    behavior: Behavior
    window: Window
    model: Model
    caption: Caption
    vlm: Vlm
    debug: Debug
    language_code: str

# --- Config Utilities (from config_utils.py) ---
from constants import BASE_DIR, CONFIG_PATH, MODEL_DIR_NAME

# The model_id that pre-multi-model configs implicitly used. Kept as a named constant
# because only the default changed to v1.0 (REQ-12); legacy configs still mean v0.9.
_LEGACY_PIXAI_MODEL_ID = "pixai-tagger-v0.9"

# REQ-B6(a): config.ini の read-modify-write（読む→変える→書く）を1つの
# クリティカルセクションとして直列化するプロセス内ロック。粒度は config.ini 単位で、
# 推論・DL 等の無関係な処理はブロックしない。RLock なので、ロックを保持したまま
# save_config()（自身も同じロックを取る）を呼べる。
_CONFIG_LOCK = threading.RLock()


@dataclass(frozen=True)
class _VerificationBaseline:
    """load_settings() 時点のモデル検証状態（REQ-B6(b) の3方向マージの基準）。

    「メモリ側の値が古いだけ（ワーカーがディスクを更新済み）」と「利用者が意図的に
    変えた」を区別するために控える。dataclass のフィールドではないので保存対象外。
    """
    verified_models: dict[str, bool]


def get_default_config() -> configparser.ConfigParser:
    """Returns a ConfigParser object with default settings."""
    # REQ-D1(b): 補間なし。既定の BasicInterpolation だと、アプリ自身が書いた
    # `%` を含むパス（例: フォルダ "100%"）が次回読み込みで
    # InterpolationSyntaxError になる。`load_settings` へ渡すパーサは
    # すべて補間なしに揃える（保存側 / 未知キー取り込みも同じ）。
    config = configparser.ConfigParser(interpolation=None)
    DEFAULT_CONFIG = {
        'Paths': {'input_dir': str(BASE_DIR / "inputs"), 'model_dir': MODEL_DIR_NAME, 'model_filename': 'model.onnx'},
        'Thresholds': {'general': '0.40', 'character': str(DEFAULT_CHARACTER_THRESHOLD), 'rating': '0.50', 'copyright': '0.50', 'style': '0.50', 'artist': '0.50', 'meta': '0.50', 'model': '0.50', 'quality': '0.50', 'year': '0.50', 'touched': ''},
        'Limits': {'general': '55', 'character': '1', 'rating': '0', 'copyright': '0', 'style': '0', 'artist': '0', 'meta': '0', 'model': '0', 'quality': '0', 'year': '0', 'touched': ''},
        'Behavior': {'enable_solo_character_limit': 'True', 'convert_underscore_to_space': 'True', 'existing_file_mode': 'ASK', 'onnx_threads': '0', 'onnx_batch_size': '0', 'onnx_preprocess_workers': '0', 'target_mode': 'ALL', 'onnx_device': 'auto', 'gpu_setup_prompt': 'ask', 'update_check': 'ask', 'update_check_last': '', 'update_skip_version': ''},
        'Window': {'geometry': DEFAULT_WINDOW_GEOMETRY, 'tag_display_rows': '6', 'tag_display_cols': '5'},
        'Model': {'model_id': 'pixai-tagger-v1.0', 'verified_models': ''},
        'Caption': {'task': 'MORE_DETAILED_CAPTION', 'placement': 'OVERWRITE'},
        'Vlm': {
            'enabled': 'False',
            'model_profile_id': '', 'model_connection_id': '', 'route_models': '',
            'route_display_order': '',
            'selected_provider_id': '',
            'selected_model_id': '',
            'generation_profile_id': 'default-caption-en',
            'execution_mode': 'builtin_fallback', 'selected_connection_id': '',
            'connection_order': DEFAULT_VLM_CONNECTION_ORDER,
            'cloudflare_account_id': '',
            'anthropic_workspace_id': '',
            'language': 'en', 'detail_level': 'maximum_detail',
            'sentence_mode': 'automatic_long_detailed', 'character_name_mode': 'explicit_only',
            'markdown': 'disabled', 'prompt_mode': 'standard',
            'max_output_tokens': str(DEFAULT_MAX_OUTPUT_TOKENS),
            'image_max_long_edge': '1536',
            'vlm_capable_overrides': '', 'model_id_overrides': '',
            'provider_fallback': 'False',
            # REQ-D5: 未設定の temperature / top_p は空文字（None と等価）
            'custom_system_prompt': '', 'custom_user_prompt': '',
            'custom_prompts': '', 'custom_prompt_id': '',
            'temperature': '', 'top_p': '',
            'image_format': 'auto', 'image_jpeg_quality': '90',
        },
        'Debug': {'debug_log': 'False'},
        'General': {'language_code': ''}
    }
    config.read_dict(DEFAULT_CONFIG)
    return config

def _write_config_atomically(config: configparser.ConfigParser) -> None:
    """config.ini を原子的に書く（REQ-2.3 / REQ-2.7 の (i) 段）。

    低頻度・高価値なファイルなので、fsync + 読み直し検証 + os.replace のフル装備を使う。
    改行は現行どおり `newline=None`（Windows では CRLF へ翻訳）で、バイト列を変えない。
    """
    buffer = io.StringIO()
    config.write(buffer)
    atomic_write_text(CONFIG_PATH, buffer.getvalue(), fsync=True, verify=True)

def _raw_option(config: configparser.ConfigParser, section: str, key: str) -> object:
    """ログ用に生の表現を得る（補間・型変換で例外を出さない）。"""
    try:
        return config.get(section, key, raw=True, fallback=None)
    except (configparser.Error, TypeError, ValueError):
        return "<unreadable>"


def _log_bad_config_value(section: str, key: str, raw: object, fallback: object,
                          reason: str) -> None:
    write_debug_log(
        f"app_settings: invalid [{section}] {key}={raw!r}; "
        f"using fallback {fallback!r} ({reason})")


def _get_float(config: configparser.ConfigParser, section: str, key: str,
               fallback: float) -> float:
    """REQ-D1(a) / REQ-D2: 不正値・非有限値は fallback + debug log へ倒す。

    `configparser.getfloat()` はキー欠落なら fallback を返すが、値が数値でないときは
    ValueError を投げ、`"nan"` / `"inf"` / `"1e999"` は例外なく非有限値を返す。
    手編集された config.ini の1つの値で起動不能になったり、しきい値フィルタが
    黙って無効化されたりしないよう、ここで両方を捕まえる。
    """
    try:
        value = config.getfloat(section, key, fallback=fallback)
    except (configparser.Error, TypeError, ValueError, OverflowError) as e:
        _log_bad_config_value(section, key, _raw_option(config, section, key), fallback,
                              f"{type(e).__name__}: {e}")
        return fallback
    if not math.isfinite(value):
        _log_bad_config_value(section, key, _raw_option(config, section, key), fallback,
                              "non-finite float (nan/inf)")
        return fallback
    return value


def _get_optional_float(config: configparser.ConfigParser, section: str, key: str,
                        fallback: float | None = None) -> float | None:
    """空文字・未設定は「指定なし」(fallback) として静かに返す。

    [Vlm] temperature / top_p は None が正しい未設定表現で、それを空文字で往復させる
    （REQ-D5）。よって空文字は不正値ではないので log を出さない。不正値と非有限値は
    REQ-D1 / REQ-D2 と同じく fallback + debug log へ倒す。
    """
    raw = _raw_option(config, section, key)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return fallback
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError, OverflowError) as e:
        _log_bad_config_value(section, key, raw, fallback, f"{type(e).__name__}: {e}")
        return fallback
    if not math.isfinite(value):
        _log_bad_config_value(section, key, raw, fallback, "non-finite float (nan/inf)")
        return fallback
    return value


def _get_int(config: configparser.ConfigParser, section: str, key: str, fallback: int) -> int:
    """REQ-D1(a): 不正値を fallback + debug log へ倒す（小数・空文字・非数値）。"""
    try:
        return config.getint(section, key, fallback=fallback)
    except (configparser.Error, TypeError, ValueError, OverflowError) as e:
        _log_bad_config_value(section, key, _raw_option(config, section, key), fallback,
                              f"{type(e).__name__}: {e}")
        return fallback


def _get_bool(config: configparser.ConfigParser, section: str, key: str, fallback: bool) -> bool:
    """REQ-D1(a): bool として解釈できない値を fallback + debug log へ倒す。"""
    try:
        return config.getboolean(section, key, fallback=fallback)
    except (configparser.Error, TypeError, ValueError) as e:
        _log_bad_config_value(section, key, _raw_option(config, section, key), fallback,
                              f"{type(e).__name__}: {e}")
        return fallback


def load_config() -> configparser.ConfigParser:
    """Loads the config.ini file, creating it from defaults if it doesn't exist."""
    global _CONFIG_LOAD_BROKEN
    _CONFIG_LOAD_BROKEN = False
    # REQ-B6: save_config / update_model_verification_status と同じロックで読み、
    # 書き込み途中のファイルや read-modify-write の途中を読まないようにする。
    with _CONFIG_LOCK:
        config = get_default_config()
        if CONFIG_PATH.is_file():
            try:
                config.read(CONFIG_PATH, encoding='utf-8')
            except (configparser.Error, OSError, UnicodeDecodeError) as e:
                # REQ-D1(a): config.read 自体の失敗（セクションヘッダ無し等）でも、既定値で
                # 起動できる形にする。読みかけの半端な値を持ち込まず、config.ini の削除を
                # 復旧手段にしない（ファイル自体は触らない。利用者が直せる状態を保つ）。
                write_debug_log(
                    f"ConfigUtils: config.ini could not be parsed; starting with defaults "
                    f"({type(e).__name__}: {e})")
                # REQ-4.2 / NFR-11: 解析できなかった原本は、その後の自動保存で上書き
                # される前に退避する（壊れた INI を利用者が修復できる状態を残す）。
                _backup_config_file()
                _CONFIG_LOAD_BROKEN = True
                return get_default_config()
            # REQ-12.2: a pre-multi-model config has `[Model] verified` and no model_id,
            # so its implicit selection was v0.9. Changing the default must not silently
            # switch those users to the new v1.0 model (and a download prompt).
            # `verified` is never written by current defaults/save_config, so its mere
            # presence identifies the legacy form; check the file, not the seeded parser.
            if config.has_option('Model', 'verified') and not _file_declares_model_id(CONFIG_PATH):
                config.set('Model', 'model_id', _LEGACY_PIXAI_MODEL_ID)
                write_debug_log(
                    "ConfigUtils: legacy [Model] verified without model_id; "
                    f"keeping the implicit {_LEGACY_PIXAI_MODEL_ID}"
                )
            write_debug_log(_get_string("ConfigUtils", "Config_File_Load_Success", CONFIG_PATH=CONFIG_PATH), _get_string)
        else:
            try:
                _write_config_atomically(config)
                write_debug_log(_get_string("ConfigUtils", "Config_File_NotFound_Create_Default", CONFIG_PATH=CONFIG_PATH), _get_string)
            except Exception as e:
                write_debug_log(_get_string("ConfigUtils", "Config_File_Creation_Failed", e=e), _get_string)
        return config


def _file_declares_model_id(path: Path) -> bool:
    """True only when the file itself has a non-empty `[Model] model_id`.

    `get_default_config()` seeds model_id with the new default before the file is read,
    so the merged ConfigParser cannot answer this question.
    """
    raw = configparser.ConfigParser(interpolation=None)
    try:
        with path.open('r', encoding='utf-8') as handle:
            raw.read_file(handle)
    except (configparser.Error, OSError, UnicodeDecodeError) as e:
        write_debug_log(
            f"ConfigUtils: could not inspect {path.name} for a model_id: "
            f"{type(e).__name__}: {e}"
        )
        return False
    return bool(raw.get('Model', 'model_id', fallback='').strip())


def _backup_config_file() -> None:
    """解析できなかった config.ini を `<name>.broken-<ts>.bak` へ退避する。

    退避に失敗しても起動は続ける（保存側が原本を上書きしないよう、呼び出し元は
    既定値で動く）。失敗は debug log に残す。
    """
    try:
        raw = CONFIG_PATH.read_bytes()
    except OSError as e:
        write_debug_log(f"ConfigUtils: could not read config.ini for backup: {e}")
        return
    dest = CONFIG_PATH.with_name(
        f"{CONFIG_PATH.name}.broken-{time.strftime('%Y%m%d-%H%M%S')}.bak")
    try:
        dest.write_bytes(raw)
        write_debug_log(f"ConfigUtils: backed up unreadable {CONFIG_PATH.name} to {dest.name}")
    except OSError as e:
        write_debug_log(f"ConfigUtils: could not back up {CONFIG_PATH.name}: {e}")


def _parse_verified_models(config: configparser.ConfigParser) -> dict[str, bool]:
    """
    Parses the `[Model] verified_models` field ("model_id:True,other_id:False").

    Back-compat: a config.ini written before multi-model support has a single
    `[Model] verified` bool for the (implicit) PixAI tagger, and no `verified_models`
    key at all. Migrate it into `{"pixai-tagger-v0.9": <that bool>}` in that case.

    Note: `config.has_option('Model', 'model_id')` is NOT a reliable way to detect
    this, because `get_default_config()` (called by `load_config()` before the file
    is read) already seeds a `model_id` default into the same ConfigParser object -
    so by the time we see it here, `model_id` is present whether or not the file on
    disk ever had it. `verified`, on the other hand, is never added by the current
    defaults, so its presence really does mean "this came from the file".
    """
    if config.has_option('Model', 'verified'):
        legacy_verified = _get_bool(config, 'Model', 'verified', False)
        return {_LEGACY_PIXAI_MODEL_ID: legacy_verified}

    raw = config.get('Model', 'verified_models', fallback='')
    result: dict[str, bool] = {}
    for entry in raw.split(','):
        entry = entry.strip()
        if not entry or ':' not in entry:
            continue
        model_id, _, value = entry.partition(':')
        model_id = model_id.strip()
        if model_id:
            result[model_id] = value.strip().lower() == 'true'
    return result

def load_settings(config: configparser.ConfigParser) -> AppSettings:
    """Loads settings from a ConfigParser object into an AppSettings dataclass."""

    settings = AppSettings(
        paths=Paths(
            input_dir=config.get('Paths', 'input_dir', fallback=str(BASE_DIR / "inputs")),
            model_dir=config.get('Paths', 'model_dir', fallback=MODEL_DIR_NAME),
            model_filename=config.get('Paths', 'model_filename', fallback='model.onnx')
        ),
        thresholds=Thresholds(
            general=_get_float(config, 'Thresholds', 'general', 0.40),
            character=_get_float(config, 'Thresholds', 'character', DEFAULT_CHARACTER_THRESHOLD),
            rating=_get_float(config, 'Thresholds', 'rating', 0.50),
            copyright=_get_float(config, 'Thresholds', 'copyright', 0.50),
            style=_get_float(config, 'Thresholds', 'style', 0.50),
            artist=_get_float(config, 'Thresholds', 'artist', 0.50),
            meta=_get_float(config, 'Thresholds', 'meta', 0.50),
            model=_get_float(config, 'Thresholds', 'model', 0.50),
            quality=_get_float(config, 'Thresholds', 'quality', 0.50),
            year=_get_float(config, 'Thresholds', 'year', 0.50),
            touched=config.get('Thresholds', 'touched', fallback='')
        ),
        limits=Limits(
            general=_get_int(config, 'Limits', 'general', 55),
            character=_get_int(config, 'Limits', 'character', 1),
            rating=_get_int(config, 'Limits', 'rating', 0),
            copyright=_get_int(config, 'Limits', 'copyright', 0),
            style=_get_int(config, 'Limits', 'style', 0),
            artist=_get_int(config, 'Limits', 'artist', 0),
            meta=_get_int(config, 'Limits', 'meta', 0),
            model=_get_int(config, 'Limits', 'model', 0),
            quality=_get_int(config, 'Limits', 'quality', 0),
            year=_get_int(config, 'Limits', 'year', 0),
            touched=config.get('Limits', 'touched', fallback='')
        ),
        behavior=Behavior(
            enable_solo_character_limit=_get_bool(config, 'Behavior', 'enable_solo_character_limit', True),
            convert_underscore_to_space=_get_bool(config, 'Behavior', 'convert_underscore_to_space', True),
            existing_file_mode=config.get('Behavior', 'existing_file_mode', fallback='ASK'),
            onnx_threads=_parse_onnx_threads(config.get('Behavior', 'onnx_threads', fallback='0')),
            onnx_batch_size=normalize_hidden_onnx_value(config.get('Behavior', 'onnx_batch_size', fallback='0'), 64),
            onnx_preprocess_workers=normalize_hidden_onnx_value(config.get('Behavior', 'onnx_preprocess_workers', fallback='0'), 16),
            target_mode=parse_target_mode_setting(config.get('Behavior', 'target_mode', fallback='ALL')),
            onnx_device=parse_onnx_device(config.get('Behavior', 'onnx_device', fallback='auto')),
            gpu_setup_prompt=parse_gpu_setup_prompt(config.get('Behavior', 'gpu_setup_prompt', fallback='ask')),
            update_check=parse_update_check(config.get('Behavior', 'update_check', fallback='ask')),
            update_check_last=config.get('Behavior', 'update_check_last', fallback=''),
            update_skip_version=config.get('Behavior', 'update_skip_version', fallback='')
        ),
        window=Window(
            geometry=config.get('Window', 'geometry', fallback=DEFAULT_WINDOW_GEOMETRY),
            tag_display_rows=_get_int(config, 'Window', 'tag_display_rows', 6),
            tag_display_cols=_get_int(config, 'Window', 'tag_display_cols', 5)
        ),
        model=Model(
            model_id=config.get('Model', 'model_id', fallback='pixai-tagger-v1.0'),
            verified_models=_parse_verified_models(config)
        ),
        caption=Caption(
            task=config.get('Caption', 'task', fallback='MORE_DETAILED_CAPTION'),
            placement=parse_caption_placement(config.get('Caption', 'placement', fallback='OVERWRITE'))
        ),
        vlm=_load_vlm(config),
        debug=Debug(
            debug_log=_get_bool(config, 'Debug', 'debug_log', False) # Default is False for debug_log
        ),
        language_code=config.get('General', 'language_code', fallback="")
    )
    # Move old profile-keyed model overrides into route-row selections before any
    # consumer reads the settings.
    try:
        import vlm_config
        vlm_config.migrate_legacy_model_overrides(settings.vlm)
    except Exception:
        pass
    # REQ-B6(b): 保存時に「メモリ側が古いだけか、利用者が意図的に変えたか」を
    # 判別するための基準を控える。dataclass のフィールドではないので保存対象外。
    settings._verification_baseline = _VerificationBaseline(  # type: ignore[attr-defined]
        verified_models=dict(settings.model.verified_models),
    )
    return settings


def _load_vlm(config: configparser.ConfigParser) -> Vlm:
    """[Vlm] セクションを読み込む。欠けているキーは Vlm の既定値へフォールバック。"""
    d = Vlm()
    g = lambda k, fb: config.get('Vlm', k, fallback=fb)  # noqa: E731

    def gb(k: str, fb: bool) -> bool:
        # 手書き config.ini の [Vlm] 真偽値が bool として
        # 解釈できない値でも、gi と同様に既定値へ倒して起動を止めない。
        return _get_bool(config, 'Vlm', k, fb)

    def gi(k: str, fb: int) -> int:
        return _get_int(config, 'Vlm', k, fb)

    return Vlm(
        enabled=gb('enabled', d.enabled),
        model_profile_id=g('model_profile_id', d.model_profile_id),
        model_connection_id=g('model_connection_id', d.model_connection_id).strip(),
        route_models=g('route_models', d.route_models),
        route_display_order=g('route_display_order', d.route_display_order).strip(),
        selected_provider_id=g('selected_provider_id', d.selected_provider_id).strip(),
        selected_model_id=g('selected_model_id', d.selected_model_id).strip(),
        generation_profile_id=g('generation_profile_id', d.generation_profile_id),
        execution_mode=g('execution_mode', d.execution_mode).strip().lower() or d.execution_mode,
        selected_connection_id=g('selected_connection_id', d.selected_connection_id),
        connection_order=g('connection_order', d.connection_order),
        custom_connections_seeded=gb('custom_connections_seeded',
                                     d.custom_connections_seeded),
        cloudflare_account_id=g('cloudflare_account_id', d.cloudflare_account_id).strip(),
        anthropic_workspace_id=g('anthropic_workspace_id', d.anthropic_workspace_id).strip(),
        language=g('language', d.language),
        detail_level=g('detail_level', d.detail_level),
        sentence_mode=g('sentence_mode', d.sentence_mode),
        character_name_mode=g('character_name_mode', d.character_name_mode),
        markdown=g('markdown', d.markdown),
        prompt_mode=g('prompt_mode', d.prompt_mode),
        max_output_tokens=gi('max_output_tokens', d.max_output_tokens),
        image_max_long_edge=gi('image_max_long_edge', d.image_max_long_edge),
        provider_fallback=gb('provider_fallback', d.provider_fallback),
        vlm_capable_overrides=g('vlm_capable_overrides', d.vlm_capable_overrides),
        model_id_overrides=g('model_id_overrides', d.model_id_overrides),
        # REQ-D5: 生成プロファイルの詳細設定（手書き値が消費側へ流れるようにする）。
        custom_system_prompt=g('custom_system_prompt', d.custom_system_prompt),
        custom_user_prompt=g('custom_user_prompt', d.custom_user_prompt),
        custom_prompts=g('custom_prompts', d.custom_prompts),
        custom_prompt_id=g('custom_prompt_id', d.custom_prompt_id).strip(),
        temperature=_get_optional_float(config, 'Vlm', 'temperature', d.temperature),
        top_p=_get_optional_float(config, 'Vlm', 'top_p', d.top_p),
        image_format=g('image_format', d.image_format),
        image_jpeg_quality=gi('image_jpeg_quality', d.image_jpeg_quality),
    )


def _merge_unknown_config_entries(config: configparser.ConfigParser) -> bool:
    """既存 config.ini の未知キー／未知セクションを `config` へ取り込む（REQ-5.2）。

    `save_config()` は dataclass から config を**再構築**するため、そのまま書くと
    手書きで足したキーや将来の版のキーが消える。現在のファイルを読んで、dataclass が
    書かないキー／セクションだけを足す（既知キーの値は dataclass 側を正とする）。

    旧形式の `[Model] verified` だけは**取り込まない**（移行で消費済みのキーで、残すと
    `_parse_verified_models()` が `verified_models` より優先し続けて移行が完了しない）。

    Returns:
        取り込めたら True。ファイルが無い／パースできない場合は False。
        パース不能（セクションヘッダ無し等）でも保存自体は成功させる（現行挙動の維持）。
    """
    if not CONFIG_PATH.is_file():
        return False
    # REQ（PR#38 レビュー）: `items()` は既定で補間するため、値に `%` を含む未知キー
    # （例: `progress = 100%`）で InterpolationSyntaxError になる。保存に使う parser も
    # 補間なしで作らないと `set()` が単独の `%` を拒否するので、両方 `interpolation=None`
    # にして生の表現のまま持ち回る（未知キーはアプリが読まないため補間は不要）。
    existing = configparser.ConfigParser(interpolation=None)
    try:
        existing.read(CONFIG_PATH, encoding='utf-8')
    except Exception as e:
        write_debug_log(
            f"config.ini could not be parsed for unknown-key preservation; "
            f"writing the dataclass defaults only ({type(e).__name__}: {e})"
        )
        return False
    if existing.has_option('Model', 'verified'):
        existing.remove_option('Model', 'verified')
    # REQ-25: 廃止した同一性判定の設定は読み込み時に無視する。保存経路でも
    # 未知キーとして書き戻さない（残すと「まだ効いている」ように見えるため）。
    for removed in ('verified_bindings', 'strict_identity'):
        if existing.has_option('Vlm', removed):
            existing.remove_option('Vlm', removed)
    for section in existing.sections():
        if not config.has_section(section):
            config.add_section(section)
        for key, value in existing.items(section):
            if not config.has_option(section, key):
                config.set(section, key, value)
    return True


def _read_verification_from_disk() -> dict[str, bool] | None:
    """書き込み直前の config.ini からモデル検証状態だけを読む（REQ-B6(b)）。

    Returns:
        `verified_models`。キーが無ければ `None`。ファイルが無い・読めない場合も
        `None`（ディスク優先を適用しない）。
    """
    if not CONFIG_PATH.is_file():
        return None
    disk = configparser.ConfigParser(interpolation=None)
    try:
        disk.read(CONFIG_PATH, encoding='utf-8')
    except Exception as e:
        write_debug_log(
            f"config.ini could not be parsed for verification-state preservation "
            f"({type(e).__name__}: {e})"
        )
        return None
    models: dict[str, bool] | None = None
    if disk.has_option('Model', 'verified') or disk.has_option('Model', 'verified_models'):
        try:
            models = _parse_verified_models(disk)
        except (TypeError, ValueError) as e:
            write_debug_log(f"Model.verified_models could not be read from disk: {e}")
    return models


def _merge_verification_state(config: configparser.ConfigParser, settings: AppSettings) -> None:
    """モデル検証状態だけを「ディスク優先 + メモリ側の意図的変更」でマージする（REQ-B6(b)）。

    GUI は `self.settings` というメモリ上のコピーを丸ごと保存するため、ワーカーが
    `update_model_verification_status()` でディスクへ書いた検証結果を、GUI が保持する
    古い値で上書き（stale-write）してしまう。ロック（(a)）だけでは閉じられない。

    そこで3方向マージにする:
    - `load_settings()` 時点の基準（baseline）と同じ値は「メモリ側が古いだけ」とみなし、
      書き込み直前のディスク上の値を正とする。
    - baseline から変わっている値は利用者／ワーカーの意図的な変更とみなし、メモリ側を正とする。
      これにより、ワーカー自身が直前に読み直した上で加えた変更（mem != baseline）も潰れない。
    - baseline が無い（load_settings を通らないで組み立てた設定）場合はディスク優先。
    """
    disk_models = _read_verification_from_disk()
    if disk_models is None:
        return
    baseline = getattr(settings, "_verification_baseline", None)

    if disk_models is not None:
        memory_models = dict(settings.model.verified_models)
        if baseline is None:
            merged_models = dict(disk_models)
        else:
            base_models = baseline.verified_models
            merged_models = dict(disk_models)
            for model_id, flag in memory_models.items():
                if model_id not in base_models or base_models[model_id] != flag:
                    merged_models[model_id] = flag
            for model_id in base_models:
                if model_id not in memory_models:
                    merged_models.pop(model_id, None)
        config.set('Model', 'verified_models',
                   ",".join(f"{model_id}:{flag}" for model_id, flag in merged_models.items()))


def save_config(settings: AppSettings, *, allow_broken: bool = False) -> bool:
    """Saves the AppSettings object to the config.ini file.

    Return the persistence result so dialogs can keep unsaved changes open when the
    configuration file cannot be written. Automatic/immediate saves are blocked
    while the loaded config.ini was unreadable; an explicit user save may pass
    ``allow_broken=True``.
    """
    if _CONFIG_LOAD_BROKEN and not allow_broken:
        return False
    write_debug_log(_get_string("ConfigUtils", "Settings_Save_Start"), _get_string)
    # 未知キーの値をそのまま書き戻せるよう補間なしで組み立てる（上記と同じ理由）。
    config = configparser.ConfigParser(interpolation=None)

    def _save_dataclass_to_config(config_parser: configparser.ConfigParser, dataclass_instance: Any, section_name: str):
        if not config_parser.has_section(section_name):
            config_parser.add_section(section_name)
        
        for field_info in fields(dataclass_instance):
            value = getattr(dataclass_instance, field_info.name)
            
            if is_dataclass(value):
                # Recursively handle nested dataclasses
                _save_dataclass_to_config(config_parser, value, field_info.name.capitalize())
            else:
                # Convert value to string for configparser
                if value is None:
                    # REQ-D5: `temperature` / `top_p` の未設定は空文字で往復させる
                    # （str(None) = "None" を書くと config.ini に無効な値が残る）。
                    config_parser.set(section_name, field_info.name, "")
                elif isinstance(value, float):
                    # REQ-5.1: `f"{value:.2f}"` は小数第3位以下を丸める（0.455 → 0.45）。
                    # repr(float) は最短の往復表現なので、保存→読込→保存で値が変わらない。
                    config_parser.set(section_name, field_info.name, repr(float(value)))
                elif isinstance(value, Path):
                    config_parser.set(section_name, field_info.name, str(value))
                elif isinstance(value, dict):
                    # e.g. Model.verified_models -> "model_id:True,other_id:False"
                    config_parser.set(section_name, field_info.name, ",".join(f"{k}:{v}" for k, v in value.items()))
                else:
                    config_parser.set(section_name, field_info.name, str(value))

    # Handle top-level fields of AppSettings
    for field_info in fields(settings):
        value = getattr(settings, field_info.name)
        if is_dataclass(value):
            _save_dataclass_to_config(config, value, field_info.name.capitalize())
        else:
            # Handle language_code which is directly in AppSettings but belongs to 'General' section
            if field_info.name == 'language_code':
                if not config.has_section('General'):
                    config.add_section('General')
                config.set('General', field_info.name, str(value))
            else:
                # This case should ideally not be hit if AppSettings only contains nested dataclasses
                # and language_code is handled specifically.
                pass # Or raise an error if unexpected direct fields exist


    try:
        # REQ-5.2: 未知キー／未知セクションを保持する（壊れた config でも保存は続行）。
        # 取り込みで予期しない失敗をしても、保存 API の契約どおり False を返して
        # 例外を漏らさないよう try の内側で行う（PR#38 レビュー指摘）。
        # REQ-B6(a): 既存 config の読み込み→マージ→書き込みを config.ini 単位の
        # ロックで直列化する。ワーカーの update_model_verification_status も同じ
        # ロックを保持するため、その read-modify-write と交錯しない。
        with _CONFIG_LOCK:
            _merge_unknown_config_entries(config)
            _merge_verification_state(config, settings)
            _write_config_atomically(config)
        write_debug_log(_get_string("ConfigUtils", "Config_File_Save_Success", CONFIG_PATH=CONFIG_PATH), _get_string)
        return True
    except Exception as e:
        write_debug_log(_get_string("ConfigUtils", "Config_File_Save_Failed", e=e), _get_string)
        return False
def update_model_verification_status(model_id: str, is_verified: bool, get_string: GetString) -> bool:
    """
    Loads config, sets the verification status for a single model_id, and saves it.
    Used by worker threads to update model status without clobbering settings the
    GUI thread may have changed concurrently (config is reloaded fresh from disk).

    戻り値は保存できたか（変更不要を含め成功とみなす）。保存に失敗した場合は
    成功を記録せず False を返し、呼び出し側が成功通知を出さないようにする。
    """
    try:
        # REQ-B6(a): 「読む→変える→書く」全体を config.ini 単位のロックで守る。
        # ロックの内側で直前に読み直すため、メモリ側の変更（この関数の verified 更新）は
        # 正であり、save_config のディスク優先マージ（(b)）でも baseline との差分として
        # 残る。
        with _CONFIG_LOCK:
            config = load_config()
            settings = load_settings(config)
            if settings.model.verified_models.get(model_id) != is_verified:
                settings.model.verified_models[model_id] = is_verified
                if not save_config(settings):
                    write_debug_log(get_string("ConfigUtils", "ModelVerification_Update_Failed_Debug", e="save_config returned False"), get_string)
                    return False
                if is_verified:
                    write_debug_log(get_string("ConfigUtils", "ModelVerified_Success_Debug"), get_string)
                else:
                    write_debug_log(get_string("ConfigUtils", "ModelUnverified_Debug"), get_string)
            return True
    except Exception as e:
        write_debug_log(get_string("ConfigUtils", "ModelVerification_Update_Failed_Debug", e=e), get_string)
        return False
