"""VLM モデルプロファイル（モデルカタログ）とモデル ID の能力判定。

モデルとプロバイダー別 ID の対応は同梱 JSON カタログ
（`catalog/vlm_model_catalog.json`）を正とする。プロファイルの追加はデータ追加で
あり、コード変更ではない。サービスごとの呼び名の違いは bindings で吸収し、
`vlm_protocols.py` などの通信コードには分散させない。

同一性判定（VERIFIED 昇格・厳格／通常フォールバック）は廃止した。プロバイダーの
切替は「binding 順に試す」だけの単純な切替で、既定オフ（利用者が設定で有効化）。
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from constants import BASE_DIR, RESOURCE_DIR
from update_checker import parse_version as _parse_version

_TOKEN_SPLIT = re.compile(r"[/:@_.\-\s]+")
# 日付様トークン（8桁の数字のみ）。canonical ID の日付（例: claude-opus-4-5-20251101）は
# 同じモデルの別表記に必ずしも付かないため、サイズ判定の材料にしない（REQ-F1）。
_DATE_TOKEN = re.compile(r"^\d{8}$")
# 「同一モデル」を判定するのに効くトークン（サイズ・世代・ファミリー）。汎用語は除外。
_STOP_TOKENS = frozenset({"", "free", "instruct", "it", "chat", "latest", "preview",
                          "vision", "vl", "model", "google", "meta", "cf", "api"})


def _sig_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_SPLIT.split((text or "").lower()) if t and t not in _STOP_TOKENS}


def _numeric_tokens(tokens: set[str]) -> set[str]:
    """サイズ・世代を表す数字トークンの集合（日付様トークンは除く）。

    27b / 12b / 4 のようなトークンがここに入る。8桁の数字のみのトークンは
    canonical ID の日付や revision を表すもので、モデルの大きさではない。
    """
    return {t for t in tokens
            if any(ch.isdigit() for ch in t) and not _DATE_TOKEN.match(t)}


def _size_tokens_agree(ref: set[str], cand: set[str]) -> bool:
    """サイズ・世代トークンの集合が一致するか（REQ-F1／F2 のサイズガード）。

    以前は「積集合が空でない」だけで成立したため、世代トークン（"4"）だけを
    共有する別サイズの兄弟まで同じモデルとして通っていた。双方とも数字トークンを
    持たない場合は集合が共に空で一致するので、サイズ表記の無いモデル同士の
    一致は従来どおり成立する。
    """
    return _numeric_tokens(ref) == _numeric_tokens(cand)


# --- モデルカタログ（JSON, schema version 2） ---------------------------------------
# 出荷プロファイルは同梱 JSON の補助メタデータとして持つ。利用者プロファイル層は
# vlm_config が重ね、選択可否は各プロバイダーのライブ一覧で決まる。
# カタログの形式・検証はこのモジュールに閉じる（vlm_config から import される側
# なので、ここから vlm_config を import すると循環する）。
CATALOG_SCHEMA_VERSION = 2
CATALOG_STATUSES = ("active", "deprecated", "archived")
BUNDLED_CATALOG_RELPATH = Path("catalog") / "vlm_model_catalog.json"

# カタログの版はドット区切りの数値タプルで比較する（update_checker と同方式）。
# 文字列比較では "2026.9.1" > "2026.12.1" になるため使わない。


_CATALOG_VERSION_RE = re.compile(r"[0-9]+(?:\.[0-9]+)*")


def parse_catalog_version(raw: object) -> tuple[int, ...] | None:
    """カタログの版文字列を数値タプルへ。数値タプルにできない版は None。

    各成分は数字だけを許可する（``int("1_0")`` が 10 になる Python の許容や、
    全角数字などを版として受け入れない）。比較は数値成分で行う。
    """
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if _CATALOG_VERSION_RE.fullmatch(text) is None:
        return None
    return _parse_version(text)


def _catalog_log(message: str) -> None:
    """カタログ検証の記録。utils を import すると起動経路が重くなるので遅延 import。"""
    try:
        from utils import write_debug_log
        write_debug_log(message)
    except Exception:  # noqa: BLE001 - logging must never break catalog loading
        # ログの失敗でカタログ読み込みを止めない。
        return


@dataclass(frozen=True)
class ModelBinding:
    """1つの内蔵プロバイダーにおける、このモデルプロファイルの実体。"""
    provider_id: str
    model_id: str
    # 画像入力＋テキスト出力が確認済みか。JSON の literal true のみ真。
    # 真でない binding は生成経路の候補から除外する（REQ-23）。
    vlm_capable: bool = False


@dataclass(frozen=True)
class VlmModelProfile:
    """利用者が選ぶのはサービス名ではなくこのプロファイル（requirement FR-003）。"""
    profile_id: str
    display_name: str
    canonical_model_id: str
    family: str = ""
    base_model: str = ""
    revision: str = ""
    # 参考情報。いかなる判定にも使わない。
    quantization: str = "unknown"
    bindings: dict[str, ModelBinding] = field(default_factory=dict)
    # 別名（サービスの生モデルID等）から profile_id を引くための逆引き補助。
    aliases: tuple[str, ...] = ()
    # active / deprecated / archived（REQ-15）。利用者層では常に active。
    status: str = "active"
    # deprecated のときの後継 ID（表示のみ。REQ-17）。
    successor_profile_id: str = ""

    def binding_for(self, provider_id: str) -> ModelBinding | None:
        return self.bindings.get(provider_id)

    def capable_bindings(self) -> dict[str, ModelBinding]:
        """`vlm_capable` が真の binding だけを記載順で返す。"""
        return {pid: b for pid, b in self.bindings.items() if b.vlm_capable}

    def has_capable_binding(self) -> bool:
        return any(b.vlm_capable for b in self.bindings.values())


@dataclass(frozen=True)
class VlmCatalog:
    """検証済みカタログ1ファイル分。"""
    catalog_version: str
    profiles: tuple[VlmModelProfile, ...] = ()
    updated_at: str = ""
    min_app_version: str = ""
    source: str = ""

    def get(self, profile_id: str) -> VlmModelProfile | None:
        return next((p for p in self.profiles if p.profile_id == profile_id), None)

    @property
    def version_tuple(self) -> tuple[int, ...] | None:
        return parse_catalog_version(self.catalog_version)


def _catalog_str(value: object) -> str:
    return value if isinstance(value, str) else ""


def _catalog_aliases(raw: object) -> tuple[str, ...]:
    """aliases を文字列の並びへ正規化する（型違いは既定値＝空）。"""
    if isinstance(raw, str):
        return (raw.strip(),) if raw.strip() else ()
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(str(a) for a in raw if str(a).strip())


def _catalog_profile_from_mapping(raw: object) -> VlmModelProfile | None:
    """1エントリを読む。不正なら None（個別破棄。REQ-1／REQ-2）。"""
    if not isinstance(raw, dict):
        _catalog_log("vlm catalog: drop a profile entry that is not an object")
        return None
    profile_id = _catalog_str(raw.get("profile_id")).strip()
    if not profile_id:
        _catalog_log("vlm catalog: drop a profile with an empty profile_id")
        return None
    raw_bindings = raw.get("bindings")
    if not isinstance(raw_bindings, dict):
        _catalog_log(f"vlm catalog: drop {profile_id}: bindings is not an object")
        return None
    bindings: dict[str, ModelBinding] = {}
    for provider_key, item in raw_bindings.items():
        provider_id = str(provider_key).strip()
        if not provider_id or not isinstance(item, dict):
            continue
        model_id = _catalog_str(item.get("model_id")).strip()
        if not model_id:
            # 空 model_id の binding は個別に破棄する（REQ-2）。
            continue
        bindings[provider_id] = ModelBinding(
            provider_id=provider_id,
            model_id=model_id,
            # literal true のみ真。欠落・false・"true" は未確認として扱う。
            vlm_capable=item.get("vlm_capable") is True,
        )
    if not bindings:
        _catalog_log(f"vlm catalog: drop {profile_id}: no usable binding")
        return None
    canonical = _catalog_str(raw.get("canonical_model_id")).strip() or profile_id
    status = _catalog_str(raw.get("status")).strip().lower()
    if status not in CATALOG_STATUSES:
        status = "active"
    return VlmModelProfile(
        profile_id=profile_id,
        display_name=_catalog_str(raw.get("display_name")).strip() or profile_id,
        canonical_model_id=canonical,
        family=_catalog_str(raw.get("family")),
        base_model=_catalog_str(raw.get("base_model")).strip() or canonical,
        revision=_catalog_str(raw.get("revision")),
        quantization=_catalog_str(raw.get("quantization")) or "unknown",
        bindings=bindings,
        aliases=_catalog_aliases(raw.get("aliases")),
        status=status,
        successor_profile_id=_catalog_str(raw.get("successor_profile_id")).strip(),
    )


def catalog_from_mapping(raw: object, *, source: str = "",
                         app_version: str = "") -> tuple[VlmCatalog | None, str]:
    """生 JSON を検証して VlmCatalog へ。不採用なら (None, 理由)。

    version 超過・min_app_version 不達・版文字列が読めない場合は全体を不採用に
    する（REQ-4）。個別エントリの不正だけは、そのエントリを捨てて続行する。
    """
    if not isinstance(raw, dict):
        return None, "top-level JSON is not an object"
    version = raw.get("version")
    if isinstance(version, bool) or not isinstance(version, int):
        return None, "version is missing or not an integer"
    if version > CATALOG_SCHEMA_VERSION:
        return None, f"schema version {version} is newer than {CATALOG_SCHEMA_VERSION}"
    if version < 1:
        return None, f"schema version {version} is not supported"
    catalog_version = _catalog_str(raw.get("catalog_version")).strip()
    if parse_catalog_version(catalog_version) is None:
        return None, f"catalog_version {catalog_version!r} is not a numeric version"
    raw_min_app_version = raw.get("min_app_version")
    if raw_min_app_version is not None and not isinstance(raw_min_app_version, str):
        # P-4 の「型違いは既定値」を最低版ゲートには適用しない。数値を既定（なし）に
        # 落とすと、新しいアプリを要求するカタログを採用してしまう。
        return None, "min_app_version is not a string"
    min_app_version = (raw_min_app_version or "").strip()
    if min_app_version:
        required = parse_catalog_version(min_app_version)
        if required is None:
            return None, f"min_app_version {min_app_version!r} is not a numeric version"
        current = parse_catalog_version(app_version)
        if current is not None and required > current:
            return None, (f"min_app_version {min_app_version} is newer than "
                          f"the app {app_version}")
    raw_profiles = raw.get("profiles")
    if not isinstance(raw_profiles, list):
        return None, "profiles is not a list"
    by_id: dict[str, VlmModelProfile] = {}
    for entry in raw_profiles:
        profile = _catalog_profile_from_mapping(entry)
        if profile is None:
            continue
        if profile.profile_id in by_id:
            # REQ-3: 同一ファイル内の重複は後勝ち（辞書の挙動に合わせる）。
            _catalog_log(f"vlm catalog: duplicate profile_id {profile.profile_id!r}; "
                         "the later entry wins")
        by_id[profile.profile_id] = profile
    return VlmCatalog(
        catalog_version=catalog_version,
        profiles=tuple(by_id.values()),
        updated_at=_catalog_str(raw.get("updated_at")),
        min_app_version=min_app_version,
        source=source,
    ), ""


def catalog_is_newer(catalog: VlmCatalog,
                     local_versions: Iterable[str]) -> bool:
    """採用判定（REQ-4／REQ-29）。手元の最大版より厳密に新しいときだけ True。"""
    candidate = catalog.version_tuple
    if candidate is None:
        return False
    local: list[tuple[int, ...]] = []
    for raw in local_versions:
        parsed = parse_catalog_version(raw)
        if parsed is not None:
            local.append(parsed)
    return all(candidate > version for version in local)


def read_catalog_file(path: Path, *, source: str = "",
                      app_version: str = "") -> tuple[VlmCatalog | None, str]:
    """JSON ファイルを読み、検証する。読めない／壊れている場合も例外を出さない。"""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError, RecursionError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return catalog_from_mapping(raw, source=source or str(path),
                                app_version=app_version)


def bundled_catalog_path() -> Path:
    """同梱カタログの場所（凍結ビルドでは _internal/catalog/）。"""
    resource = RESOURCE_DIR / BUNDLED_CATALOG_RELPATH
    if resource.is_file():
        return resource
    return BASE_DIR / BUNDLED_CATALOG_RELPATH


_BUNDLED_CATALOG: VlmCatalog | None = None


@dataclass(frozen=True)
class LiveModel:
    """A model currently listed by a provider's live model-list API."""
    model_id: str
    display_name: str = ""


_LIVE_MODELS: dict[str, tuple[LiveModel, ...]] = {}
_LIVE_PROVIDERS_LOADED: set[str] = set()
_LIVE_LOCK = threading.RLock()


def set_live_models(provider_id: str, models) -> None:
    """Cache one provider's filtered live VLM list for this process.

    Passing an empty list still marks the provider as loaded: the catalog must not
    reintroduce a model whose provider explicitly returned no matching entries.
    """
    provider = (provider_id or "").strip().lower()
    if not provider:
        return
    normalized: list[LiveModel] = []
    seen: set[str] = set()
    for item in models:
        model_id = str(getattr(item, "model_id", item) or "").strip()
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        display_name = str(getattr(item, "display_name", "") or "").strip()
        normalized.append(LiveModel(model_id=model_id, display_name=display_name))
    with _LIVE_LOCK:
        _LIVE_MODELS[provider] = tuple(normalized)
        _LIVE_PROVIDERS_LOADED.add(provider)


def clear_live_models(provider_id: str | None = None) -> None:
    with _LIVE_LOCK:
        if provider_id is None:
            _LIVE_MODELS.clear()
            _LIVE_PROVIDERS_LOADED.clear()
            return
        provider = (provider_id or "").strip().lower()
        _LIVE_MODELS.pop(provider, None)
        _LIVE_PROVIDERS_LOADED.discard(provider)


def live_models(provider_id: str) -> tuple[LiveModel, ...]:
    with _LIVE_LOCK:
        return _LIVE_MODELS.get((provider_id or "").strip().lower(), ())


def live_models_loaded(provider_id: str) -> bool:
    with _LIVE_LOCK:
        return (provider_id or "").strip().lower() in _LIVE_PROVIDERS_LOADED


def any_live_models_loaded() -> bool:
    with _LIVE_LOCK:
        return bool(_LIVE_PROVIDERS_LOADED)


def live_loaded_providers() -> tuple[str, ...]:
    with _LIVE_LOCK:
        return tuple(_LIVE_PROVIDERS_LOADED)


def live_model_order() -> tuple[tuple[str, str], ...]:
    """(provider, model_id) in the order the lists were fetched."""
    with _LIVE_LOCK:
        return tuple(
            (provider, item.model_id)
            for provider, items in tuple(_LIVE_MODELS.items())
            for item in tuple(items)
        )


def is_live_model(provider_id: str, model_id: str) -> bool:
    """True when a provider's live list is loaded and contains this exact id.

    A provider whose list has not been fetched is treated as unknown (True), so the
    bundled catalog can bootstrap the first run.
    """
    provider = (provider_id or "").strip().lower()
    with _LIVE_LOCK:
        if provider not in _LIVE_PROVIDERS_LOADED:
            # Not fetching a provider is not evidence that a model is absent. Treat it
            # as unknown so one provider's list cannot disable all other routes.
            return True
        target = _live_model_key(model_id)
        return any(_live_model_key(item.model_id) == target
                   for item in _LIVE_MODELS.get(provider, ()))


def _live_model_key(model_id: object) -> str:
    """Compare live/binding ids without the free-tier modifier."""
    low = str(model_id or "").strip().lower()
    return low[:-len(":free")] if low.endswith(":free") else low


def live_model_display_name(provider_id: str, model_id: str) -> str:
    target = _live_model_key(model_id)
    for item in live_models(provider_id):
        if _live_model_key(item.model_id) == target:
            if item.display_name:
                return item.display_name
            break
    # Mechanical fallback: drop a provider/model prefix and turn separators into
    # spaces, preserving the model's own casing as much as possible.
    raw = str(model_id or "").strip()
    raw = raw.split(":", 1)[0]
    if "/" in raw:
        raw = raw.rsplit("/", 1)[1]
    return re.sub(r"[_\-.]+", " ", raw).strip() or raw


def profile_live_state(profile: VlmModelProfile) -> bool | None:
    """True=live, False=known absent, None=no live provider covers this profile."""
    if not _LIVE_PROVIDERS_LOADED:
        return None
    for provider_id, binding in profile.bindings.items():
        if is_live_model(provider_id, binding.model_id):
            return True
    return False


def bundled_catalog() -> VlmCatalog:
    """アプリ同梱カタログ（プロセス内で1度だけ読む）。"""
    global _BUNDLED_CATALOG
    if _BUNDLED_CATALOG is None:
        from constants import APP_VERSION
        path = bundled_catalog_path()
        catalog, reason = read_catalog_file(path, source="bundled",
                                            app_version=APP_VERSION)
        if catalog is None:
            _catalog_log(f"vlm catalog: bundled catalog is unusable ({reason}): {path}")
            catalog = VlmCatalog(catalog_version="0.0.0", source="bundled")
        _BUNDLED_CATALOG = catalog
    return _BUNDLED_CATALOG


def reset_bundled_catalog_cache() -> None:
    """同梱カタログを読み直す（テスト・検証用）。"""
    global _BUNDLED_CATALOG
    _BUNDLED_CATALOG = None


def shipped_profiles() -> list[VlmModelProfile]:
    """Bundled catalog profiles. User profiles are layered by vlm_config."""
    return list(bundled_catalog().profiles)


class VlmModelRegistry:
    """内蔵モデルプロファイルの集合。model_registry.py（ローカル ONNX 用）とは混在させない。"""

    def __init__(self, profiles: list[VlmModelProfile] | None = None):
        self._profiles: dict[str, VlmModelProfile] = {}
        for p in profiles or []:
            self.add(p)

    def add(self, profile: VlmModelProfile) -> None:
        self._profiles[profile.profile_id] = profile

    def get(self, profile_id: str) -> VlmModelProfile | None:
        return self._profiles.get(profile_id)

    def all_profiles(self) -> list[VlmModelProfile]:
        return list(self._profiles.values())

    def resolve_alias(self, name: str) -> VlmModelProfile | None:
        """profile_id / canonical_model_id / alias / いずれかの binding.model_id で引く。"""
        key = name.strip()
        if key in self._profiles:
            return self._profiles[key]
        low = key.lower()
        for p in self._profiles.values():
            if p.canonical_model_id.lower() == low:
                return p
            if any(a.lower() == low for a in p.aliases):
                return p
            if any(b.model_id.lower() == low for b in p.bindings.values()):
                return p
        return None


# --- 出荷プロファイル名（後方互換の参照） -------------------------------------------
# プロファイルの実体は同梱 JSON（catalog/vlm_model_catalog.json）にある。ここに
# 残しているのは、既存コード・テストが profile_id ではなくモジュール定数名で
# プロファイルを参照しているためで、定義データではない。新しいプロファイルは
# JSON に足すだけでよく、ここへ定数を増やす必要はない。
def _bundled_profile(profile_id: str) -> VlmModelProfile:
    profile = bundled_catalog().get(profile_id)
    if profile is not None:
        return profile
    # 同梱カタログが読めない場合でも import を失敗させない（P-3）。中身が空なので
    # この経路のプロファイルは選択・生成に使えない。
    return VlmModelProfile(profile_id=profile_id, display_name=profile_id,
                           canonical_model_id=profile_id)


GEMMA_4_26B_A4B_IT = _bundled_profile("gemma-4-26b-a4b-it")
GEMMA_4_31B_IT = _bundled_profile("gemma-4-31b-it")
QWEN3_8_27B = _bundled_profile("qwen3.8-27b")
QWEN3_6_27B = _bundled_profile("qwen3.6-27b")
OPENAI_GPT_5_6_SOL = _bundled_profile("openai-gpt-5.6-sol")
OPENAI_GPT_5_6_TERRA = _bundled_profile("openai-gpt-5.6-terra")
OPENAI_GPT_5_6_LUNA = _bundled_profile("openai-gpt-5.6-luna")
CLAUDE_FABLE_5_1 = _bundled_profile("claude-fable-5-1")
CLAUDE_FABLE_5 = _bundled_profile("claude-fable-5")
CLAUDE_OPUS_5 = _bundled_profile("claude-opus-5")
CLAUDE_OPUS_4_8 = _bundled_profile("claude-opus-4-8")
CLAUDE_OPUS_4_7 = _bundled_profile("claude-opus-4-7")
CLAUDE_OPUS_4_6 = _bundled_profile("claude-opus-4-6")
CLAUDE_OPUS_4_5 = _bundled_profile("claude-opus-4-5")
CLAUDE_SONNET_5 = _bundled_profile("claude-sonnet-5")
CLAUDE_SONNET_4_6 = _bundled_profile("claude-sonnet-4-6")
CLAUDE_SONNET_4_5 = _bundled_profile("claude-sonnet-4-5")
CLAUDE_HAIKU_4_5 = _bundled_profile("claude-haiku-4-5")
GROK_4_6 = _bundled_profile("grok-4-6")


def _profile_reference_tokens(profile: VlmModelProfile) -> set[str]:
    """このプロファイルの「同一モデル」を表す代表トークン集合。"""
    toks: set[str] = set()
    for s in (profile.canonical_model_id, profile.base_model, profile.family):
        toks |= _sig_tokens(s)
    for a in profile.aliases:
        toks |= _sig_tokens(a)
    return toks


def match_model_id(profile: VlmModelProfile, provider_id: str,
                   candidates: list[str]) -> tuple[str | None, float]:
    """プロバイダーが返したモデル ID 一覧から、このプロファイルの正規モデルに
    もっとも合致するものを選ぶ。戻り値は (best_id | None, score[0..1])。

    ここでの狙いは「一覧の中でプロファイルのモデルはどれか」を当てること。
    任意モデルの自由選択ではない（プロバイダー切替の同一性判定は廃止済みで、
    これはピッカーの絞り込みと下書き照合にだけ使う）。
    """
    if not candidates:
        return None, 0.0
    # 候補の評価順は候補 ID で安定ソートして決める（REQ-F3）。プロバイダーの
    # 返却順で同点の勝者が入れ替わらないようにするため。大文字小文字だけ違う
    # 重複は、辞書順で先の表記を代表として残す（後勝ちに潰れない）。
    ordered = sorted({str(c) for c in candidates if str(c or "").strip()},
                     key=lambda c: (c.lower(), c))
    binding = profile.binding_for(provider_id)
    lowered: dict[str, str] = {}
    for c in ordered:
        lowered.setdefault(c.lower(), c)
    # 1) binding の既定 ID / alias が一覧にそのままあれば即決。
    exacts = [binding.model_id] if binding is not None else []
    exacts += list(profile.aliases) + [profile.canonical_model_id]
    for e in exacts:
        if e and e.lower() in lowered:
            return lowered[e.lower()], 1.0
    # 2) トークン一致で採点。
    ref = _profile_reference_tokens(profile)
    if not ref:
        return None, 0.0
    best_id, best_score = None, 0.0
    for c in ordered:
        ct = _sig_tokens(c)
        if not ct:
            continue
        inter = ref & ct
        # 数字トークン（27b / 12b など）の集合が食い違うなら別サイズ＝別モデル。
        # 強く減点する（REQ-F1: 世代トークン "4" だけの部分一致では通さない）。
        size_ok = _size_tokens_agree(ref, ct)
        score = len(inter) / len(ref | ct)
        if not size_ok:
            score *= 0.3
        if score > best_score:
            best_id, best_score = c, score
    return (best_id, best_score) if best_score >= 0.34 else (None, best_score)


def looks_same_family(profile: VlmModelProfile, model_id: str) -> bool:
    """model_id がプロファイルと「だいたい同じモデル」に見えるか（緩いチェック）。

    サイズ・世代トークンのガードは match_model_id() と同じ「集合の一致」で判定する
    （REQ-F2）。ここは「同一モデルとみなしてよいか」の最終段なので、積集合の有無で
    緩く通すと別サイズの兄弟が通ってしまう。
    """
    if not model_id:
        return False
    ref = _profile_reference_tokens(profile)
    ct = _sig_tokens(model_id)
    if not ref or not ct:
        return False
    if not _size_tokens_agree(ref, ct):
        return False
    return len(ref & ct) >= 1


# 現在のVLM UIで取得できても、画像入力を受け付けないことが公式仕様で明確な
# モデル群。GroqのCompoundはテキスト／ツール用で、画像キャプション経路には使えない。
# 将来のモデル追加で一覧から漏れても、既知の非VLMだけは安全側で弾く。
_KNOWN_NON_VISION_MODEL_IDS = {
    "groq": frozenset({
        "groq/compound",
        "groq/compound-mini",
        "compound",
        "compound-mini",
        "compound-beta",
        "compound-beta-mini",
        "groq/compound-beta",
        "groq/compound-beta-mini",
    }),
    # xAI: grok-3 / grok-2 の素体はテキスト専用。grok-build / grok-code は
    # コーディング特化でキャプション経路には使わない。
    "xai": frozenset({
        "grok-3", "grok-3-latest", "grok-3-fast", "grok-3-fast-latest",
        "grok-3-mini", "grok-3-mini-latest", "grok-3-mini-fast", "grok-3-mini-fast-latest",
        "grok-2", "grok-2-latest", "grok-2-1212",
        "grok-beta",
        "grok-build-0.1", "grok-code-fast-1",
    }),
}

# 選択プロファイルに binding がない場合でも、モデル一覧からVLMを探せるようにするための
# 既知の画像対応ID。通常のプロファイルでは binding のIDを優先して判定する。
# Groqの現行Visionドキュメントに掲載されている画像対応モデルもここへ明示する。
_KNOWN_VISION_MODEL_IDS = {
    "gemini": frozenset({
        "gemma-4-26b-a4b-it",
        "gemma-4-31b-it",
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-lite-preview",
        "gemini-3.1-pro-preview",
        "gemini-3.1-pro-preview-customtools",
        "gemini-3-flash-preview",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.5-pro",
        "gemini-2.5-pro-preview",
    }),
    "groq": frozenset({
        "qwen/qwen3.8-27b",
        # "meta-llama/llama-4-scout-17b-16e-instruct" と "qwen/qwen3.6-27b" は
        # 2026-09-22の実機 /models 一覧(13件)に無かったため削除。
    }),
    "openai": frozenset({
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4.1",
        "gpt-4.1-mini",
        "gpt-4.1-nano",
        "gpt-4-turbo",
        "gpt-5",
        "gpt-5-mini",
        "gpt-5-nano",
        "gpt-5-pro",
        "gpt-5.1",
        "gpt-5.2",
        "gpt-5.2-pro",
        "gpt-5.4",
        "gpt-5.4-mini",
        "gpt-5.4-nano",
        "gpt-5.4-pro",
        "gpt-5.5",
        "gpt-5.5-pro",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
        "o1",
        "o1-pro",
        "o3",
        "o3-mini",
        "o3-pro",
        "o4-mini",
    }),
    "anthropic": frozenset({
        "claude-fable-5-1",
        "claude-fable-5",
        "claude-opus-5",
        "claude-opus-4-8",
        "claude-opus-4-7",
        "claude-opus-4-6",
        "claude-opus-4-5-20251101",
        "claude-sonnet-5",
        "claude-sonnet-4-6",
        "claude-sonnet-4-5-20250929",
        "claude-haiku-4-5-20251001",
    }),
    "cloudflare": frozenset({
        "@cf/google/gemma-4-26b-a4b-it",
        # "@cf/google/gemma-4-31b-it" removed: confirmed live absent from a real
        # /ai/models/search listing, and a real generation request gets 403
        # "This account is not allowed to access @cf/google/gemma-4-31b-it"
        # (worded like a permissions error but is actually unknown-model - the
        # same account's key passes a lightweight auth-only check against the
        # same endpoint). See GEMMA_4_31B_IT's binding comment above.
        "@cf/meta/llama-3.2-11b-vision-instruct",
        "@cf/meta/llama-4-scout-17b-16e-instruct",
        # "@cf/mistral/mistral-small-3.1-24b-instruct",  # Mistral系VLMは一時停止
        "@cf/moonshotai/kimi-k2.6",
        "@cf/moonshotai/kimi-k2.7-code",
        # 以下4件は2026-09-22の実機 /ai/models/search 一覧(65件)に無かったため削除:
        # "@cf/google/gemma-3-12b-it", "@cf/moonshotai/kimi-k2.5",
        # "@cf/moondream/moondream3.1-9b-a2b", "@cf/uform/uform-gen2-qwen-500m"。
        # いずれも実プロファイルのbindingには使われていない(静的カタログの
        # 未対応経路向け許可リストのみ)ため、削除の実害は無い。
    }),
    "nvidia": frozenset({
        "adept/fuyu-8b",
        "google/gemma-3-4b-it",
        "google/gemma-3-12b-it",
        "google/gemma-4-31b-it",
        "meta/llama-3.2-11b-vision-instruct",
        "meta/llama-3.2-90b-vision-instruct",
        "meta/muse-glimmer-30b",
        "microsoft/kosmos-2",
        "microsoft/phi-3-vision-128k-instruct",
        "moonshotai/kimi-k2.6",
        "nvidia/cosmos-reason2-8b",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        "nvidia/neva-22b",
        "nvidia/vila",
    }),
    # xAI Grok。/v1/language-models の input_modalities が本来の判定材料で、
    # ここはメタデータを取れないとき（旧 /v1/models、カスタム接続等）の保険。
    "xai": frozenset({
        "grok-4.6", "grok-4.5", "grok-4.3",
        "grok-4.20-0309-reasoning", "grok-4.20-0309-non-reasoning",
        "grok-4.20-multi-agent-0309",
        "grok-4", "grok-4-latest", "grok-4-0709",
        "grok-4-fast", "grok-4-fast-reasoning", "grok-4-fast-non-reasoning",
        "grok-4-1-fast", "grok-4.1-fast",
        "grok-2-vision", "grok-2-vision-latest", "grok-2-vision-1212",
        "grok-vision-beta",
        "latest",
    }),
    # Mistral/Pixtral: VLMは存在するが、内蔵キャプション経路としては一時停止。
    # "mistral": frozenset({
    #     "mistral-large-2512",
    #     "mistral-medium-2508",
    #     "mistral-small-2506",
    #     "mistral-small-3.1-24b-instruct",
    #     "mistral-small-3.2-24b-instruct",
    #     "ministral-3b-2512",
    #     "ministral-8b-2512",
    #     "ministral-14b-2512",
    #     "magistral-small-2509",
    #     "magistral-medium-2509",
    #     "pixtral-12b-2409",
    #     "pixtral-large-latest",
    # }),
}

# 実際の一覧APIが返した能力確認済みID。プロセス内だけで保持し、設定ファイルへは
# 保存しない。次回起動後も一覧を再取得すれば同じ判定になるため、古いカタログを
# 永続化して実行経路を誤って有効化することを避ける。
_DISCOVERED_VLM_MODEL_IDS: dict[str, set[str]] = {}


def register_discovered_vlm_ids(provider_id: str, model_ids: list[str] | set[str]) -> None:
    """一覧APIでVLMと確認したIDを、現在のプロセスの安全判定へ登録する。"""
    provider = (provider_id or "").strip().lower()
    if not provider:
        return
    bucket = _DISCOVERED_VLM_MODEL_IDS.setdefault(provider, set())
    for model_id in model_ids:
        low = _base_catalog_model_id(str(model_id or ""))
        if low and low not in _KNOWN_NON_VISION_MODEL_IDS.get(provider, ()):
            bucket.add(low)


def _base_catalog_model_id(model_id: str) -> str:
    """OpenRouter等の一覧に付く batch/free 修飾子を外した比較用IDを返す。"""
    low = (model_id or "").strip().lower()
    if low.endswith(":batch"):
        return low[:-len(":batch")]
    return low


def _modality_list(value: object) -> set[str] | None:
    if isinstance(value, (list, tuple, set)):
        return {str(v).strip().lower() for v in value if str(v).strip()}
    if isinstance(value, str) and value.strip():
        return {v.strip().lower() for v in re.split(r"[,+>]+", value) if v.strip()}
    return None


def _metadata_modalities(metadata: dict) -> tuple[set[str] | None, set[str] | None]:
    """OpenRouter/HF/Vercelの異なる能力フィールドを共通形へ読む。"""
    architecture = metadata.get("architecture")
    architecture = architecture if isinstance(architecture, dict) else {}
    modalities = metadata.get("modalities")
    modalities = modalities if isinstance(modalities, dict) else {}
    def first_declared(*values: object) -> set[str] | None:
        for value in values:
            parsed = _modality_list(value)
            if parsed is not None:
                return parsed
        return None

    inputs = first_declared(architecture.get("input_modalities"), modalities.get("input"),
                            metadata.get("input_modalities"))
    outputs = first_declared(architecture.get("output_modalities"), modalities.get("output"),
                             metadata.get("output_modalities"))
    # OpenRouterの旧形式などは配列ではなく ``text+image->text`` だけを返す。
    if inputs is None and outputs is None:
        modality = architecture.get("modality") or modalities.get("modality") \
            or metadata.get("modality")
        if isinstance(modality, str) and "->" in modality:
            left, right = modality.split("->", 1)
            inputs = _modality_list(left)
            outputs = _modality_list(right)
    return inputs, outputs


def _static_model_capability(provider_id: str, model_id: str) -> tuple[bool | None, str]:
    """能力メタデータを返さないAPI向けの公式カタログ由来の保守的判定。"""
    provider = (provider_id or "").strip().lower()
    low = _base_catalog_model_id(model_id)
    if not low:
        return None, "empty model id"
    if low in _KNOWN_NON_VISION_MODEL_IDS.get(provider, ()):
        return False, "known non-vision model"
    if any(x in low for x in ("embedding", "-embed", "/embed", "rerank", "moderation",
                              "content-safety", "guardrail")):
        return False, "non-caption model family"
    if low in _KNOWN_VISION_MODEL_IDS.get(provider, ()):
        return True, "provider catalog allowlist"

    if provider == "gemini":
        if low.startswith("gemini-"):
            if any(x in low for x in ("-image", "-live", "-tts", "-transcribe", "-audio")):
                return False, "Gemini media/audio model"
            if "embedding" not in low:
                return True, "Google Gemini model catalog"
        if low.startswith("gemma-") and low.startswith(("gemma-3-", "gemma-4-")):
            return True, "Google Gemma model documentation"
    elif provider == "anthropic":
        if low.startswith(("claude-fable-", "claude-opus-", "claude-sonnet-", "claude-haiku-")):
            return True, "Anthropic Claude model documentation"
    elif provider == "openai":
        if any(x in low for x in ("embedding", "whisper", "transcri", "tts", "realtime",
                                  "moderation", "audio", "image")):
            return False, "OpenAI non-caption model family"
        if low.startswith(("gpt-4o", "gpt-4.1", "gpt-4-turbo", "gpt-5", "o1", "o3", "o4-")):
            return True, "OpenAI model documentation"
    # elif provider == "mistral":
    #     if any(x in low for x in ("pixtral", "magistral", "ministral-3", "mistral-large-3",
    #                               "mistral-medium-3", "mistral-small-3.1", "mistral-small-3.2")):
    #         return True, "Mistral vision model documentation"
    elif provider == "nvidia":
        if (low.startswith(("google/gemma-3-", "google/gemma-4-"))
                or any(x in low for x in ("vision", "vlm", "-vl", "fuyu", "kosmos",
                                          "neva", "vila", "muse-glimmer", "omni",
                                          "cosmos-reason", "phi-3.5-vision", "kimi-k2.6"))):
            return True, "NVIDIA visual model catalog"
    elif provider == "cloudflare":
        if any(x in low for x in ("image-to-text", "moondream", "vision", "gemma-3-",
                                  "gemma-4-", "kimi-k2.5", "kimi-k2.6", "kimi-k2.7")):
            return True, "Cloudflare Workers AI model catalog"
    elif provider == "groq":
        if low in {"meta-llama/llama-4-scout-17b-16e-instruct", "qwen/qwen3.6-27b",
                   "qwen/qwen3.8-27b"}:
            return True, "Groq vision documentation"
    elif provider == "xai":
        if "vision" in low:
            return True, "xAI Grok vision model"
        # grok-4 系（grok-4.6 / grok-4.3 / grok-4-fast など）は入力マルチモーダル。
        # grok-3 / grok-2 素体、grok-build / grok-code はテキスト専用。
        if re.match(r"grok-4(?:[.\-]|$)", low) and not any(
                x in low for x in ("code", "build")):
            return True, "xAI Grok 4 family documentation"
    return None, "capability not declared by provider"


def classify_model_capability(provider_id: str, model_id: str,
                              metadata: dict | None = None) -> tuple[bool | None, str]:
    """モデルが画像を入力し、テキストを出力するVLMかを判定する。

    一覧APIの能力メタデータを最優先し、メタデータを持たないAPIだけ公式カタログの
    保守的な判定へフォールバックする。戻り値は (判定, 根拠) で、判定Noneは不明。
    """
    data = metadata if isinstance(metadata, dict) else {}
    provider = (provider_id or "").strip().lower()
    low_id = (model_id or "").strip().lower()
    if low_id.endswith(":batch"):
        return False, "batch-only route is not chat caption API"
    if provider == "openrouter" and low_id in {
        "openrouter/auto", "openrouter/auto-beta", "openrouter/free",
    }:
        return False, "router route is not a fixed caption model"
    if provider == "openrouter" and low_id.startswith("~"):
        return False, "router alias is not a fixed caption model"
    task = data.get("task") or data.get("task_name") or ""
    if isinstance(task, dict):
        task = task.get("name") or task.get("id") or ""
    task_text = str(task).strip().lower()
    flags = data.get("tags") or data.get("capabilities") or []
    flag_text = " ".join(str(x) for x in flags) if isinstance(flags, (list, tuple, set)) else str(flags)
    searchable = f"{task_text} {flag_text} {(data.get('description') or '')}".lower()
    if any(x in searchable for x in (
        "text-to-image", "text to image", "image generation", "image-generation",
        "text to video", "text-to-video", "music generation", "speech-to-text",
        "text-to-speech", "embedding", "content safety", "content-safety", "guardrail",
        "moderation model", "router that", "auto router",
    )):
        return False, "model list task is not caption VLM"
    inputs, outputs = _metadata_modalities(data)
    if inputs is not None:
        if "image" not in inputs:
            return False, "model list input_modalities excludes image"
        if outputs is not None and "text" not in outputs:
            return False, "model list output_modalities excludes text"
        return True, "model list input/output modalities"

    capabilities = data.get("capabilities")
    if isinstance(capabilities, dict) and "vision" in capabilities:
        if not bool(capabilities.get("vision")):
            return False, "model list capabilities.vision=false"
        return True, "model list capabilities.vision=true"

    # xAI のカタログ（/v1/models・/v1/language-models）は画像入力トークンの課金単価を
    # 持つ。input_modalities も明示的な capabilities.vision も無い応答で、これが正なら
    # 画像入力対応とみなす（明示的な否定より後に置く）。
    img_price = data.get("prompt_image_token_price")
    if isinstance(img_price, (int, float)) and not isinstance(img_price, bool) and img_price > 0:
        if outputs is not None and "text" not in outputs:
            return False, "image priced but output_modalities excludes text"
        return True, "model list prompt_image_token_price"

    if "image-to-text" in searchable or "vision" in searchable or "multimodal" in searchable:
        return True, "model list task/capability metadata"
    return _static_model_capability(provider_id, model_id)


def is_known_non_vision_model(provider_id: str, model_id: str) -> bool:
    """既知のテキスト専用モデルかを判定する。"""
    provider = (provider_id or "").strip().lower()
    model = (model_id or "").strip().lower()
    return model in _KNOWN_NON_VISION_MODEL_IDS.get(provider, ())


def _known_vision_model_ids(provider_id: str) -> set[str]:
    """内蔵プロファイルとプロバイダー公式掲載IDから既知のVLM IDを集める。"""
    provider = (provider_id or "").strip().lower()
    ids = set(_KNOWN_VISION_MODEL_IDS.get(provider, ()))
    # 走査対象は同梱カタログ層。利用者層は含めない。
    for profile in shipped_profiles():
        binding = profile.binding_for(provider)
        if binding is None:
            continue
        # REQ-23: 未確認 binding を「既知の VLM ID」にしない。生成候補から外れる
        # binding を、ピッカーの許可リスト経由で復活させないため。
        if binding.model_id and binding.vlm_capable:
            ids.add(binding.model_id.strip().lower())
    return ids


def _profile_model_ids(profile: VlmModelProfile, provider_id: str) -> set[str]:
    """プロファイルがこのプロバイダーで表す正規ID・別名を返す。"""
    ids = {profile.canonical_model_id.strip().lower()} if profile.canonical_model_id else set()
    ids.update(a.strip().lower() for a in profile.aliases if a.strip())
    binding = profile.binding_for(provider_id)
    if binding is not None and binding.model_id:
        ids.add(binding.model_id.strip().lower())
    return ids


def _known_profile_for_model(provider_id: str, model_id: str) -> VlmModelProfile | None:
    """既知IDを、同一IDを定義している出荷プロファイルへ結び付ける。

    REQ-F2: 兄弟の認識は binding の有無に依らず、プロファイルカタログ全体の
    正規 ID・別名から行う。binding を持つプロファイルだけを見ると、この
    プロバイダー向け binding を持たない兄弟（例: Groq binding の無い
    QWEN3_6_27B）を見落とし、別モデルが「使用可能」として通ってしまう。
    """
    low = (model_id or "").strip().lower()
    if not low:
        return None
    for candidate in shipped_profiles():
        if low in _profile_model_ids(candidate, provider_id):
            return candidate
    return None


def is_vlm_model_id(profile: VlmModelProfile | None, provider_id: str,
                    model_id: str) -> bool:
    """選択中のVLMプロファイルで利用可能なモデルIDかを判定する。

    選択プロファイルに binding がある経路は、同じモデルに対応するIDだけを許可する。
    binding がない経路は、既知のVLM IDから選べるようにする。どちらの場合も、既知の
    テキスト専用モデルは許可しない。
    """
    if not (model_id or "").strip() or is_known_non_vision_model(provider_id, model_id):
        return False
    if live_models_loaded(provider_id):
        # The provider's live list is authoritative once loaded. The dialog only
        # caches entries that passed filter_vlm_catalog().
        return is_live_model(provider_id, model_id)
    known_profile = _known_profile_for_model(provider_id, model_id)
    if profile is not None and profile.binding_for(provider_id) is not None:
        low = model_id.strip().lower()
        binding = profile.binding_for(provider_id)
        # A profile's aliases are shared metadata, but many aliases are provider
        # specific (for example OpenRouter's :free ID is not Gemini's ID). The
        # current provider's exact binding is authoritative; an exact binding from
        # another provider is not an acceptable substitute. Identical IDs on two
        # providers remain valid because the current binding matches first.
        if binding is not None and low == binding.model_id.strip().lower():
            static_capability, _ = classify_model_capability(provider_id, model_id)
            discovered = _DISCOVERED_VLM_MODEL_IDS.get(
                (provider_id or "").strip().lower(), set())
            # Explicit static rejection (for example a :batch route or known
            # text-only ID) always wins over persisted/discovered allowlists.
            return (static_capability is not False
                    and (binding.vlm_capable
                         or static_capability is True
                         or low in _known_vision_model_ids(provider_id)
                         or _base_catalog_model_id(model_id) in discovered))
        if any(other_provider != provider_id
               and other_binding.model_id.strip().lower() == low
               for other_provider, other_binding in profile.bindings.items()):
            return False
        if profile.canonical_model_id and low == profile.canonical_model_id.strip().lower():
            return True
        if low in {alias.strip().lower() for alias in profile.aliases if alias.strip()}:
            return False
        # 既知の別プロファイルIDを、同じ世代というだけで別モデルとして採用しない。
        if known_profile is not None and known_profile.profile_id != profile.profile_id:
            return False
        return looks_same_family(profile, model_id)
    # No binding for this provider on the current profile: any known-good VLM id
    # for the provider is normally an acceptable manual choice (a Gemma profile
    # picking a Claude model via a manual override is a deliberate, unambiguous
    # cross-vendor choice). But a same-family sibling profile's id (e.g.
    # gemma-4-31b-it accepting gemma-4-26b-a4b-it's cloudflare id) looks like it
    # could be "this same model, just this provider's exact ID" and would get
    # silently accepted, wired in, and shown as an enabled/verified route -
    # while actually running a different-sized model under the current
    # profile's name. Reject that specific case; a genuinely different family
    # from another profile is still fine (see is_vlm_model_id's docstring).
    if (profile is not None and known_profile is not None
            and known_profile.profile_id != profile.profile_id
            and known_profile.family == profile.family):
        return False
    low = _base_catalog_model_id(model_id)
    static_capability, _ = classify_model_capability(provider_id, model_id)
    return (low in _known_vision_model_ids(provider_id)
            or low in _DISCOVERED_VLM_MODEL_IDS.get((provider_id or "").strip().lower(), set())
            or static_capability is True)


def filter_vlm_model_ids(profile: VlmModelProfile | None, provider_id: str,
                         candidates: list[str]) -> list[str]:
    """モデル一覧から、選択中プロファイルで使えるVLM IDだけを返す。"""
    out: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        model_id = str(candidate or "").strip()
        if model_id and model_id not in seen and is_vlm_model_id(profile, provider_id, model_id):
            seen.add(model_id)
            out.append(model_id)
    return out


def new_vlm_model_ids(provider_id: str, candidate_ids: list[str]) -> list[str]:
    """VLM対応が確認できた一覧のうち、出荷カタログに未登録のIDだけを返す。

    出荷カタログ層の binding（確認済み・未確認の両方）と _KNOWN_VISION_MODEL_IDS に
    無いIDを、プロバイダーが新しく公開した可能性のあるモデルとして検出する（自動で
    プロファイルへ追加はしない。UI側で「新モデルを検出」の通知材料として使う）。
    REQ-19: カタログに収録済みのIDは、vlm_capable が未確認でも「未登録」として
    通知しない。
    """
    known = _known_vision_model_ids(provider_id)
    # REQ-23 の許可リスト（_known_vision_model_ids）には未確認 binding を混ぜない。
    # ここは「カタログに載っているか」だけを見る別の集合。
    provider = (provider_id or "").strip().lower()
    for profile in shipped_profiles():
        binding = profile.binding_for(provider)
        if binding is not None and binding.model_id:
            known.add(binding.model_id.strip().lower())
    out: list[str] = []
    seen: set[str] = set()
    for candidate in candidate_ids:
        model_id = str(candidate or "").strip()
        low = _base_catalog_model_id(model_id)
        if not low or low in known or low in seen:
            continue
        seen.add(low)
        out.append(model_id)
    return out


def default_registry() -> VlmModelRegistry:
    """同梱カタログ層のレジストリ。利用者層は含めない。"""
    return VlmModelRegistry(shipped_profiles())
