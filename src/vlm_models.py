"""Live VLM model lists, capability classification, and local list persistence.

Provider live lists are the source of truth; there is no bundled model catalog.
Model selection is connection id + model id. The model-profile binding data is kept
only as a frozen fallback table in ``vlm_model_equivalents``.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from datetime import datetime, timezone
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from constants import BASE_DIR, RESOURCE_DIR, WRITABLE_BASE_DIR
from text_io import atomic_write_text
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
    """Internal route descriptor for a selected connection + model.

    It is not a user-selectable unit; the picker and settings store a connection
    id and a live model id. This object only carries the routing bindings.
    """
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
class LiveModel:
    """A model currently listed by a provider's live model-list API."""
    model_id: str
    display_name: str = ""
    supports_image_input: bool | None = None
    supports_text_output: bool | None = None
    capability_source: str = ""


_LIVE_MODELS: dict[str, tuple[LiveModel, ...]] = {}
_LIVE_PROVIDERS_LOADED: set[str] = set()
_LIVE_FETCHED_AT: dict[str, str] = {}
_LIVE_LOCK = threading.RLock()
LIVE_MODEL_LISTS_DIR = WRITABLE_BASE_DIR / "vlm_model_lists"
LIVE_MODEL_LISTS_VERSION = 1


def _live_list_filename(provider_id: str) -> str:
    safe = re.sub(r"[^a-z0-9_.-]+", "_", str(provider_id or "").strip().lower())
    return f"{safe or 'unknown'}.json"


def save_live_models(provider_id: str, models, fetched_at: str | None = None) -> bool:
    """Persist one provider's successfully fetched VLM list (REQ-S1/S3)."""
    provider = str(provider_id or "").strip().lower()
    if not provider:
        return False
    rows = []
    for item in models:
        model_id = str(getattr(item, "model_id", item) or "").strip()
        if not model_id:
            continue
        rows.append({
            "model_id": model_id,
            "display_name": str(getattr(item, "display_name", "") or ""),
            "supports_image_input": getattr(item, "supports_image_input", None),
            "supports_text_output": getattr(item, "supports_text_output", None),
            "capability_source": str(getattr(item, "capability_source", "") or ""),
        })
    stamp = fetched_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload = {
        "version": LIVE_MODEL_LISTS_VERSION,
        "provider_id": provider,
        "fetched_at": stamp,
        "models": rows,
    }
    try:
        LIVE_MODEL_LISTS_DIR.mkdir(parents=True, exist_ok=True)
        atomic_write_text(LIVE_MODEL_LISTS_DIR / _live_list_filename(provider),
                          json.dumps(payload, ensure_ascii=False, indent=2),
                          fsync=True, verify=True)
        with _LIVE_LOCK:
            _LIVE_FETCHED_AT[provider] = stamp
        return True
    except (OSError, UnicodeError, ValueError, TypeError):
        return False


def remove_saved_live_models(provider_id: str) -> None:
    """Delete a provider's saved list (used when its account/scope changes)."""
    provider = str(provider_id or "").strip().lower()
    if not provider:
        return
    try:
        (LIVE_MODEL_LISTS_DIR / _live_list_filename(provider)).unlink(missing_ok=True)
    except OSError:
        pass


def load_saved_live_models() -> int:
    """Restore saved provider lists into the in-memory registry (REQ-S2).

    Broken or unrecognised files are ignored as "not fetched" so startup is not
    blocked. Returns the number of restored providers.
    """
    restored = 0
    try:
        files = sorted(LIVE_MODEL_LISTS_DIR.glob("*.json"))
    except OSError:
        return 0
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("version") != LIVE_MODEL_LISTS_VERSION:
                continue
            provider = str(data.get("provider_id", "")).strip().lower()
            rows = data.get("models")
            if not provider or not isinstance(rows, list):
                continue
            models: list[LiveModel] = []
            invalid = False
            for row in rows:
                if (not isinstance(row, dict)
                        or not isinstance(row.get("model_id"), str)
                        or not row["model_id"].strip()):
                    invalid = True
                    break
                models.append(LiveModel(
                    model_id=row["model_id"].strip(),
                    display_name=str(row.get("display_name", "") or ""),
                    supports_image_input=row.get("supports_image_input"),
                    supports_text_output=row.get("supports_text_output"),
                    capability_source=str(row.get("capability_source", "") or ""),
                ))
            if invalid:
                # One malformed row invalidates the provider file; treat it as
                # not fetched rather than half-loading a corrupted list.
                continue
            with _LIVE_LOCK:
                _LIVE_MODELS[provider] = tuple(models)
                _LIVE_PROVIDERS_LOADED.add(provider)
                _LIVE_FETCHED_AT[provider] = str(data.get("fetched_at", "") or "")
            try:
                from utils import write_debug_log
                write_debug_log(
                    f"vlm_models: restored {provider} live list fetched_at="
                    f"{_LIVE_FETCHED_AT.get(provider, 'unknown')}")
            except Exception:
                pass
            restored += 1
        except (OSError, ValueError, TypeError):
            continue
    return restored


def set_live_models(provider_id: str, models) -> None:
    """Cache one provider's filtered live VLM list for this process.

    Passing an empty list still marks the provider as loaded: a stale/default route
    must not reintroduce a model whose provider explicitly returned no matches.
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
        display_name = (str(getattr(item, "display_name", "") or "").strip()
                        or _mechanical_display_name(model_id))
        normalized.append(LiveModel(
            model_id=model_id, display_name=display_name,
            supports_image_input=getattr(item, "supports_image_input", None),
            supports_text_output=getattr(item, "supports_text_output", None),
            capability_source=str(getattr(item, "capability_source", "") or ""),
        ))
    with _LIVE_LOCK:
        _LIVE_MODELS[provider] = tuple(normalized)
        _LIVE_PROVIDERS_LOADED.add(provider)
    # Every caller reaches this only after a successful fetch. A failed fetch
    # never calls set_live_models(), so the previous file is left untouched.
    return save_live_models(provider, normalized)


def clear_live_models(provider_id: str | None = None) -> None:
    with _LIVE_LOCK:
        if provider_id is None:
            _LIVE_MODELS.clear()
            _LIVE_PROVIDERS_LOADED.clear()
            _LIVE_FETCHED_AT.clear()
            return
        provider = (provider_id or "").strip().lower()
        _LIVE_MODELS.pop(provider, None)
        _LIVE_PROVIDERS_LOADED.discard(provider)
        _LIVE_FETCHED_AT.pop(provider, None)


def live_models_fetched_at(provider_id: str) -> str:
    """Return the saved/current fetch timestamp for a provider (may be empty)."""
    with _LIVE_LOCK:
        return _LIVE_FETCHED_AT.get((provider_id or "").strip().lower(), "")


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


def is_live_model(provider_id: str, model_id: str) -> bool:
    """True when a provider's live list is loaded and contains this exact id.

    A provider whose list has not been fetched is treated as unknown (True), so one
    provider's fetch cannot disable the other routes.
    """
    provider = (provider_id or "").strip().lower()
    with _LIVE_LOCK:
        if provider not in _LIVE_PROVIDERS_LOADED:
            # Not fetching a provider is not evidence that a model is absent. Treat it
            # as unknown so one provider's list cannot disable all other routes.
            return True
        target = str(model_id or "").strip().lower()
        for item in _LIVE_MODELS.get(provider, ()):
            listed = str(item.model_id or "").strip().lower()
            if listed == target:
                return True
            # A :free selection may be served by the bare listing; a paid
            # selection must not be treated as listed when only :free exists.
            if target.endswith(":free") and listed == target[:-len(":free")]:
                return True
        return False


def _live_model_key(model_id: object) -> str:
    """Compare live/binding ids without the free-tier modifier."""
    low = str(model_id or "").strip().lower()
    return low[:-len(":free")] if low.endswith(":free") else low


def _mechanical_display_name(model_id: str) -> str:
    raw = str(model_id or "").strip().split(":", 1)[0]
    if "/" in raw:
        raw = raw.rsplit("/", 1)[1]
    return re.sub(r"[_\-.]+", " ", raw).strip() or str(model_id or "").strip()


def live_model_display_name(provider_id: str, model_id: str) -> str:
    target = _live_model_key(model_id)
    for item in live_models(provider_id):
        if _live_model_key(item.model_id) == target:
            if item.display_name:
                return item.display_name
            break
    # Mechanical fallback: drop a provider/model prefix and turn separators into
    # spaces, preserving the model's own casing as much as possible.
    return _mechanical_display_name(model_id)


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
    """Provider allowlists plus ids discovered from a successful live fetch."""
    provider = (provider_id or "").strip().lower()
    ids = set(_KNOWN_VISION_MODEL_IDS.get(provider, ()))
    ids.update(_DISCOVERED_VLM_MODEL_IDS.get(provider, set()))
    return ids


def is_vlm_model_id(profile: VlmModelProfile | None, provider_id: str,
                    model_id: str) -> bool:
    """Whether this model id can serve as a caption VLM for the connection.

    The live list is authoritative once loaded. Before that, declared/static
    capability wins; a selected connection/model binding may confirm an otherwise
    unknown id, but never overrides an explicit text-only classification.
    """
    if not (model_id or "").strip() or is_known_non_vision_model(provider_id, model_id):
        return False
    if live_models_loaded(provider_id):
        return is_live_model(provider_id, model_id)
    capable, _source = classify_model_capability(provider_id, model_id)
    if capable is False:
        return False
    if capable is True:
        return True
    binding = profile.binding_for(provider_id) if profile is not None else None
    if binding is not None and binding.model_id.strip().lower() == model_id.strip().lower():
        return bool(binding.vlm_capable)
    return model_id.strip().lower() in _known_vision_model_ids(provider_id)
