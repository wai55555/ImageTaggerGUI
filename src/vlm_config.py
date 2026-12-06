"""AppSettings と vlm_connections.json から VLM 実行時オブジェクトを組み立てる橋渡し。

app_settings.py（既存設定の器）と vlm_* 群（機能本体）を疎結合に保つため、両者を知る
のはこのモジュールだけにする。260901_VLM_spec.md 16章 / design.md 5章・11章。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

from constants import WRITABLE_BASE_DIR as BASE_DIR
from utils import write_debug_log
from vlm_connections import VlmConnection, default_builtin_connections, normalize_model_id
import vlm_models
from vlm_models import (
    ModelBinding, VlmModelProfile, VlmModelRegistry,
    _numeric_tokens, _sig_tokens, default_registry, is_vlm_model_id,
    register_discovered_vlm_ids,
)
from vlm_profiles import GenerationProfile
from vlm_router import RouterPolicy, parse_execution_mode

VLM_CONNECTIONS_PATH = BASE_DIR / "vlm_connections.json"
VLM_CONNECTIONS_VERSION = 1
VLM_PROFILES_PATH = BASE_DIR / "vlm_profiles.json"
VLM_PROFILES_VERSION = 1


# --- vlm_connections.json（カスタム接続定義） ---------------------------------------

# REQ-4.2 / NFR-11: 壊れた設定 JSON を「空だった」として開かないための記録。
# ファイル名 → 理由。読み込みが成功したら消える。
_LOAD_PROBLEMS: dict[str, str] = {}


def load_problems() -> dict[str, str]:
    """直近の読み込みで壊れていた設定 JSON（ファイル名 → 理由）。"""
    return dict(_LOAD_PROBLEMS)


def _set_problem(name: str, reason: str) -> None:
    _LOAD_PROBLEMS[name] = reason
    write_debug_log(f"vlm_config: {name} is unreadable ({reason}); the file is left untouched")


def _clear_problem(name: str) -> None:
    _LOAD_PROBLEMS.pop(name, None)


def _reader_accepts(raw: bytes, *, expected_version: int, list_key: str) -> bool:
    """現行ローダーがこの生バイト列を読めるか（バックアップ要否の判定）。

    構文だけでなく、ローダーが拒否する条件（BOM 付き＝utf-8 で復号できない、
    未知バージョン、トップレベルが dict でない、対象キーが list でない）も含める。
    """
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    try:
        data = json.loads(text)
    except ValueError:
        return False
    if not isinstance(data, dict):
        return False
    version = data.get("version")
    if version is not None:
        if isinstance(version, bool):
            return False
        try:
            if int(version) != expected_version:
                return False
        except (TypeError, ValueError):
            return False
    entries = data.get(list_key)
    return isinstance(entries, list)


def _backup_unreadable(path: Path, *, expected_version: int, list_key: str) -> bool:
    """壊れた既存ファイルを、上書きする前に退避する（REQ-4.2 / NFR-11）。

    戻り値は「保存してよいか」。現行ローダーが読めないファイルだけを対象にし、
    正常なファイルはコピーしない。退避に失敗した場合は False を返し、呼び出し側は
    保存を中止する（原本を失わないことを優先する）。
    """
    if not path.is_file():
        return True
    try:
        raw = path.read_bytes()
    except OSError as e:
        write_debug_log(f"vlm_config: could not read {path.name} for backup: {e}")
        return False
    if _reader_accepts(raw, expected_version=expected_version, list_key=list_key):
        return True
    dest = path.with_name(f"{path.name}.broken-{time.strftime('%Y%m%d-%H%M%S')}.bak")
    try:
        tmp = dest.with_name(dest.name + ".part")
        tmp.write_bytes(raw)
        os.replace(tmp, dest)
        write_debug_log(f"vlm_config: backed up unreadable {path.name} to {dest.name}")
        return True
    except OSError as e:
        write_debug_log(f"vlm_config: could not back up {path.name}: {e}")
        return False


def _json_version_ok(data: dict, expected: int, *, name: str) -> bool:
    """設定 JSON の `version` を検証する（REQ-D9）。

    - `version` が無い場合は現行形式（version=expected 相当）として読む
      —旧版や手編集で version を持たないファイルを無効化しない（NFR-2）。
    - 未知の将来 version（と、数値として読めない値）は明示的に失敗させる。
      黙って読むと、意味の変わったフィールドを現行解釈で実行してしまう。
    """
    if "version" not in data:
        return True
    raw = data.get("version")
    if isinstance(raw, bool):  # int(True) == 1 で通してしまわない
        write_debug_log(
            f"vlm_config: ignoring {name}: unsupported version {raw!r} (expected {expected})")
        return False
    try:
        version = int(raw)
    except (TypeError, ValueError):
        write_debug_log(
            f"vlm_config: ignoring {name}: unsupported version {raw!r} (expected {expected})")
        return False
    if version != expected:
        write_debug_log(
            f"vlm_config: ignoring {name}: unsupported version {version} (expected {expected})")
        return False
    return True


def load_custom_connections() -> list[dict]:
    """vlm_connections.json のカスタム接続定義（生 dict）を返す。壊れていれば []。"""
    name = VLM_CONNECTIONS_PATH.name
    if not VLM_CONNECTIONS_PATH.is_file():
        _clear_problem(name)
        return []
    try:
        with VLM_CONNECTIONS_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        _set_problem(name, f"{type(e).__name__}: {e}")
        return []
    if not isinstance(data, dict):
        _set_problem(name, "top-level JSON is not an object")
        return []
    if not _json_version_ok(data, VLM_CONNECTIONS_VERSION, name=name):
        _set_problem(name, "unsupported version")
        return []
    conns = data.get("connections")
    if not isinstance(conns, list):
        _set_problem(name, "connections is not a list")
        return []
    _clear_problem(name)
    return [c for c in conns if isinstance(c, dict) and c.get("connection_id")]


def save_custom_connections(connections: list[dict]) -> bool:
    """カスタム接続定義を原子的に書き出す。秘密値は含めない前提（呼び出し側の責務）。"""
    payload = {"version": VLM_CONNECTIONS_VERSION, "connections": connections}
    # REQ-4.2: 壊れている原本は上書き前に退避する（黙って失わない）。
    # 退避できない場合は保存しない（原本を守る方を優先する）。
    if not _backup_unreadable(VLM_CONNECTIONS_PATH, expected_version=VLM_CONNECTIONS_VERSION,
                              list_key="connections"):
        return False
    tmp = VLM_CONNECTIONS_PATH.with_name(f"{VLM_CONNECTIONS_PATH.stem}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, VLM_CONNECTIONS_PATH)
        _clear_problem(VLM_CONNECTIONS_PATH.name)
        return True
    except (OSError, TypeError, ValueError) as e:
        write_debug_log(f"vlm_config: cannot write {VLM_CONNECTIONS_PATH.name}: {e}")
        return False
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _snapshot_file(path: Path) -> tuple[bool, bytes]:
    return (True, path.read_bytes()) if path.is_file() else (False, b"")


def _restore_file(path: Path, snapshot: tuple[bool, bytes]) -> bool:
    """Restore one transaction snapshot without exposing a partial file."""
    existed, payload = snapshot
    tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.rollback.tmp")
    try:
        if not existed:
            if path.exists():
                path.unlink()
            return True
        with tmp.open("wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return True
    except OSError as e:
        write_debug_log(f"vlm_config: cannot roll back {path.name}: {e}")
        return False
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def save_settings_transaction(connections: list[dict], *, config_path: Path,
                              save_config_callback: Callable[[], bool]) -> bool:
    """Save the connection JSON and config.ini as one rollback-capable unit."""
    paths = (VLM_CONNECTIONS_PATH, Path(config_path))
    try:
        snapshots = {path: _snapshot_file(path) for path in paths}
    except OSError as e:
        write_debug_log(f"vlm_config: cannot snapshot settings transaction: {e}")
        return False

    if not save_custom_connections(connections):
        return False
    try:
        if save_config_callback():
            return True
    except Exception as e:  # noqa: BLE001 - callback boundary; rollback below
        write_debug_log(f"vlm_config: config save callback failed: {type(e).__name__}: {e}")

    restore_results = [_restore_file(path, snapshots[path]) for path in paths]
    if not all(restore_results):
        write_debug_log("vlm_config: settings transaction rollback was incomplete")
    return False


def new_connection_id(prefix: str = "custom") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


# --- vlm_profiles.json（利用者が作る／編集するモデルプロファイル） -------------------
# カタログは出荷側の配布物専用で、利用者の手元データとは混ぜない（REQ-13）。
# VLM 能力は一覧で確認した `vlm_capable` を保存し、再起動後にもプロセス内
# カタログへ依存しない。自動複写・由来印は持たない。

# load → 変更 → save を跨いで保持する排他。ライブ一覧取得ワーカーと
# 設定画面（プロファイル編集・削除）が同時に read-modify-write すると、後から
# 古い一覧で保存した側が相手の追加を消す。atomic write だけでは防げない。
_PROFILES_LOCK = threading.RLock()


@contextmanager
def user_profiles_transaction():
    """Hold the profile-file lock across a read-modify-write sequence."""
    with _PROFILES_LOCK:
        yield


def load_user_profiles() -> list[dict]:
    with _PROFILES_LOCK:
        return _load_user_profiles_unlocked()


def _load_user_profiles_unlocked() -> list[dict]:
    name = VLM_PROFILES_PATH.name
    if not VLM_PROFILES_PATH.is_file():
        _clear_problem(name)
        return []
    try:
        with VLM_PROFILES_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        _set_problem(name, f"{type(e).__name__}: {e}")
        return []
    if not isinstance(data, dict):
        _set_problem(name, "top-level JSON is not an object")
        return []
    if not _json_version_ok(data, VLM_PROFILES_VERSION, name=name):
        _set_problem(name, "unsupported version")
        return []
    profs = data.get("profiles")
    if not isinstance(profs, list):
        _set_problem(name, "profiles is not a list")
        return []
    _clear_problem(name)
    return [p for p in profs if isinstance(p, dict) and p.get("profile_id")]


def save_user_profiles(profiles: list[dict]) -> bool:
    with _PROFILES_LOCK:
        return _save_user_profiles_unlocked(profiles)


def _save_user_profiles_unlocked(profiles: list[dict]) -> bool:
    payload = {"version": VLM_PROFILES_VERSION, "profiles": profiles}
    # REQ-4.2: 壊れている原本は上書き前に退避する（退避できなければ保存しない）。
    if not _backup_unreadable(VLM_PROFILES_PATH, expected_version=VLM_PROFILES_VERSION,
                              list_key="profiles"):
        return False
    tmp = VLM_PROFILES_PATH.with_name(f"{VLM_PROFILES_PATH.stem}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, VLM_PROFILES_PATH)
        _clear_problem(VLM_PROFILES_PATH.name)
        return True
    except (OSError, TypeError, ValueError) as e:
        write_debug_log(f"vlm_config: cannot write {VLM_PROFILES_PATH.name}: {e}")
        return False
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _profile_aliases(raw: object) -> list[str]:
    """`aliases` を文字列の並びに正規化する（REQ-D10）。

    手編集 JSON で `"aliases": "gemma-4-31b"` のように文字列が入ると、素の反復では
    1文字ずつ alias として登録され、`resolve_alias()` が短い入力に誤一致しうる。
    文字列は単一の alias として扱い、リスト／タプル以外の型は無視する。
    """
    if isinstance(raw, str):
        stripped = raw.strip()
        return [stripped] if stripped else []
    if not isinstance(raw, (list, tuple)):
        return []
    return [str(a) for a in raw if str(a).strip()]


def _profile_from_dict(d: dict) -> VlmModelProfile | None:
    pid = str(d.get("profile_id", "")).strip()
    if not pid:
        return None
    bindings: dict[str, ModelBinding] = {}
    raw_bindings = d.get("bindings")
    if not isinstance(raw_bindings, dict):
        return None
    for prov, b in raw_bindings.items():
        if not isinstance(b, dict):
            continue
        mid = str(b.get("model_id", "")).strip()
        if not mid:
            continue
        bindings[prov] = ModelBinding(
            provider_id=prov, model_id=mid,
            # The immediately preceding format had already catalog-validated
            # these bindings but did not persist the capability bit.
            # Missing means the legacy catalog-validated format. Other values
            # must be a literal JSON true; strings such as "false" are rejected.
            vlm_capable=b.get("vlm_capable", True) is True,
        )
    if not bindings:
        return None
    status = str(d.get("status", "active") or "active")
    if status not in {"active", "deprecated", "archived"}:
        status = "active"
    return VlmModelProfile(
        profile_id=pid,
        display_name=str(d.get("display_name", pid)),
        canonical_model_id=str(d.get("canonical_model_id", pid)),
        family=str(d.get("family", "")),
        base_model=str(d.get("base_model", d.get("canonical_model_id", pid))),
        quantization="unknown",
        aliases=tuple(_profile_aliases(d.get("aliases"))),
        bindings=bindings,
        status=status,
        successor_profile_id=str(d.get("successor_profile_id", "") or ""),
    )


def user_profile_objects() -> list[VlmModelProfile]:
    return [p for p in (_profile_from_dict(d) for d in load_user_profiles()) if p is not None]


def all_profiles() -> list[VlmModelProfile]:
    """出荷プロファイル ＋ 利用者プロファイル（同じ profile_id なら利用者側で上書き）。

    同梱カタログと利用者プロファイルを合成する。同一 profile_id は利用者側が
    置き換えるが、並び順は初出位置を維持する（辞書の挙動に合わせる）。
    """
    shipped = default_registry().all_profiles()
    users = user_profile_objects()
    umap = {p.profile_id: p for p in users}
    out = [umap.get(p.profile_id, p) for p in shipped]
    seen = {p.profile_id for p in shipped}
    out.extend(p for p in users if p.profile_id not in seen)
    return out


def is_user_profile(profile_id: str) -> bool:
    return any(d.get("profile_id") == profile_id for d in load_user_profiles())


def profile_to_user_dict(profile: VlmModelProfile) -> dict:
    """VlmModelProfile を利用者プロファイル形式（version 1）の dict へ。"""
    payload: dict = {
        "profile_id": profile.profile_id,
        "display_name": profile.display_name,
        "canonical_model_id": profile.canonical_model_id,
        "bindings": {
            provider_id: {"model_id": binding.model_id,
                          "vlm_capable": bool(binding.vlm_capable)}
            for provider_id, binding in profile.bindings.items()
        },
    }
    if profile.family:
        payload["family"] = profile.family
    if profile.base_model:
        payload["base_model"] = profile.base_model
    if profile.aliases:
        payload["aliases"] = list(profile.aliases)
    if profile.status and profile.status != "active":
        payload["status"] = profile.status
    if profile.successor_profile_id:
        payload["successor_profile_id"] = profile.successor_profile_id
    return payload


def _live_profile_for(provider_id: str, live: vlm_models.LiveModel) -> VlmModelProfile:
    """Build the selectable profile for one live model.

    First prefer any profile with an exact provider/model binding (across the whole
    catalog). Only if none exists, match canonical id/aliases. The live capability is
    applied to the runtime copy; bundled/user files are never mutated.
    """
    model_low = live.model_id.strip().lower()
    base_low = strip_provider_prefix(live.model_id).lower()
    profiles = all_profiles()
    for profile in profiles:
        binding = profile.bindings.get(provider_id)
        if binding is not None and binding.model_id.strip().lower() == model_low:
            bindings = dict(profile.bindings)
            bindings[provider_id] = ModelBinding(provider_id, live.model_id, True)
            return dataclasses.replace(profile, bindings=bindings)
    for profile in profiles:
        names = {profile.canonical_model_id.lower(),
                 *(alias.strip().lower() for alias in profile.aliases if alias.strip())}
        if base_low and base_low in names:
            bindings = dict(profile.bindings)
            bindings[provider_id] = ModelBinding(provider_id, live.model_id, True)
            return dataclasses.replace(profile, bindings=bindings)
    display = vlm_models.live_model_display_name(provider_id, live.model_id)
    slug = "".join(ch if ch.isalnum() else "-" for ch in model_low).strip("-")[:48]
    digest = hashlib.sha256(f"{provider_id}:{model_low}".encode("utf-8")).hexdigest()[:6]
    return VlmModelProfile(
        profile_id=f"live-{provider_id}-{slug or 'model'}-{digest}",
        display_name=display,
        canonical_model_id=strip_provider_prefix(live.model_id) or live.model_id,
        base_model=strip_provider_prefix(live.model_id) or live.model_id,
        bindings={provider_id: ModelBinding(provider_id, live.model_id, True)},
    )


def _selected_live_profile(vlm_settings) -> VlmModelProfile | None:
    """Build the saved provider/model selection when no catalog profile can."""
    provider = str(getattr(vlm_settings, "selected_provider_id", "") or "").strip().lower()
    model_id = str(getattr(vlm_settings, "selected_model_id", "") or "").strip()
    if not provider or not model_id:
        return None
    return _live_profile_for(provider, vlm_models.LiveModel(model_id))


def available_profiles(vlm_settings) -> list[VlmModelProfile]:
    """Profiles selectable from the live model lists.

    With no live list loaded yet, the bundled catalog bootstraps the picker. Once a
    provider list is loaded, catalog profiles whose bindings are absent are hidden;
    the saved selection stays visible so it can be shown as unlisted.
    """
    base = all_profiles()
    if not vlm_models.any_live_models_loaded():
        saved = _selected_live_profile(vlm_settings)
        if saved is not None and not any(p.profile_id == saved.profile_id for p in base):
            return [*base, saved]
        return base
    raw_selected = str(getattr(vlm_settings, "model_profile_id", "") or "").strip()
    selected_profile = (VlmModelRegistry(base).resolve_alias(raw_selected)
                        if raw_selected else None)
    saved_live = _selected_live_profile(vlm_settings)
    if selected_profile is None and saved_live is not None:
        selected_profile = saved_live
    selected = selected_profile.profile_id if selected_profile is not None else raw_selected
    out: list[VlmModelProfile] = []
    positions: dict[str, int] = {}

    def add_or_merge(profile: VlmModelProfile) -> None:
        existing_index = positions.get(profile.profile_id)
        if existing_index is None:
            positions[profile.profile_id] = len(out)
            out.append(profile)
            return
        # A profile may have live bindings on several providers. Merge the runtime
        # bindings instead of dropping the later provider.
        existing = out[existing_index]
        bindings = dict(existing.bindings)
        bindings.update(profile.bindings)
        out[existing_index] = dataclasses.replace(existing, bindings=bindings)

    for profile in base:
        state = vlm_models.profile_live_state(profile)
        if profile.profile_id == selected or state is True:
            add_or_merge(profile)
    for provider_id in vlm_models.live_loaded_providers():
        for live in vlm_models.live_models(provider_id):
            add_or_merge(_live_profile_for(provider_id, live))
    if saved_live is not None:
        add_or_merge(saved_live)
    return out


def new_profile_id(display_name: str = "") -> str:
    base = "".join(c if c.isalnum() else "-" for c in display_name.lower()).strip("-")
    return f"user-{base[:24] or 'profile'}-{uuid.uuid4().hex[:6]}"


# --- 未登録 ID からの下書き（REQ-19/REQ-20/REQ-21/REQ-22） --------------------------
# 出荷カタログへの収録を待たずに新モデルへ追随する経路。下書きは利用者が
# プロファイルエディタで保存して初めて利用者プロファイルになる（自動登録しない）。


def strip_provider_prefix(model_id: str) -> str:
    """プロバイダー接頭辞と修飾子を外した「素の ID」候補を返す（REQ-20）。

    例: ``google/gemma-4-31b-it`` → ``gemma-4-31b-it``、
    ``@cf/google/gemma-4-26b-a4b-it`` → ``gemma-4-26b-a4b-it``、
    ``openai/gpt-5.6-sol:free`` → ``gpt-5.6-sol``。
    """
    raw = str(model_id or "").strip()
    if not raw:
        return ""
    # 修飾子（:free / :batch 等）はモデル名ではない。
    raw = raw.split(":", 1)[0].strip()
    while raw.lower().startswith("@cf/"):
        raw = raw[len("@cf/"):]
    if "/" in raw:
        raw = raw.rsplit("/", 1)[1]
    return raw.strip()


def _strict_same_model(canonical: str, candidate: str) -> bool:
    """下書き専用の厳格照合（既存 match_model_id は流用しない。REQ-20）。

    サイズを表す数値トークンの完全一致を要求し、かつ有意トークン集合も一致する
    場合だけ同一とみなす。迷うもの（部分一致・別サイズ・日付付き表記の揺れ）は
    束ねない。束ねの誤りは切替設定オンのとき誤ったモデルを呼びうるため。
    """
    a = _sig_tokens(canonical)
    b = _sig_tokens(candidate)
    if not a or not b:
        return False
    if _numeric_tokens(a) != _numeric_tokens(b):
        return False
    return a == b


def draft_profile_from_model_id(model_id: str, provider_id: str,
                                catalogs: dict[str, list[str]] | None = None
                                ) -> dict:
    """利用者が選んだ ID からプロファイル下書き（利用者プロファイル形式）を作る。

    `catalogs` は「プロバイダー ID → 取得済み VLM ID 一覧」。他プロバイダーに
    厳格照合で一意に一致する ID があれば binding 候補として束ねる。曖昧（複数一致）
    なら束ねない。保存はプロファイルエディタ側の利用者操作（REQ-21）。
    """
    selected = str(model_id or "").strip()
    provider = str(provider_id or "").strip()
    canonical = strip_provider_prefix(selected) or selected
    bindings: dict[str, dict] = {}
    if provider and selected:
        bindings[provider] = {"model_id": selected, "vlm_capable": True}
    for other_provider, ids in (catalogs or {}).items():
        other = str(other_provider or "").strip()
        if not other or other == provider:
            continue
        matches = []
        for candidate in ids or ():
            base = strip_provider_prefix(str(candidate))
            if base and _strict_same_model(canonical, base):
                matches.append(str(candidate))
        # 迷うものは束ねない: 一意に決まったときだけ binding にする。
        if len(matches) == 1:
            bindings[other] = {"model_id": matches[0], "vlm_capable": True}
    return {
        "profile_id": new_profile_id(canonical),
        "display_name": canonical,
        "canonical_model_id": canonical,
        "bindings": bindings,
        "quantization": "unknown",
    }


# --- 実行時オブジェクトの組み立て -------------------------------------------------

def build_connection_map(vlm_settings, model_profile=None) -> dict[str, VlmConnection]:
    """内蔵接続 + vlm_connections.json のカスタム接続を connection_id 辞書で返す。

    `model_profile` を渡すと、内蔵接続の `model_id` をそのプロファイルの binding から埋める
    （`[Vlm] model_id_overrides` の `<profile>:<provider>=<id>` が最優先）。その provider に
    binding が無ければ「このモデルを提供しない経路」として無効化する。None のときは
    テンプレートの既定 model_id をそのまま使う（旧挙動）。APIキーは vlm_secrets が別途
    secret_ref から解決するのでここでは埋めない。
    """
    cf_account = (str(getattr(vlm_settings, "cloudflare_account_id", "") or "").strip()
                  or os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip())
    anthropic_workspace = (
        str(getattr(vlm_settings, "anthropic_workspace_id", "") or "").strip()
        or os.environ.get("ANTHROPIC_WORKSPACE_ID", "").strip())
    overrides = vlm_settings.model_id_override_map() if hasattr(vlm_settings, "model_id_override_map") else {}
    profile_id = getattr(model_profile, "profile_id", "") or getattr(vlm_settings, "model_profile_id", "")
    result: dict[str, VlmConnection] = {}
    for conn in default_builtin_connections():
        binding = model_profile.binding_for(conn.provider_id) if model_profile is not None else None
        override = overrides.get(f"{profile_id}:{conn.provider_id}")
        # 内蔵VLM経路では、保存済みの古い／手入力の非VLM IDを実行に使わない。
        # 既知の不適合IDや選択プロファイルと別モデルのIDは、bindingの安全な既定値へ
        # 戻す。設定文字列自体はここでは書き換えず、設定画面で利用者が置き換えられる
        # ようにする。
        if override and is_vlm_model_id(model_profile, conn.provider_id, override):
            conn.model_id = override
        elif binding is not None and is_vlm_model_id(model_profile, conn.provider_id,
                                                     binding.model_id):
            conn.model_id = binding.model_id or conn.model_id
        elif binding is not None:
            # User-defined profiles can contain stale or text-only IDs. Do not let a
            # profile binding bypass the same VLM-only guard used for manual overrides.
            conn.enabled = False
        elif model_profile is not None:
            # 選択プロファイルはこの provider を経路に持たない。
            conn.enabled = False
        if not conn.model_id:
            conn.enabled = False
        if conn.enabled and not vlm_models.is_live_model(conn.provider_id, conn.model_id):
            # A live list is authoritative once it has been loaded: a catalog or
            # template model that the provider no longer lists cannot be used.
            conn.enabled = False

        # Cloudflare はアカウント ID を URL に埋める。未設定なら無効化しておく
        # （build_request で `{account_id}` のままリクエストしても必ず失敗するため）。
        if "{account_id}" in conn.base_url:
            if cf_account:
                conn.base_url = conn.base_url.replace("{account_id}", cf_account)
            else:
                conn.enabled = False
        if conn.provider_id == "anthropic" and anthropic_workspace:
            conn.request_headers["anthropic-workspace-id"] = anthropic_workspace
        result[conn.connection_id] = conn
    # REQ-G9: カスタム接続が内蔵接続の id を上書きすると、細工した
    # vlm_connections.json が本物の API キーを任意ホストへ送れてしまう。
    # id 衝突は無効化（内蔵を優先）し、カスタム同士の衝突も後勝ちで黙って
    # 上書きせず debug log に残す。
    builtin_ids = {conn.connection_id for conn in default_builtin_connections()}
    custom_ids: set[str] = set()
    for raw in load_custom_connections():
        try:
            conn = VlmConnection.from_mapping(raw)
        except (KeyError, ValueError) as e:
            write_debug_log(f"vlm_config: skip malformed custom connection: {e}")
            continue
        if conn.connection_id in builtin_ids:
            write_debug_log(
                f"vlm_config: ignore custom connection id {conn.connection_id!r}: "
                "conflicts with a built-in connection")
            continue
        if conn.connection_id in custom_ids:
            write_debug_log(
                f"vlm_config: ignore duplicate custom connection id {conn.connection_id!r}: "
                "the first definition wins")
            continue
        custom_ids.add(conn.connection_id)
        result[conn.connection_id] = conn
    return result


def build_generation_profile(vlm_settings) -> GenerationProfile:
    """AppSettings.vlm の生成関連フィールドから GenerationProfile を作る。"""
    return GenerationProfile.from_mapping({
        "profile_id": vlm_settings.generation_profile_id,
        "language": vlm_settings.language,
        "detail_level": vlm_settings.detail_level,
        "sentence_mode": vlm_settings.sentence_mode,
        "character_name_mode": vlm_settings.character_name_mode,
        "markdown": vlm_settings.markdown,
        "prompt_mode": getattr(vlm_settings, "prompt_mode", "standard"),
        "max_output_tokens": vlm_settings.max_output_tokens,
        "image_max_long_edge": vlm_settings.image_max_long_edge,
        "custom_system_prompt": getattr(vlm_settings, "custom_system_prompt", ""),
        "temperature": getattr(vlm_settings, "temperature", None),
        "top_p": getattr(vlm_settings, "top_p", None),
        "image_format": getattr(vlm_settings, "image_format", "auto"),
        "image_jpeg_quality": getattr(vlm_settings, "image_jpeg_quality", 90),
    })


def build_router_policy(vlm_settings) -> RouterPolicy:
    return RouterPolicy(
        execution_mode=parse_execution_mode(vlm_settings.execution_mode),
        selected_connection_id=(vlm_settings.selected_connection_id or None),
        # REQ-23: 別プロバイダーへの切替は利用者が明示的に有効化したときだけ。
        allow_provider_fallback=bool(
            getattr(vlm_settings, "provider_fallback", False)),
    )


def default_model_profile(profiles: list[VlmModelProfile] | None = None
                          ) -> VlmModelProfile | None:
    """REQ-18: 合成後レジストリの並び順で最初の「選べる」プロファイル。

    `active` かつ `vlm_capable` が真の binding を1つ以上持つもの。無ければ None
    （「未選択」状態）。
    """
    candidates = profiles if profiles is not None else all_profiles()
    if vlm_models.any_live_models_loaded():
        # Use the order in which the live APIs returned models, not bundled-catalog
        # order or alphabetical provider order.
        for provider_id, model_id in vlm_models.live_model_order():
            low = model_id.strip().lower()
            for profile in candidates:
                binding = profile.bindings.get(provider_id)
                if (binding is not None
                        and binding.model_id.strip().lower() == low
                        and profile.has_capable_binding()):
                    return profile
    for profile in candidates:
        if (profile.has_capable_binding()
                and vlm_models.profile_live_state(profile) is not False):
            return profile
    return None


def resolve_model_profile(vlm_settings):
    """選択中プロファイルを合成結果から解決する（REQ-18 の既定解決を含む）。

    - profile_id 完全一致
    - 正規 ID / alias / binding の実 ID での照合（現行の resolve_alias 互換）
    - どれも無ければ既定プロファイル、それも無ければ None（未選択）
    """
    profiles = available_profiles(vlm_settings)
    by_id = {p.profile_id: p for p in profiles}
    wanted = str(getattr(vlm_settings, "model_profile_id", "") or "").strip()
    profile = by_id.get(wanted) if wanted else None
    if profile is None and wanted:
        profile = VlmModelRegistry(profiles).resolve_alias(wanted)
    if profile is None and wanted:
        # A live-only selection may be unavailable until the provider list is
        # fetched. Reconstruct it from the saved provider/model id so a restart
        # does not lose the choice; if neither side resolves, stay unavailable
        # instead of substituting another model.
        saved_live = _selected_live_profile(vlm_settings)
        if saved_live is not None:
            return saved_live
        return None
    if profile is None:
        profile = default_model_profile(profiles)
    return profile


def _binding_token(profile_id: str, provider_id: str) -> str:
    return f"{profile_id}:{provider_id}"


def set_model_id_override(vlm_settings, provider_id: str, model_id: str,
                          *, profile_id: str | None = None) -> None:
    """内蔵経路のモデル ID を上書きする。空文字なら上書きを解除。

    上書きを消したときは、その経路の「ライブ一覧で画像対応を確認した」記録も
    落とす。呼び出し側で `save_config(settings)` を実行して永続化すること。
    """
    key = f"{profile_id or vlm_settings.model_profile_id}:{provider_id}"
    m = vlm_settings.model_id_override_map()
    # REQ-G3: 手入力の保存経路でも `models/` 接頭辞を落として保存する
    # （実行経路と同じ共有の正規化）。
    model_id = normalize_model_id(model_id)
    previous = (m.get(key) or "").strip()
    if model_id:
        m[key] = model_id
    else:
        m.pop(key, None)
    vlm_settings.model_id_overrides = ",".join(f"{k}={v}" for k, v in sorted(m.items()))
    if previous != model_id and not model_id:
        # override 自体が消えたら、その能力記録も残さない。
        mark_override_vlm_capable(vlm_settings, provider_id, "", profile_id=profile_id)


def vlm_capable_override_map(vlm_settings) -> dict[str, str]:
    """`<profile>:<provider>` → 能力確認済みのモデルID。"""
    raw = str(getattr(vlm_settings, "vlm_capable_overrides", "") or "")
    out: dict[str, str] = {}
    for token in raw.split(","):
        key, _, value = token.strip().partition("=")
        if key.strip() and value.strip():
            out[key.strip()] = value.strip()
    return out


def mark_override_vlm_capable(vlm_settings, provider_id: str, model_id: str, *,
                              profile_id: str | None = None) -> None:
    """ライブのモデル一覧で画像入力対応を確認できた override を記録する。

    空の model_id を渡すと記録を消す。呼び出し側で `save_config(settings)` を
    実行して永続化すること。
    """
    if not provider_id:
        return
    key = _binding_token(profile_id or vlm_settings.model_profile_id, provider_id)
    current = vlm_capable_override_map(vlm_settings)
    model_id = (model_id or "").strip()
    if model_id:
        current[key] = model_id
    else:
        current.pop(key, None)
    vlm_settings.vlm_capable_overrides = ",".join(
        f"{k}={v}" for k, v in sorted(current.items()))


def restore_discovered_vlm_ids(vlm_settings) -> int:
    """保存済みの「能力確認済み override」を vlm_models のプロセス内登録へ戻す。

    起動時に1度呼ぶ。これを通すことで、`is_vlm_model_id()` が再起動後も同じ判定に
    なり、`build_connection_map()` と `_override_only_bindings()` の両方が同じ
    override を受け入れる（片方だけ直すと、経路が有効なのに binding が無い、の
    ような食い違いになる）。戻した件数を返す。
    """
    restored = 0
    per_provider: dict[str, list[str]] = {}
    for key, model_id in vlm_capable_override_map(vlm_settings).items():
        _, _, provider_id = key.partition(":")
        if provider_id and model_id:
            per_provider.setdefault(provider_id, []).append(model_id)
    for provider_id, model_ids in per_provider.items():
        register_discovered_vlm_ids(provider_id, model_ids)
        restored += len(model_ids)
    if restored:
        write_debug_log(
            f"vlm_config: restored {restored} VLM-capable override id(s) from config")
    return restored


def _override_only_bindings(vlm_settings, model_profile) -> dict:
    """binding が無い provider に対する、検証済み手動 override の実行時 binding。

    設定画面では、プロファイルに binding が無い経路でも「モデル一覧を取得」で
    実在する VLM の ID を選んで保存すれば、実行対象チェックを押せる
    （vlm_settings_dialog._rebuild_routes の has_override）。ところが実行側は
    プロファイルの binding しか見ないため、チェックして保存できるのに一度も
    試行されず、候補の除外理由にも出てこない——という無言の不一致になっていた
    （260922 PR#27 レビュー指摘）。ここで override を binding へ昇格させて、
    UI で押せる状態と実行できる状態を一致させる。

    REQ-24: 同一性判定の撤去に合わせ、合成した override binding は
    `vlm_capable=True` とする（利用者がライブの実在 VLM 一覧から能動的に選んだ
    ID なので、画像入力＋テキスト出力は確認済みとして扱う）。合成そのものは
    設定画面で押せる状態と実行できる状態を一致させるための部品なので残す。
    """
    if model_profile is None:
        return {}
    overrides = (vlm_settings.model_id_override_map()
                 if hasattr(vlm_settings, "model_id_override_map") else {})
    if not overrides:
        return {}
    out: dict[str, ModelBinding] = {}
    for provider_id in KNOWN_BUILTIN_PROVIDERS:
        if model_profile.binding_for(provider_id) is not None:
            continue
        model_id = str(overrides.get(
            _binding_token(model_profile.profile_id, provider_id), "") or "").strip()
        if not model_id or not is_vlm_model_id(model_profile, provider_id, model_id):
            continue
        out[provider_id] = ModelBinding(provider_id=provider_id, model_id=model_id,
                                        vlm_capable=True)
    return out


def profile_with_override_bindings(vlm_settings, model_profile):
    """検証済み override を binding として合成したプロファイルを返す。

    経路の順序決定（ordered_builtin_provider_ids）と実行時の候補選定
    （VlmCaptionWorker._build_runtime）の両方がこれを通す。設定画面の
    「binding が無い経路」表示自体は resolve_model_profile の素のプロファイルを
    使い続ける（灰色表示と「同一モデル保証は無い」ツールチップを残すため）。
    """
    if model_profile is None:
        return model_profile
    extra = _override_only_bindings(vlm_settings, model_profile)
    if not extra:
        return model_profile
    return dataclasses.replace(model_profile,
                               bindings={**model_profile.bindings, **extra})


KNOWN_BUILTIN_PROVIDERS = (
    "gemini", "nvidia", "openrouter", "cloudflare", "groq",
    "huggingface", "vercel", "openai", "anthropic", "xai",
    # "ovhcloud",  # 日本居住者環境で実機検証できるまで無効
)


def ordered_builtin_provider_ids(vlm_settings, model_profile=None) -> list[str]:
    """config の connection_order を「順序 かつ 有効集合」として解釈する。

    設定ダイアログのフォールバック経路リストでチェックを外した provider は
    connection_order から除かれるので足し戻さない（「無効化」を尊重）。ただし
    選択プロファイルと設定済み順に共通する provider が1つもない場合だけ、
    プロファイルの binding 順へ切り替える。これにより OpenAI / Claude のように
    既定の無料候補リストに含まれないプロファイルも、選択直後から実行可能になる。
    共通する provider がある場合は、利用者が外した経路を足し戻さない。
    ただし、このプロファイルに binding が一切無い provider は、たとえ
    connection_order に残っていても除外する（例: connection_order=[openai,vercel]
    のままGemmaプロファイルへ切り替えると、vercelはbindingがあり重なりが
    あるためconnection_order全体を残す判定になるが、openai自体はこの
    プロファイルにbindingが無いのでチェック済み扱いにしてはいけない。
    実機で「切り替えたら関係ない接続がチェック済み・グレーアウトのまま残る」
    という不具合として確認された）。
    プロファイルがない／bindingもないときだけ既定のGemini → OpenRouter → Cloudflare
    へ戻す（NVIDIA/Groqは実機検証で無料枠が実用に耐えないと確認できたため、
    DEFAULT_VLM_CONNECTION_ORDER と同様にここでも既定候補から外している）。
    """
    known = set(KNOWN_BUILTIN_PROVIDERS)
    seen: set[str] = set()
    out: list[str] = []
    for p in vlm_settings.order_list():
        if p in known and p not in seen:
            seen.add(p)
            out.append(p)
    if model_profile is not None:
        # 検証済み override を binding 扱いに含める。含めないと、設定画面で
        # チェックできた override 経路がここで落ち、保存→再開で勝手にチェックが
        # 外れ、実行時も候補にすら入らない。
        model_profile = profile_with_override_bindings(vlm_settings, model_profile)
        profile_order = [pid for pid in model_profile.bindings if pid in known]
        if profile_order:
            if not any(pid in profile_order for pid in out):
                return profile_order
            out = [pid for pid in out if pid in profile_order]
    return out or ["gemini", "openrouter", "cloudflare"]
