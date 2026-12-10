"""AppSettings と vlm_connections.json から VLM 実行時オブジェクトを組み立てる橋渡し。

app_settings.py（既存設定の器）と vlm_* 群（機能本体）を疎結合に保つため、両者を知る
のはこのモジュールだけにする。260901_VLM_spec.md 16章 / design.md 5章・11章。
"""
from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import vlm_models
from constants import WRITABLE_BASE_DIR as BASE_DIR
from utils import write_debug_log
from vlm_connections import (
    VlmConnection,
    default_builtin_connections,
    normalize_model_id,
)
from vlm_model_equivalents import LEGACY_PROFILE_BINDINGS, equivalent_models
from vlm_models import (
    ModelBinding,
    VlmModelProfile,
    is_vlm_model_id,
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
    if "version" in data:
        version = data.get("version")
        if isinstance(version, bool):
            return False
        try:
            if int(version) != expected_version:
                return False
        except (TypeError, ValueError):
            return False
    entries = data.get(list_key)
    if not isinstance(entries, list):
        return False
    if list_key == "connections" and entries:
        return any(isinstance(entry, dict) and entry.get("connection_id")
                   for entry in entries)
    return True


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
    valid = [c for c in conns if isinstance(c, dict) and c.get("connection_id")]
    if conns and not valid:
        _set_problem(name, "connections has no usable entries")
        return []
    _clear_problem(name)
    return valid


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
    except (OSError, TypeError, ValueError, UnicodeEncodeError) as e:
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


SEED_CUSTOM_CONNECTION_ID = "custom-local-test"
SEED_CUSTOM_CONNECTION = {
    "connection_id": SEED_CUSTOM_CONNECTION_ID,
    "display_name": "local test",
    "kind": "custom_local",
    "protocol": "openai_chat_completions",
    "base_url": "http://127.0.0.1:8080/v1",
    "model_id": "",
    "enabled": True,
    "auth": {"type": "none"},
}


def _seed_marker_path() -> Path:
    return VLM_CONNECTIONS_PATH.with_name(VLM_CONNECTIONS_PATH.name + ".seeded")


def _write_seed_marker() -> bool:
    path = _seed_marker_path()
    tmp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write("1\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        return True
    except OSError:
        return False
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def ensure_seed_custom_connection(vlm_settings) -> bool:
    """Insert the one-time example custom connection (REQ-C1/C2).

    Returns True when the settings flag changed or the connection file was written,
    so the caller can persist config.ini. If any custom connection already exists,
    only the marker is set; nothing is injected.
    """
    if bool(getattr(vlm_settings, "custom_connections_seeded", False)):
        return False
    if _seed_marker_path().is_file():
        vlm_settings.custom_connections_seeded = True
        return True
    existed = VLM_CONNECTIONS_PATH.exists()
    try:
        snapshot = (existed, VLM_CONNECTIONS_PATH.read_bytes() if existed else b"")
    except OSError:
        snapshot = (existed, b"")
    existing = load_custom_connections()
    # Do not overwrite a file that failed to parse; the user may still repair it.
    if VLM_CONNECTIONS_PATH.name in load_problems():
        return False
    if existing:
        vlm_settings.custom_connections_seeded = True
        _write_seed_marker()
        return True
    if save_custom_connections([dict(SEED_CUSTOM_CONNECTION)]):
        if not _write_seed_marker():
            _restore_file(VLM_CONNECTIONS_PATH, snapshot)
            return False
        vlm_settings.custom_connections_seeded = True
        return True
    return False


def new_connection_id(prefix: str = "custom") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def strip_provider_prefix(model_id: str) -> str:
    """Drop provider prefixes/modifiers, returning the model's bare id."""
    raw = str(model_id or "").strip()
    if not raw:
        return ""
    raw = raw.split(":", 1)[0].strip()
    while raw.lower().startswith("@cf/"):
        raw = raw[len("@cf/"):]
    if "/" in raw:
        raw = raw.rsplit("/", 1)[1]
    return raw.strip()


def _builtin_connection_provider(connection_id: str) -> str:
    """Return the provider id for a built-in connection id (or "")."""
    raw = str(connection_id or "").strip()
    for conn in default_builtin_connections():
        if conn.connection_id == raw:
            return conn.provider_id
    return ""


def _builtin_connection_id(provider_id: str) -> str:
    raw = str(provider_id or "").strip().lower()
    for conn in default_builtin_connections():
        if conn.provider_id == raw:
            return conn.connection_id
    return ""


def _connection_order(vlm_settings) -> list[str]:
    raw = str(getattr(vlm_settings, "connection_order", "") or "")
    order = [p.strip() for p in raw.split(",") if p.strip()]
    return order or [c.provider_id for c in default_builtin_connections()]


def _profile_from_selection(connection_id: str, model_id: str,
                            vlm_settings) -> VlmModelProfile | None:
    """Build the internal route descriptor for connection + model id (REQ-4/11)."""
    provider = _builtin_connection_provider(connection_id)
    model_id = str(model_id or "").strip()
    if not provider or not model_id:
        return None
    bindings: dict[str, ModelBinding] = {
        provider: ModelBinding(provider, model_id, True),
    }
    # REQ-11: use the frozen equivalence table when the selected model has a row.
    # Otherwise only the exact same model-id string is a fallback candidate.
    equivalents = equivalent_models(provider, model_id)
    for other_provider in _connection_order(vlm_settings):
        if other_provider == provider:
            continue
        # REQ-11: fallback is the equivalence-table id, or the exact same model-id
        # string. A model explicitly chosen for another route is used only when that
        # route itself is selected as primary.
        if equivalents:
            candidate = equivalents.get(other_provider)
        else:
            candidate = model_id
        if not candidate:
            continue
        live_ids = [str(getattr(m, "model_id", m)).strip()
                    for m in vlm_models.live_models(other_provider)]
        if equivalents:
            listed = any(vlm_models._live_model_key(value)
                         == vlm_models._live_model_key(candidate)
                         for value in live_ids)
        else:
            # Without an equivalence row only the exact id is a fallback.
            listed = candidate in live_ids
        # An unfetched provider is unknown, not absent (H-1): keep the mapped id
        # as a runtime candidate. If its list is loaded and lacks the id, exclude it.
        if listed or not vlm_models.live_models_loaded(other_provider):
            bindings[other_provider] = ModelBinding(other_provider, candidate, True)
    display = vlm_models.live_model_display_name(provider, model_id)
    return VlmModelProfile(
        profile_id=f"selected:{connection_id}:{model_id}",
        display_name=display,
        canonical_model_id=strip_provider_prefix(model_id) or model_id,
        base_model=strip_provider_prefix(model_id) or model_id,
        bindings=bindings,
    )


def _legacy_selection(vlm_settings) -> tuple[str, str] | None:
    """REQ-8: convert an old model_profile_id using the current live lists.

    The frozen binding rows are authoritative. If the old id has no row, start
    unselected rather than guessing from a prefix/suffix match.
    """
    old = str(getattr(vlm_settings, "model_profile_id", "") or "").strip()
    if not old:
        return None
    # REQ-8: use the old profile's binding row for the first connection in the
    # saved order. The frozen table is migration data only, never a picker source.
    legacy_bindings = dict(LEGACY_PROFILE_BINDINGS.get(old, ()))
    for provider in _connection_order(vlm_settings):
        conn_id = _builtin_connection_id(provider)
        if conn_id and provider in legacy_bindings:
            return conn_id, legacy_bindings[provider]
    return None


def route_model_map(vlm_settings) -> dict[str, str]:
    """Return the per-route selected model ids (connection id -> model id)."""
    raw = str(getattr(vlm_settings, "route_models", "") or "").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k).strip(): v.strip() for k, v in data.items()
            if str(k).strip() and isinstance(v, str) and v.strip()}


def set_route_model(vlm_settings, connection_id: str, model_id: str) -> None:
    """Persist one route row's model id; an empty model id removes the row."""
    cid = str(connection_id or "").strip()
    if not cid:
        return
    rows = route_model_map(vlm_settings)
    mid = str(model_id or "").strip()
    if mid:
        rows[cid] = mid
    else:
        rows.pop(cid, None)
    vlm_settings.route_models = json.dumps(rows, ensure_ascii=False, sort_keys=True)


def _override_is_vlm_candidate(provider_id: str, model_id: str) -> bool:
    """Conservative capability check for a legacy override."""
    if vlm_models.is_known_non_vision_model(provider_id, model_id):
        return False
    capable, _source = vlm_models.classify_model_capability(provider_id, model_id)
    return capable is not False


def migrate_legacy_model_overrides(vlm_settings) -> bool:
    """Move old `<profile>:<provider>` override entries into route model choices.

    Entries whose profile id is the saved legacy profile and whose provider maps to
    a built-in connection are moved if the id is not known to be text-only. Entries
    that cannot be moved are left in the legacy settings. The legacy profile id is
    cleared only when every legacy entry was migrated; otherwise the frozen binding
    fallback remains available.
    """
    old_profile = str(getattr(vlm_settings, "model_profile_id", "") or "").strip()
    if not old_profile:
        return False
    legacy_selection = _legacy_selection(vlm_settings)
    overrides = (vlm_settings.model_id_override_map()
                 if hasattr(vlm_settings, "model_id_override_map") else {})
    migrated: list[str] = []
    unmigrated = 0
    for key, model_id in list(overrides.items()):
        pid, separator, provider = key.rpartition(":")
        if not separator or pid != old_profile:
            continue
        connection_id = _builtin_connection_id(provider)
        if (connection_id and model_id.strip()
                and _override_is_vlm_candidate(provider, model_id)):
            set_route_model(vlm_settings, connection_id, model_id)
            migrated.append(key)
        else:
            unmigrated += 1
    if not migrated:
        return False
    for key in migrated:
        overrides.pop(key, None)
    vlm_settings.model_id_overrides = ",".join(
        f"{k}={v}" for k, v in sorted(overrides.items()))
    if not str(getattr(vlm_settings, "model_connection_id", "") or "").strip():
        rows = route_model_map(vlm_settings)
        enabled_order = [p.strip() for p in
                         str(getattr(vlm_settings, "connection_order", "") or "").split(",")
                         if p.strip()]
        # The old profile's frozen binding is the intended primary; only use a
        # migrated secondary override when no legacy binding can be restored.
        if legacy_selection is not None:
            connection_id, model_id = legacy_selection
            vlm_settings.model_connection_id = connection_id
            vlm_settings.selected_provider_id = _builtin_connection_provider(connection_id)
            vlm_settings.selected_model_id = rows.get(connection_id, model_id)
        else:
            for provider in enabled_order:
                cid = _builtin_connection_id(provider)
                if cid and cid in rows:
                    vlm_settings.model_connection_id = cid
                    vlm_settings.selected_provider_id = provider
                    vlm_settings.selected_model_id = rows[cid]
                    break
    if (not unmigrated
            and str(getattr(vlm_settings, "model_connection_id", "") or "").strip()):
        vlm_settings.model_profile_id = ""
    return True


def has_saved_model_selection(vlm_settings) -> bool:
    """Whether any explicit/legacy selection was saved (not just a default)."""
    return bool(
        str(getattr(vlm_settings, "model_connection_id", "") or "").strip()
        or str(getattr(vlm_settings, "selected_model_id", "") or "").strip()
        or str(getattr(vlm_settings, "selected_provider_id", "") or "").strip()
        or str(getattr(vlm_settings, "model_profile_id", "") or "").strip()
        or (bool(route_model_map(vlm_settings))
            and bool(str(getattr(vlm_settings, "connection_order", "") or "").strip())))


def selection_for_settings(vlm_settings) -> tuple[str, str] | None:
    """Resolve the saved connection + model id (REQ-4/6/8).

    Priority: explicit connection/model, previous provider/model fields (migration),
    old profile id (live-list match), then the first VLM-capable model in the first
    connection's live list. No hard-coded model id default exists.
    """
    # An explicitly empty connection order means the user saved every route as
    # disabled. Do not fall back to a live model in that state.
    raw_order = str(getattr(vlm_settings, "connection_order", "") or "").strip()
    if not raw_order:
        return None
    conn_id = str(getattr(vlm_settings, "model_connection_id", "") or "").strip()
    model_id = str(getattr(vlm_settings, "selected_model_id", "") or "").strip()
    if conn_id and model_id:
        if _builtin_connection_provider(conn_id):
            return conn_id, model_id
        # A saved provider id from the earlier live-only implementation is accepted.
        mapped = _builtin_connection_id(conn_id)
        if mapped:
            return mapped, model_id
    # H-3 fields (selected_provider_id/selected_model_id) are the previous shape.
    old_provider = str(getattr(vlm_settings, "selected_provider_id", "") or "").strip()
    if old_provider and model_id:
        mapped = _builtin_connection_id(old_provider)
        if mapped:
            return mapped, model_id
    legacy = _legacy_selection(vlm_settings)
    if legacy is not None:
        return legacy
    # A saved but unresolvable selection must start unselected, not silently
    # substitute the first live model.
    if (str(getattr(vlm_settings, "model_profile_id", "") or "").strip()
            or old_provider or model_id or conn_id):
        return None
    rows = route_model_map(vlm_settings)
    enabled_order = [p.strip() for p in
                     str(getattr(vlm_settings, "connection_order", "") or "").split(",")
                     if p.strip()]
    for provider in enabled_order:
        cid = _builtin_connection_id(provider)
        if cid and cid in rows:
            return cid, rows[cid]
    for provider in _connection_order(vlm_settings):
        conn_id = _builtin_connection_id(provider)
        if not conn_id:
            continue
        for live in vlm_models.live_models(provider):
            if _live_entry_is_vlm(provider, live):
                return conn_id, live.model_id
    return None


def _live_entry_is_vlm(provider_id: str, live: vlm_models.LiveModel) -> bool:
    """Use list metadata first, then static/heuristic capability."""
    if (getattr(live, "supports_image_input", None) is False
            or getattr(live, "supports_text_output", None) is False):
        return False
    capable, _source = vlm_models.classify_model_capability(
        provider_id, live.model_id)
    return capable is not False


def _live_profile_for(provider_id: str, live: vlm_models.LiveModel) -> VlmModelProfile:
    """Build a selectable route descriptor for one live model."""
    conn_id = _builtin_connection_id(provider_id)
    profile = _profile_from_selection(conn_id, live.model_id, _EMPTY_SETTINGS)
    if profile is not None:
        return profile
    display = vlm_models.live_model_display_name(provider_id, live.model_id)
    return VlmModelProfile(
        profile_id=f"live-{provider_id}-{live.model_id}",
        display_name=display,
        canonical_model_id=strip_provider_prefix(live.model_id) or live.model_id,
        base_model=strip_provider_prefix(live.model_id) or live.model_id,
        bindings={provider_id: ModelBinding(provider_id, live.model_id, True)},
    )


class _EmptySettings:
    connection_order = ""


_EMPTY_SETTINGS = _EmptySettings()


def available_profiles(vlm_settings) -> list[VlmModelProfile]:
    """Live-list model choices. Kept for callers that still need a route descriptor."""
    out: list[VlmModelProfile] = []
    seen: set[tuple[str, str]] = set()
    # connection_order decides the default and execution order, not which fetched
    # providers are visible in the picker.
    ordered = _connection_order(vlm_settings)
    providers = ordered + [c.provider_id for c in default_builtin_connections()
                           if c.provider_id not in ordered]
    for provider_id in providers:
        conn_id = _builtin_connection_id(provider_id)
        if not conn_id:
            continue
        for live in vlm_models.live_models(provider_id):
            if not _live_entry_is_vlm(provider_id, live):
                continue
            key = (conn_id, str(live.model_id).strip())
            if key in seen:
                continue
            seen.add(key)
            profile = _profile_from_selection(conn_id, key[1], vlm_settings)
            if profile is not None:
                out.append(profile)
    selected = selection_for_settings(vlm_settings)
    if selected is not None:
        profile = _profile_from_selection(selected[0], selected[1], vlm_settings)
        if profile is not None and all(p.profile_id != profile.profile_id for p in out):
            out.insert(0, profile)
    return out


def build_connection_map(vlm_settings, model_profile=None) -> dict[str, VlmConnection]:
    """内蔵接続 + vlm_connections.json のカスタム接続を connection_id 辞書で返す。

    `model_profile` is the internal route descriptor built from the selected
    connection/model and each row's model choice. A provider without a binding is
    disabled; None keeps the template values for callers that only need connection
    metadata. API keys are resolved separately by vlm_secrets.
    """
    cf_account = (str(getattr(vlm_settings, "cloudflare_account_id", "") or "").strip()
                  or os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip())
    anthropic_workspace = (
        str(getattr(vlm_settings, "anthropic_workspace_id", "") or "").strip()
        or os.environ.get("ANTHROPIC_WORKSPACE_ID", "").strip())
    result: dict[str, VlmConnection] = {}
    for conn in default_builtin_connections():
        binding = model_profile.binding_for(conn.provider_id) if model_profile is not None else None
        if binding is not None and is_vlm_model_id(model_profile, conn.provider_id,
                                                   binding.model_id):
            conn.model_id = binding.model_id or conn.model_id
        elif binding is not None:
            # User-defined profiles can contain stale or text-only IDs. Do not let a
            # profile binding bypass the same VLM-only guard used for manual overrides.
            conn.enabled = False
        elif model_profile is not None:
            # This provider is not one of the selected route's bindings.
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
        "custom_user_prompt": getattr(vlm_settings, "custom_user_prompt", ""),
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


def selected_route_profile(vlm_settings):
    """Resolve the saved connection + model id to the internal route descriptor."""
    selected = selection_for_settings(vlm_settings)
    if selected is None:
        return None
    return _profile_from_selection(selected[0], selected[1], vlm_settings)


def _binding_token(profile_id: str, provider_id: str) -> str:
    return f"{profile_id}:{provider_id}"


def set_model_id_override(vlm_settings, provider_id: str, model_id: str,
                          *, profile_id: str | None = None) -> None:
    """Legacy profile-keyed override storage.

    Runtime model choices use route_models; this helper remains for migrating old
    settings and for the capability bookkeeping retained by existing tests.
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

    起動時に1度呼ぶ。旧設定に残る能力確認済み ID を、再起動後も同じ能力判定で
    扱えるようにする。戻した件数を返す。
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


KNOWN_BUILTIN_PROVIDERS = (
    "gemini", "nvidia", "openrouter", "cloudflare", "groq",
    "huggingface", "vercel", "openai", "anthropic", "xai",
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
        profile_order = [pid for pid in model_profile.bindings if pid in known]
        if profile_order:
            if not any(pid in profile_order for pid in out):
                return profile_order
            out = [pid for pid in out if pid in profile_order]
    return out or ["gemini", "openrouter", "cloudflare"]
