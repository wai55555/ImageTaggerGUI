"""AppSettings と vlm_connections.json から VLM 実行時オブジェクトを組み立てる橋渡し。

app_settings.py（既存設定の器）と vlm_* 群（機能本体）を疎結合に保つため、両者を知る
のはこのモジュールだけにする。260901_VLM_spec.md 16章 / design.md 5章・11章。
"""
from __future__ import annotations

import dataclasses
import json
import os
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from constants import WRITABLE_BASE_DIR as BASE_DIR
from utils import write_debug_log
from vlm_connections import VlmConnection, default_builtin_connections, normalize_model_id
from vlm_models import (
    ModelBinding, ModelIdentityStatus, VlmModelProfile, default_registry,
    is_vlm_model_id, register_discovered_vlm_ids,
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
# 出荷プロファイルは推定なので、モデル一覧で見つけた実 ID を束ねた「自分のプロファイル」を
# ここに保存する。binding の identity は UNKNOWN（接続診断のフル PASS または認証済み
# 429／診断上限到達確認で verified 昇格）。VLM能力は一覧で確認した
# `vlm_capable` を保存し、再起動後にもプロセス内カタログへ依存しない。

def load_user_profiles() -> list[dict]:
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
            identity_status=ModelIdentityStatus.UNKNOWN,
            # The immediately preceding format had already catalog-validated
            # these bindings but did not persist the capability bit.
            # Missing means the legacy catalog-validated format. Other values
            # must be a literal JSON true; strings such as "false" are rejected.
            vlm_capable=b.get("vlm_capable", True) is True,
        )
    if not bindings:
        return None
    return VlmModelProfile(
        profile_id=pid,
        display_name=str(d.get("display_name", pid)),
        canonical_model_id=str(d.get("canonical_model_id", pid)),
        family=str(d.get("family", "")),
        base_model=str(d.get("base_model", d.get("canonical_model_id", pid))),
        quantization="unknown",
        aliases=tuple(_profile_aliases(d.get("aliases"))),
        bindings=bindings,
    )


def user_profile_objects() -> list[VlmModelProfile]:
    return [p for p in (_profile_from_dict(d) for d in load_user_profiles()) if p is not None]


def all_profiles() -> list[VlmModelProfile]:
    """出荷プロファイル ＋ 利用者プロファイル（同じ profile_id なら利用者側で上書き）。"""
    shipped = default_registry().all_profiles()
    users = user_profile_objects()
    umap = {p.profile_id: p for p in users}
    out = [umap.get(p.profile_id, p) for p in shipped]
    seen = {p.profile_id for p in shipped}
    out.extend(p for p in users if p.profile_id not in seen)
    return out


def is_user_profile(profile_id: str) -> bool:
    return any(d.get("profile_id") == profile_id for d in load_user_profiles())


def new_profile_id(display_name: str = "") -> str:
    base = "".join(c if c.isalnum() else "-" for c in display_name.lower()).strip("-")
    return f"user-{base[:24] or 'profile'}-{uuid.uuid4().hex[:6]}"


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
        allow_declared_identity=not bool(getattr(vlm_settings, "strict_identity", False)),
    )


def resolve_model_profile(vlm_settings):
    by_id = {p.profile_id: p for p in all_profiles()}
    profile = by_id.get(vlm_settings.model_profile_id)
    if profile is None:
        profile = default_registry().resolve_alias(vlm_settings.model_profile_id)
    return _apply_verified_promotions(profile, vlm_settings) if profile is not None else None


def _binding_token(profile_id: str, provider_id: str) -> str:
    return f"{profile_id}:{provider_id}"


def _apply_verified_promotions(profile, vlm_settings):
    """`[Vlm] verified_bindings` に載っている binding を VERIFIED へ引き上げる。

    出荷時 identity は控えめ（多くが DECLARED）なので、キー登録の軽量確認、接続診断の
    フル PASS、認証済み429による到達確認、または1枚テスト成功で確認できた binding を
    ここで昇格させる。
    UNKNOWN のままにはしない（確認済みなので）。既に VERIFIED のものはそのまま。
    """
    verified = vlm_settings.verified_set()
    if not verified:
        return profile
    changed = {}
    for pid, binding in profile.bindings.items():
        if (_binding_token(profile.profile_id, pid) in verified
                and binding.identity_status is not ModelIdentityStatus.VERIFIED):
            changed[pid] = dataclasses.replace(
                binding, identity_status=ModelIdentityStatus.VERIFIED)
        else:
            changed[pid] = binding
    return dataclasses.replace(profile, bindings=changed)


def set_model_id_override(vlm_settings, provider_id: str, model_id: str,
                          *, profile_id: str | None = None) -> None:
    """内蔵経路のモデル ID を上書きする。空文字なら上書きを解除。

    上書き先のモデル ID が変わったときは、その経路の「確認済み」状態
    （`verified_bindings`）も一緒に落とす。`verified_bindings` のトークンは
    `<profile>:<provider>` だけでモデル ID を含まないため、落とさないと
    「モデル A で診断に通してから override を B へ差し替える」と、一度も試して
    いない B が即 VERIFIED として扱われる。合成 binding（binding が無い経路の
    override）では model_id が利用者の入力で変わるので、この取り違えが実際に
    起きる（260922 レビュー指摘）。「厳格」モードは VERIFIED だけを通す設計なので、
    ここを放置すると同一モデルの保証がそのまま破れる。

    呼び出し側で `save_config(settings)` を実行して永続化すること。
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
    if previous != model_id:
        clear_binding_verified(vlm_settings, provider_id, profile_id=profile_id)
        if not model_id:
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


def clear_binding_verified(vlm_settings, provider_id: str, *,
                           profile_id: str | None = None) -> bool:
    """この経路の「確認済み」状態を落とす。落とすものがあれば True。

    呼び出し側で `save_config(settings)` を実行して永続化すること。
    """
    if not provider_id:
        return False
    token = _binding_token(profile_id or vlm_settings.model_profile_id, provider_id)
    current = vlm_settings.verified_set()
    if token not in current:
        return False
    current.discard(token)
    vlm_settings.verified_bindings = ",".join(sorted(current))
    return True


def mark_binding_verified(vlm_settings, provider_id: str, *, profile_id: str | None = None) -> bool:
    """軽量確認／接続診断／1枚テストが成功したときに呼ぶ。既に載っていれば False。

    呼び出し側で `save_config(settings)` を実行して永続化すること。
    """
    if not provider_id:
        return False
    token = _binding_token(profile_id or vlm_settings.model_profile_id, provider_id)
    current = vlm_settings.verified_set()
    if token in current:
        return False
    current.add(token)
    vlm_settings.verified_bindings = ",".join(sorted(current))
    return True


def _override_only_bindings(vlm_settings, model_profile) -> dict:
    """binding が無い provider に対する、検証済み手動 override の実行時 binding。

    設定画面では、プロファイルに binding が無い経路でも「モデル一覧を取得」で
    実在する VLM の ID を選んで保存すれば、実行対象チェックを押せる
    （vlm_settings_dialog._rebuild_routes の has_override）。ところが実行側は
    プロファイルの binding しか見ないため、チェックして保存できるのに一度も
    試行されず、候補の除外理由にも出てこない——という無言の不一致になっていた
    （260922 PR#27 レビュー指摘）。ここで override を binding へ昇格させて、
    UI で押せる状態と実行できる状態を一致させる。

    identity は DECLARED。UNKNOWN にすると select_candidates が
    identity_unknown で無条件に落としてしまうし、利用者がライブのモデル一覧から
    能動的に選んだ実在 ID なので「不明」ではない。ただし同一モデルである保証は
    プロファイル側に無いので VERIFIED でもない（`verified_bindings` に載れば
    _apply_verified_promotions 同様にここでも昇格させる）。「厳格」モードでは
    DECLARED は候補から外れるが、その場合も not_verified として除外理由に載る
    ので、黙って消えるのとは違う。
    """
    if model_profile is None:
        return {}
    overrides = (vlm_settings.model_id_override_map()
                 if hasattr(vlm_settings, "model_id_override_map") else {})
    if not overrides:
        return {}
    verified = vlm_settings.verified_set()
    out: dict[str, ModelBinding] = {}
    for provider_id in KNOWN_BUILTIN_PROVIDERS:
        if model_profile.binding_for(provider_id) is not None:
            continue
        model_id = str(overrides.get(
            _binding_token(model_profile.profile_id, provider_id), "") or "").strip()
        if not model_id or not is_vlm_model_id(model_profile, provider_id, model_id):
            continue
        status = (ModelIdentityStatus.VERIFIED
                  if _binding_token(model_profile.profile_id, provider_id) in verified
                  else ModelIdentityStatus.DECLARED)
        out[provider_id] = ModelBinding(provider_id=provider_id, model_id=model_id,
                                        identity_status=status, vlm_capable=True)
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
