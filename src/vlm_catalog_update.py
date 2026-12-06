"""VLM モデルカタログのリモート更新（REQ-6〜REQ-12）。

配布物は同一 GitHub リポジトリ内の `catalog/vlm_model_catalog.json` で、変更は
通常の PR レビューを通す。取得は単一の HTTPS URL から条件付きリクエスト
（ETag / Last-Modified）で行い、検証を通ったファイルだけをキャッシュへ昇格する。

このモジュールは Qt 非依存。ネットワークとファイル入出力だけを担当し、UI への
表示は設定画面のカタログ情報欄だけに留める（ポップアップは出さない。REQ-10）。
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

from constants import APP_VERSION, WRITABLE_BASE_DIR
from utils import write_debug_log
from vlm_models import (
    VlmCatalog,
    bundled_catalog,
    catalog_from_mapping,
    catalog_is_newer,
    read_catalog_file,
    remote_catalog_layer,
    set_remote_catalog_layer,
)

# REQ-6/REQ-12: 配布先は同一リポジトリ内の1ファイル。設定で差し替え可能。
DEFAULT_CATALOG_URL = (
    "https://raw.githubusercontent.com/wai55555/ImageTaggerGUI/main/"
    "catalog/vlm_model_catalog.json"
)
# REQ-7: 起動時のみ判定する TTL。
CACHE_TTL = timedelta(hours=24)

CACHE_PATH = WRITABLE_BASE_DIR / "vlm_model_catalog.json"
PREVIOUS_PATH = WRITABLE_BASE_DIR / "vlm_model_catalog.previous.json"

_CONNECT_TIMEOUT_S = 8.0
_READ_TIMEOUT_S = 20.0
# 取得全体（接続＋本文読み取り）の締切。受信単位の timeout だけでは、少しずつ
# 送り続ける相手に上限サイズまで付き合ってしまう。
CATALOG_TOTAL_DEADLINE_S = 60.0
# 応答本文の上限。配布物は 100KB 程度なので 4MiB で十分余裕があり、ミラーが
# 巨大な本文を返しても検証前にメモリを使い切らない。
MAX_CATALOG_BYTES = 4 * 1024 * 1024
# 採用判定（版の比較）からキャッシュ昇格・実行時レイヤー更新までを直列化する。
# 起動時の取得と手動確認が同時に走る場合、古い取得が新しい版を後から上書きする
# のを防ぐ（ネットワーク取得はこのロックの外）。
_ADOPT_LOCK = threading.Lock()

# 設定画面に出す最終確認結果。保存するのはコードと詳細（翻訳は表示時）。
STATUS_ADOPTED = "adopted"
STATUS_UNCHANGED = "unchanged"          # 304 Not Modified
STATUS_NOT_NEWER = "not_newer"          # 検証は通ったが catalog_version が手元以下
STATUS_INVALID = "invalid"              # JSON 不正・スキーマ/版の不採用
STATUS_NETWORK_ERROR = "network_error"
STATUS_SKIPPED = "skipped"              # 自動更新オフ等で取得しなかった


class _FetchAborted(Exception):
    """本文読み取り中の停止/締切を、通常の不採用と区別して伝える。"""

    def __init__(self, status: str, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


@dataclass(frozen=True)
class CatalogUpdateResult:
    status: str
    detail: str = ""
    catalog_version: str = ""
    updated_at: str = ""
    adopted: bool = False

    def as_check_record(self) -> str:
        return json.dumps({
            "status": self.status,
            "detail": self.detail,
            "version": self.catalog_version,
            "at": _now_iso(),
        }, ensure_ascii=False)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def auto_fetch_allowed() -> bool:
    """起動時の自動取得を許すか。

    テスト・CI・完全オフライン検証では通信を出さないため、環境変数で明示的に
    止められる（REQ-11 の「自動更新を切る」は設定側の catalog_auto_update）。
    """
    return os.environ.get("IMAGETAGGER_DISABLE_CATALOG_AUTO_UPDATE", "").strip().lower() \
        not in ("1", "true", "yes")


def catalog_url(vlm_settings) -> str:
    return (str(getattr(vlm_settings, "catalog_url", "") or "").strip()
            or DEFAULT_CATALOG_URL)


def _parse_timestamp(raw: object) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = datetime.fromisoformat(raw.strip())
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def should_fetch(vlm_settings, *, now: datetime | None = None) -> bool:
    """起動時に自動取得を走らせるか（REQ-7/REQ-11）。

    - 自動更新がオフなら常に False（手動確認だけが取得経路）
    - 最終成功時刻が無ければ True
    - 最終取得成功から TTL を超えていれば True（未来の時刻・壊れた値も取得対象）
    - リモート層の有無だけでは決めない（同梱カタログのみでも TTL を守る）
    長時間起動したままの再取得は行わない（判定は起動時の1回だけ）。
    """
    if not bool(getattr(vlm_settings, "catalog_auto_update", True)):
        return False
    last = _parse_timestamp(getattr(vlm_settings, "catalog_last_success", ""))
    if last is None:
        return True
    current = now or datetime.now(timezone.utc)
    if last > current:  # 時計が戻された・手編集 → 未確認として取得する
        return True
    return current - last >= CACHE_TTL


def load_startup_catalog(vlm_settings) -> bool:
    """起動時にキャッシュ（無ければ前回正常分）を採用する（P-3 / REQ-9）。

    戻り値は「設定を保存すべきか」（REQ-16 の控え更新など）。
    """
    bundled_version = bundled_catalog().catalog_version
    adopted: VlmCatalog | None = None
    adopted_from_cache = False
    for path, label in ((CACHE_PATH, "cache"), (PREVIOUS_PATH, "previous")):
        catalog, reason = read_catalog_file(path, source=label,
                                            app_version=APP_VERSION)
        if catalog is None:
            if path.is_file():
                write_debug_log(
                    f"vlm catalog: ignoring the {label} file: {reason}")
            continue
        # 同梱分より古い／同じキャッシュは採用しない（アプリ更新で新しい同梱
        # カタログが入ったのに、古いキャッシュが上書きしてしまうため）。
        if not catalog_is_newer(catalog, [bundled_version]):
            write_debug_log(
                f"vlm catalog: the {label} file (version {catalog.catalog_version}) "
                f"is not newer than the bundled one ({bundled_version}); ignored")
            continue
        adopted = catalog
        adopted_from_cache = path == CACHE_PATH
        break
    set_remote_catalog_layer(adopted)
    changed = False
    # 検証子は「今採用している現行キャッシュの版」にだけ有効。前回正常分で
    # 起動した場合や、検証子の版が採用中キャッシュと違う場合は捨て、次回は
    # 条件なしで取得して壊れた現行キャッシュを修復できるようにする。
    validator_version = str(getattr(vlm_settings, "catalog_etag_version", "") or "")
    if adopted is not None and (
            not adopted_from_cache
            or (validator_version and validator_version != adopted.catalog_version)):
        for field in ("catalog_etag", "catalog_last_modified",
                      "catalog_etag_version", "catalog_last_success"):
            if getattr(vlm_settings, field, ""):
                setattr(vlm_settings, field, "")
                changed = True
    if adopted is not None:
        write_debug_log(
            f"vlm catalog: using the cached catalog {adopted.catalog_version} "
            f"({len(adopted.profiles)} profiles)")
    # REQ-16: 起動時にも複写の失効・作成と選択中プロファイルの控え更新を行う。
    import vlm_config
    return vlm_config.reconcile_catalog_selection(vlm_settings) or changed


def _local_catalog_versions() -> list[str]:
    """採用判定の「手元」版（REQ-4）。前回正常分は現行が使えないときだけ含める。"""
    versions = [bundled_catalog().catalog_version]
    current, _reason = read_catalog_file(CACHE_PATH, app_version=APP_VERSION)
    if current is not None:
        versions.append(current.catalog_version)
    else:
        previous, _prev_reason = read_catalog_file(PREVIOUS_PATH, app_version=APP_VERSION)
        if previous is not None:
            versions.append(previous.catalog_version)
    return versions


def _requests_get(url: str, *, headers: dict, timeout: tuple[float, float],
                  session=None):
    import requests

    # stream=True: 本文は _read_limited_body が上限付きで読む。
    if session is not None:
        return session.get(url, headers=headers, timeout=timeout, stream=True)
    return requests.get(url, headers=headers, timeout=timeout, stream=True)


def _check_abort(*, deadline: float | None, should_stop) -> None:
    """Raise when the caller asked to stop or the total deadline passed.

    Checks run between operations, so a single blocking socket read (up to the
    per-read timeout) can overshoot the deadline by that read; the total deadline
    prevents unbounded slow-drip responses, not the individual read timeout.
    """
    if should_stop is not None and should_stop():
        raise _FetchAborted(STATUS_SKIPPED, "catalog fetch cancelled")
    if deadline is not None and time.monotonic() >= deadline:
        raise _FetchAborted(STATUS_NETWORK_ERROR, "catalog fetch exceeded its total deadline")


def _read_limited_body(response, *, deadline: float | None = None,
                       should_stop=None) -> bytes | None:
    """応答本文を上限・総量締切・停止要求付きで読む。上限超過は None。

    The normal `requests` response exposes `iter_content`, so the size/deadline/stop
    checks run per chunk. A custom response without `iter_content` falls back to
    `content`; if it also omits `Content-Length`, the body is materialized before the
    size check. The production path never uses that fallback.
    """
    iterator = getattr(response, "iter_content", None)
    if callable(iterator):
        chunks: list[bytes] = []
        total = 0
        for chunk in iterator(chunk_size=65536):
            _check_abort(deadline=deadline, should_stop=should_stop)
            if not chunk:
                continue
            total += len(chunk)
            if total > MAX_CATALOG_BYTES:
                return None
            chunks.append(chunk)
        _check_abort(deadline=deadline, should_stop=should_stop)
        return b"".join(chunks)
    _check_abort(deadline=deadline, should_stop=should_stop)
    payload = getattr(response, "content", b"") or b""
    _check_abort(deadline=deadline, should_stop=should_stop)
    return payload if len(payload) <= MAX_CATALOG_BYTES else None


def _header(response, name: str) -> str:
    headers = getattr(response, "headers", None) or {}
    try:
        value = headers.get(name)
    except AttributeError:
        value = None
    if value is None:
        lowered = {str(k).lower(): v for k, v in dict(headers).items()}
        value = lowered.get(name.lower())
    return str(value or "")


def _close_response(response) -> None:
    close = getattr(response, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # noqa: BLE001 - closing must never break the loader
            pass


def _content_length(response) -> int | None:
    raw = _header(response, "Content-Length").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value >= 0 else None


def _cache_matches_adopted(adopted: VlmCatalog | None) -> bool:
    """The disk cache must still describe the in-memory adopted generation."""
    if adopted is None:
        return False
    cache, _reason = read_catalog_file(CACHE_PATH, app_version=APP_VERSION)
    return cache is not None and cache.catalog_version == adopted.catalog_version


def _write_atomic(path: Path, payload: bytes) -> bool:
    """一時ファイル＋os.replace の原子的書き換え（REQ-9）。"""
    tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return True
    except OSError as exc:
        write_debug_log(f"vlm catalog: cannot write {path.name}: {exc}")
        return False
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _promote_cache(payload: bytes) -> bool:
    """採用済みファイルを現行キャッシュへ昇格し、直前の版を1世代保持する。

    前回正常分として残すのは「検証を通過した現行キャッシュ」だけ。壊れた現行を
    そのまま previous へ移すと、最後の砦（正常な前回分）を壊れた内容で上書きして
    しまうため、検証できない場合は previous を触らない。
    """
    if CACHE_PATH.is_file():
        current, _reason = read_catalog_file(CACHE_PATH, app_version=APP_VERSION)
        if current is not None:
            previous, _prev_reason = read_catalog_file(
                PREVIOUS_PATH, app_version=APP_VERSION)
            # 既に前回正常分の方が新しい場合（手動で古い現行を置いた等）は、
            # その新しい世代を古い現行で上書きしない。
            if (previous is not None and current.version_tuple is not None
                    and previous.version_tuple is not None
                    and current.version_tuple < previous.version_tuple):
                write_debug_log(
                    "vlm catalog: keeping the newer previous generation "
                    f"({previous.catalog_version}) instead of {current.catalog_version}")
            else:
                try:
                    previous_payload = CACHE_PATH.read_bytes()
                except OSError as exc:
                    write_debug_log(f"vlm catalog: cannot read the current cache: {exc}")
                    return False
                if not _write_atomic(PREVIOUS_PATH, previous_payload):
                    write_debug_log("vlm catalog: could not keep the previous good catalog")
                    # 現行を上書きする前に前回正常分を作れなかった場合、現行が壊れたときの
                    # 最後の砦が無くなる。今回の取得は採用しない（既存キャッシュで継続）。
                    return False
    return _write_atomic(CACHE_PATH, payload)


def fetch_and_adopt(vlm_settings, *, http_get=None,
                    url: str | None = None,
                    should_stop=None,
                    selection_id: str | None = None,
                    http_session=None) -> CatalogUpdateResult:
    """カタログを取得し、検証を通った新しい版だけを採用する（REQ-4/REQ-7/REQ-9）。

    検証で不採用だった場合・通信失敗では最終取得成功時刻を更新しない。
    304（変更なし）は「取得成功」として時刻だけ更新する。設定の保存は呼び出し側。

    `should_stop` is checked before, during and after the response. A blocking
    transport may still take its connect/read timeout to return; callers must stop
    the worker, close its session and detach/wait rather than assume the thread has
    already exited. No cache or profile write happens after a stop is observed.
    """
    getter = http_get or _requests_get
    # 設定画面の「今すぐ確認」は、保存前の URL 欄の値を渡せる（永続化はしない）。
    url = (url or "").strip() or catalog_url(vlm_settings)
    # REQ-6: 取得は単一の HTTPS URL から。設定で平文 URL を指されても通信しない。
    if urlparse(url).scheme.lower() != "https":
        return CatalogUpdateResult(STATUS_NETWORK_ERROR,
                                   f"catalog URL must be https: {url}")
    deadline = time.monotonic() + CATALOG_TOTAL_DEADLINE_S
    try:
        _check_abort(deadline=deadline, should_stop=should_stop)
    except _FetchAborted as exc:
        return CatalogUpdateResult(exc.status, exc.detail)
    headers = {"Accept": "application/json"}
    adopted_now = remote_catalog_layer()
    validator_version = str(
        getattr(vlm_settings, "catalog_etag_version", "") or "")
    # 検証子は、今の採用中カタログと同じ版に属しているときだけ送る。
    # 前回正常分で復旧した直後などに古い ETag を送ると、304 で壊れた現行
    # キャッシュのまま固定化されてしまう。
    validators_match = (adopted_now is not None
                        and validator_version == adopted_now.catalog_version
                        and _cache_matches_adopted(adopted_now))
    etag = str(getattr(vlm_settings, "catalog_etag", "") or "").strip()
    modified = str(getattr(vlm_settings, "catalog_last_modified", "") or "").strip()
    if validators_match and etag:
        headers["If-None-Match"] = etag
    if validators_match and modified:
        headers["If-Modified-Since"] = modified
    sent_conditional = "If-None-Match" in headers or "If-Modified-Since" in headers

    try:
        if http_get is None and http_session is not None:
            response = _requests_get(
                url, headers=headers, timeout=(_CONNECT_TIMEOUT_S, _READ_TIMEOUT_S),
                session=http_session)
        else:
            response = getter(url, headers=headers,
                              timeout=(_CONNECT_TIMEOUT_S, _READ_TIMEOUT_S))
    except Exception as exc:  # noqa: BLE001 - 失敗は既存キャッシュで継続
        if should_stop is not None and should_stop():
            return CatalogUpdateResult(STATUS_SKIPPED, "catalog fetch cancelled")
        write_debug_log(f"vlm catalog: fetch failed: {type(exc).__name__}: {exc}")
        return CatalogUpdateResult(STATUS_NETWORK_ERROR,
                                   f"{type(exc).__name__}: {exc}")

    # 自動追跡後の最終 URL も HTTPS であること。HTTPS → HTTP のリダイレクトを
    # 追従して平文で取得しない。
    final_url = str(getattr(response, "url", "") or url)
    if urlparse(final_url).scheme.lower() != "https":
        _close_response(response)
        return CatalogUpdateResult(STATUS_NETWORK_ERROR,
                                   f"catalog redirect is not https: {final_url}")

    try:
        _check_abort(deadline=deadline, should_stop=should_stop)
    except _FetchAborted as exc:
        _close_response(response)
        return CatalogUpdateResult(exc.status, exc.detail)
    status_code = int(getattr(response, "status_code", 0) or 0)
    if status_code == 304:
        if not sent_conditional:
            # A proxy/fixture returning 304 without a validator cannot prove the
            # cache is current; do not treat it as a successful check.
            _close_response(response)
            return CatalogUpdateResult(STATUS_NETWORK_ERROR,
                                       "unexpected 304 without validators")
        with _ADOPT_LOCK:
            vlm_settings.catalog_last_success = _now_iso()
        _close_response(response)
        return CatalogUpdateResult(STATUS_UNCHANGED)
    if status_code != 200:
        detail = f"HTTP {status_code}"
        write_debug_log(f"vlm catalog: fetch failed: {detail}")
        _close_response(response)
        return CatalogUpdateResult(STATUS_NETWORK_ERROR, detail)

    content_length = _content_length(response)
    if content_length is not None and content_length > MAX_CATALOG_BYTES:
        write_debug_log(
            f"vlm catalog: Content-Length {content_length} exceeds {MAX_CATALOG_BYTES}; ignored")
        _close_response(response)
        return CatalogUpdateResult(STATUS_INVALID, "response body is too large")
    try:
        payload = _read_limited_body(response, deadline=deadline,
                                      should_stop=should_stop)
    except _FetchAborted as exc:
        write_debug_log(f"vlm catalog: fetch aborted: {exc.detail}")
        _close_response(response)
        return CatalogUpdateResult(exc.status, exc.detail)
    except Exception as exc:  # noqa: BLE001 - 読めない応答は既存カタログで継続
        write_debug_log(f"vlm catalog: cannot read the response body: {exc}")
        _close_response(response)
        return CatalogUpdateResult(STATUS_NETWORK_ERROR,
                                   f"{type(exc).__name__}: {exc}")
    if payload is None:
        write_debug_log(
            f"vlm catalog: response exceeds {MAX_CATALOG_BYTES} bytes; ignored")
        _close_response(response)
        return CatalogUpdateResult(STATUS_INVALID, "response body is too large")
    _close_response(response)
    try:
        _check_abort(deadline=deadline, should_stop=should_stop)
    except _FetchAborted as exc:
        return CatalogUpdateResult(exc.status, exc.detail)
    try:
        raw = json.loads(payload.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        write_debug_log(f"vlm catalog: response is not valid JSON: {exc}")
        return CatalogUpdateResult(STATUS_INVALID, f"{type(exc).__name__}: {exc}")

    catalog, reason = catalog_from_mapping(raw, source=url, app_version=APP_VERSION)
    if catalog is None:
        write_debug_log(f"vlm catalog: response rejected: {reason}")
        return CatalogUpdateResult(STATUS_INVALID, reason)

    # 版の比較からキャッシュ昇格・実行時レイヤー更新までを同じロックで囲む。
    # 同時に走った古い取得が、新しい版を後から上書きするのを防ぐ。
    with _ADOPT_LOCK:
        try:
            _check_abort(deadline=deadline, should_stop=should_stop)
        except _FetchAborted as exc:
            return CatalogUpdateResult(exc.status, exc.detail)
        adopted_now = remote_catalog_layer()
        if not catalog_is_newer(catalog, _local_catalog_versions()):
            detail = (f"catalog_version {catalog.catalog_version} is not newer than "
                      f"the local catalog")
            write_debug_log(f"vlm catalog: response not adopted: {detail}")
            # The response itself is a valid catalog for the adopted generation.
            # Keep its validators so a later 304 can refresh last_success without
            # re-downloading the body, but don't claim a newer adoption.
            if adopted_now is not None and catalog.catalog_version == adopted_now.catalog_version:
                etag = _header(response, "ETag")
                modified = _header(response, "Last-Modified")
                if etag:
                    vlm_settings.catalog_etag = etag
                if modified:
                    vlm_settings.catalog_last_modified = modified
                if etag or modified:
                    vlm_settings.catalog_etag_version = catalog.catalog_version
            return CatalogUpdateResult(STATUS_NOT_NEWER, detail,
                                       catalog.catalog_version, catalog.updated_at)

        if not _promote_cache(payload):
            return CatalogUpdateResult(STATUS_NETWORK_ERROR,
                                       "could not write the catalog cache",
                                       catalog.catalog_version, catalog.updated_at)

        set_remote_catalog_layer(catalog)
        vlm_settings.catalog_last_success = _now_iso()
        vlm_settings.catalog_etag = _header(response, "ETag")
        vlm_settings.catalog_last_modified = _header(response, "Last-Modified")
        vlm_settings.catalog_etag_version = catalog.catalog_version
    write_debug_log(
        f"vlm catalog: adopted {catalog.catalog_version} "
        f"({len(catalog.profiles)} profiles)")
    # REQ-16: 採用後の合成結果で複写の失効・作成と控え更新を行う。
    import vlm_config
    vlm_config.reconcile_catalog_selection(vlm_settings, selection_id=selection_id)
    return CatalogUpdateResult(STATUS_ADOPTED, "", catalog.catalog_version,
                               catalog.updated_at, adopted=True)


def catalog_info(vlm_settings) -> dict:
    """設定画面のカタログ情報欄（版・更新日・最終確認結果）の材料。"""
    from vlm_models import remote_catalog_layer
    remote = remote_catalog_layer()
    if remote is not None:
        version, updated_at, source = (remote.catalog_version, remote.updated_at,
                                       "remote")
    else:
        bundled = bundled_catalog()
        version, updated_at, source = (bundled.catalog_version,
                                       bundled.updated_at, "bundled")
    return {
        "version": version,
        "updated_at": updated_at,
        "source": source,
        "last_check": parse_check_record(
            getattr(vlm_settings, "catalog_last_check", "")),
    }


def parse_check_record(raw: object) -> dict:
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}
