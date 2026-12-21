"""GPU コンポーネント（CUDA provider DLL ＋ NVIDIA ランタイム DLL）の任意ダウンロード。

設計は docs/260910_gpu_acceleration_impl_plan.md の Phase 2。Qt 非依存。UI からは
workers.GpuRuntimeDownloadWorker が薄く包んで呼ぶ。

- 取得対象はビルドに同梱する `gpu_components.json`（RESOURCE_DIR 直下）で宣言する。
  アプリのバージョンとコンポーネントは 1:1 で紐付く（version-lock）。
- `direct`  … 単体ファイル（`onnxruntime_providers_cuda.dll` を GitHub Release から等）。
- `wheels`  … NVIDIA 公式 PyPI wheel（再ホストしない）。zip から必要な DLL だけ取り出す。
- すべて staging に落として SHA-256 検証してから **すべて gpu_runtime/ へ** `os.replace`
  （`location="capi"` のものも含む — gpu_runtime/ が唯一の持ち出し可能な source of
  truth。capi/ への複製は onnx_providers.preload_gpu_dlls() が毎起動やる）。最後に
  `gpu_runtime/manifest.json` を書く。途中で失敗/中断したら manifest を書かないので
  onnx_providers.gpu_runtime_ready() は False のまま（再試行で上書きされる）。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from tagger_engine.providers import _ORT_DEFAULT as _ORT_SENTINEL
from tagger_engine.providers import _backup_usable, capi_dir, gpu_runtime_dir

from utils import calculate_sha256, log_dbg

SCHEMA = 1
COMPONENT_SPEC_NAME = "gpu_components.json"
_MANIFEST_NAME = "manifest.json"
_PENDING_UNINSTALL_NAME = "uninstall_pending.json"
_STAGING_DIRNAME = ".staging"
# SHA-256 欄がこの値なら「未確定」（Windows 実機でリリース時に埋める）。検証をスキップする。
SHA_PLACEHOLDER_PREFIX = "TODO"
# これらは消えると onnxruntime の import 自体が壊れる。使える .bak が無いまま
# 削除せず、保留／degraded として残す。
_REQUIRED_CAPI_FILES = frozenset({
    "onnxruntime.dll",
    "onnxruntime_pybind11_state.pyd",
})

ProgressCb = Callable[[int, int], None]   # (done_bytes, total_bytes)
# (message, level, *, key, args)。message は英語（デバッグログ用）、key/args は
# 受け取り側が [Gpu] から訳して表示するための翻訳キーと差し込み値。
LogCb = Callable[..., None]
StopCb = Callable[[], bool]


class GpuRuntimeError(RuntimeError):
    """インストール処理の想定内の失敗（ネットワーク・ハッシュ不一致・書き込み不可 等）。"""


class _Stopped(GpuRuntimeError):
    """stop_cb が True を返した（利用者がキャンセル）。失敗ではないので扱いを分ける。"""


# --- component spec --------------------------------------------------------

def component_spec_path(resource_dir: Path | None = None) -> Path:
    if resource_dir is None:
        from constants import RESOURCE_DIR

        resource_dir = RESOURCE_DIR
    return Path(resource_dir) / COMPONENT_SPEC_NAME


def _is_https_url(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = urlparse(value)
        hostname = parsed.hostname
    except ValueError:
        return False
    return parsed.scheme.lower() == "https" and bool(parsed.netloc) and bool(hostname)


def _is_allowed_component_name(value: Any) -> bool:
    """Downloaded components are DLLs or Python native extensions only."""
    return isinstance(value, str) and value.lower().endswith((".dll", ".pyd"))


def _is_valid_wheel_member(member: Any) -> bool:
    """A wheel member needs a string arcname and a DLL/pyd output name."""
    if not isinstance(member, dict):
        return False
    arcname = member.get("arcname")
    if not isinstance(arcname, str) or not arcname:
        return False
    return _is_allowed_component_name(member.get("name") or _basename(arcname))


def _is_pinned_sha256(value: Any) -> bool:
    """64 桁 hex の SHA-256 か。プレースホルダ（"TODO..."）や欠落は False。

    このモジュールは DL した DLL を onnxruntime の capi/ に置いてプロセスにロードする。
    ハッシュ未確定の spec を配布物として受け入れると、MITM に対して丸腰になる。
    そのため load_component_spec は全エントリが pin 済みでなければ spec ごと拒否する
    （インストーラ側は防御多重化として TODO を許容し警告ログのみ）。
    """
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def load_component_spec(resource_dir: Path | None = None) -> dict | None:
    """同梱 gpu_components.json を読む。存在しない/壊れている/スキーマ不一致/
    ハッシュ未確定は None（＝ GPU プロンプトを出さない）。"""
    path = component_spec_path(resource_dir)
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        return None
    direct = data.get("direct", [])
    wheels = data.get("wheels", [])
    if not isinstance(direct, list) or not isinstance(wheels, list):
        return None
    # --directml-only で生成されたspec（トップレベル空＋directml節のみ）も受け付ける。
    # 生成側（tools/gen_gpu_components.py）と読み込み側の契約を揃える。
    _dml0 = data.get("directml")
    _dml0_has = isinstance(_dml0, dict) and bool(_dml0.get("direct") or _dml0.get("wheels"))
    if not (direct or wheels) and not _dml0_has:
        return None
    if not all(isinstance(e, dict) and e.get("name")
               and _is_allowed_component_name(e.get("name"))
               and _is_https_url(e.get("url"))
               and _is_pinned_sha256(e.get("sha256"))
               for e in direct):
        return None
    if not all(isinstance(e, dict) and _is_https_url(e.get("url"))
               and _is_pinned_sha256(e.get("sha256"))
               and isinstance(e.get("members"), list) and e["members"]
               and all(_is_valid_wheel_member(m) for m in e["members"])
               for e in wheels):
        return None
    # onnx_providers._read_ready_files() version-locks gpu_runtime/ against the
    # running onnxruntime via this field; a spec that omits it would silently skip
    # that check (CodeRabbit review, PR #21) and let a mismatched provider DLL load.
    if not isinstance(data.get("ort_version"), str) or not data["ort_version"].strip():
        return None
    # DirectML 側のサブスペック（任意）。ある場合は CUDA 側と同じ検証を通す。
    directml = data.get("directml")
    if directml is not None:
        if not isinstance(directml, dict):
            return None
        d_direct = directml.get("direct", [])
        d_wheels = directml.get("wheels", [])
        if not isinstance(d_direct, list) or not isinstance(d_wheels, list) or not (d_direct or d_wheels):
            return None
        if not all(isinstance(e, dict) and e.get("name")
                   and _is_allowed_component_name(e.get("name"))
                   and _is_https_url(e.get("url"))
                   and _is_pinned_sha256(e.get("sha256"))
                   for e in d_direct):
            return None
        if not all(isinstance(e, dict) and _is_https_url(e.get("url"))
                   and _is_pinned_sha256(e.get("sha256"))
                   and isinstance(e.get("members"), list) and e["members"]
                   and all(_is_valid_wheel_member(m) for m in e["members"])
                   for e in d_wheels):
            return None
    return data


def spec_total_bytes(spec: dict, kind: str = "cuda") -> int:
    """ダウンロード見込みバイト数（`bytes` 欄の合計。未記入は 0 扱い）。プロンプト表示用。"""
    sub = spec if kind == "cuda" else (spec.get("directml") or {})
    total = 0
    for item in list(sub.get("direct", [])) + list(sub.get("wheels", [])):
        if isinstance(item, dict):
            try:
                total += int(item.get("bytes", 0) or 0)
            except (TypeError, ValueError):
                pass
    return total


# --- installer -----------------------------------------------------------

@dataclass
class _Planned:
    """staging に落とした後、所定位置へ配置する 1 ファイル分。"""
    name: str
    staged: Path
    location: str          # "gpu_runtime" | "capi"
    sha256: str


def _kind_for_component_name(name: str) -> str | None:
    """ファイル名から種別を推定する（manifest不在時の合成掃除の帰属判定用）。"""
    lower = name.lower()
    if lower in ("onnxruntime.dll", "directml.dll",
                 "onnxruntime_pybind11_state.pyd",
                 "onnxruntime_providers_shared.dll"):
        return "directml"
    if lower.startswith("onnxruntime_providers_"):
        return "cuda"
    if lower.startswith(("cudnn", "cublas", "cudart", "cufft", "curand", "nvrtc", "nvjitlink")):
        return "cuda"
    return None

@dataclass
class GpuRuntimeInstaller:
    base_dir: Path | None = None
    ort_module: Any = field(default=None, repr=False)
    http_get: Callable[..., Any] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self._root = gpu_runtime_dir(self.base_dir)
        self._staging = self._root / _STAGING_DIRNAME
        if self.http_get is None:
            self.http_get = _requests_get
        if self.ort_module is None:
            self._capi = capi_dir()
        else:
            self._capi = capi_dir(self.ort_module)

    # -- public -----------------------------------------------------------

    def _read_pending_marker(self) -> dict | None:
        """既存の保留markerを読む（無ければ None）。書式は新旧両対応。"""
        marker = self._root / _PENDING_UNINSTALL_NAME
        try:
            data = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _pending_kinds(self, marker: dict) -> list[str] | None:
        """保留対象の種別一覧。全体（None）なら None を返す。"""
        kinds = marker.get("kinds")
        if isinstance(kinds, list) and kinds:
            return [k for k in kinds if isinstance(k, str)]
        single = marker.get("kind")
        return [single] if isinstance(single, str) else None

    def _write_pending_marker(self, kind: str | None, files: list[str],
                              capi_names: list[str]) -> None:
        """保留markerを書く。既存markerがあれば統合し、別種別の保留を上書きで孤児化しない。"""
        payload_kinds: list[str] | None = [kind] if kind else None
        merged_files = list(files)
        merged_capi = list(capi_names)
        existing = self._read_pending_marker()
        if existing is not None:
            existing_kinds = self._pending_kinds(existing)
            if existing_kinds is None or payload_kinds is None:
                payload_kinds = None  # どちらか全体なら全体に統合
            else:
                payload_kinds = sorted(set(existing_kinds) | set(payload_kinds))
            for name in existing.get("files") or []:
                if isinstance(name, str) and name not in merged_files:
                    merged_files.append(name)
            for name in existing.get("capi") or []:
                if isinstance(name, str) and name not in merged_capi:
                    merged_capi.append(name)
        payload = {"kinds": payload_kinds, "files": merged_files, "capi": merged_capi}
        self._root.mkdir(parents=True, exist_ok=True)
        tmp = self._root / (_PENDING_UNINSTALL_NAME + ".part")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self._root / _PENDING_UNINSTALL_NAME)

    def install(self, spec: dict, *, kind: str = "cuda", progress_cb: ProgressCb | None = None,
                log_cb: LogCb | None = None, stop_cb: StopCb | None = None) -> bool:
        log = log_cb or (lambda m, lv="info", **_kw: log_dbg(f"gpu_runtime[{lv}]: {m}"))
        stop = stop_cb or (lambda: False)
        sub = spec if kind == "cuda" else spec.get("directml")
        if not isinstance(sub, dict):
            log(f"install aborted: no {kind} components in gpu_components.json", "error",
                key="Runtime_Install_Aborted", args={"detail": f"no {kind} components"})
            return False
        # 保留中アンインストールがある種別への再インストールは止める。次回起動の
        # 後始末が新規に置いたファイルまで消してしまうためで、再起動すれば
        # 保留は処理済みになってから入れ直せる。別種別の保留だけなら進める
        # （後始末はその種別のファイルしか触らない）。
        pending = self._read_pending_marker()
        if pending is not None:
            pending_kinds = self._pending_kinds(pending)
            if pending_kinds is None or kind in pending_kinds:
                log("install aborted: a pending uninstall cleanup must finish first "
                    "(restart the app, then retry)", "error",
                    key="Runtime_Install_Aborted",
                    args={"detail": "pending uninstall cleanup; restart first"})
                return False
        total = spec_total_bytes(spec, kind) or 0
        done = 0

        def bump(n: int) -> None:
            nonlocal done
            done += n
            if progress_cb:
                progress_cb(done, total)

        try:
            # Deliberately NOT wiping staging here (unlike earlier versions of this
            # method): the original design (docs/260910_gpu_acceleration_options.md)
            # intended downloads to be resumable like the model downloader, but that
            # got dropped during implementation. Keeping whatever a prior failed/
            # cancelled attempt already downloaded lets a retry resume instead of
            # re-fetching the ~2GB total from zero - see _download()'s Range-header
            # logic and _fetch_wheel()'s "already extracted" skip.
            self._staging.mkdir(parents=True, exist_ok=True)
            planned: list[_Planned] = []

            for item in sub.get("direct", []):
                if stop():
                    raise _Stopped("stopped")
                planned.append(self._fetch_direct(item, log, stop, bump))

            for item in sub.get("wheels", []):
                if stop():
                    raise _Stopped("stopped")
                planned.extend(self._fetch_wheel(item, log, stop, bump))

            if not planned:
                raise GpuRuntimeError("gpu_components.json produced no files")

            # REQ-9.5 / R10-2: staging は名前だけで場所を分けないため、同じ name が
            # 2 回現れると取り違える。計画段階で重複を拒否する。
            seen: dict[str, str] = {}
            for item in planned:
                previous = seen.get(item.name)
                if previous is not None:
                    raise GpuRuntimeError(
                        f"duplicate file name {item.name!r} in gpu_components.json")
                seen[item.name] = item.location

            self._place(planned, log)
            self._write_manifest(spec, planned, kind)
            self._reset_staging(remove_only=True)  # success: nothing left to resume
            log("GPU components installed; restart to enable GPU inference",
                key="Runtime_Installed_Restart")
            return True
        except _Stopped:
            log("download cancelled; a retry will resume from where this left off", "warn",
                key="Runtime_Cancelled_Resumable")
            return False
        except GpuRuntimeError as exc:
            log(f"install aborted: {exc}", "error",
                key="Runtime_Install_Aborted", args={"detail": str(exc)})
            return False
        except Exception as exc:  # noqa: BLE001 - network / zip / io
            log(f"install failed: {exc!r}", "error",
                key="Runtime_Install_Failed", args={"detail": repr(exc)})
            return False

    def uninstall(self, kind: str | None = None) -> None:
        """gpu_runtime/ と capi に置いた provider DLL を消す（破損時の作り直し用）。

        kind を渡した場合はその種別のファイルだけを消し、他種別の
        コンポーネントとmanifestエントリを残す。kind=None は従来どおり全体を消す。

        稼働中にロード済みのコア（DirectML版 onnxruntime.dll 等）は unlink
        できない。この場合に manifest だけ消すと「いつ復元すべきか」を示す
        記録ごと消えて孤児化するため、失敗したファイルと対象種別を
        ``uninstall_pending.json`` に残し、後始末（原本復元＋ファイル削除＋
        manifest更新）を次回起動の ``prepare_runtime`` に委ねる。その間
        manifestとgpu_runtime/側ファイルは残す（再ミラーで上書きされないよう
        prepare側が先に保留を処理する）。なお .bak は版スタンプ付きで、現在と
        同じ版の原本だと保証できる場合にだけ復元する（古い .bak で ORTを壊さない）。
        """
        capi_names: list[str] = []
        manifest = self._root / _MANIFEST_NAME
        data: dict = {}
        try:
            loaded = json.loads(manifest.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, ValueError):
            data = {}
        _kinds = data.get("kinds")
        kinds_data: dict = _kinds if isinstance(_kinds, dict) else {}
        target_files: list[dict] = []
        _synthesized = False
        if not data:
            # manifest不在/破損でも掃除できるようにする。ただし種別限定のuninstallでは
            # その種別に帰属するファイルだけを対象にし、他種別を巻き込まない
            # （帰属不明ファイルは触らない。全体uninstallのときだけ全件を対象にする）。
            try:
                _root_names = [p_.name for p_ in self._root.iterdir()
                               if p_.is_file() and p_.name not in (_MANIFEST_NAME, _PENDING_UNINSTALL_NAME)
                               and _is_safe_filename(p_.name)]
            except OSError:
                _root_names = []
            if kind is not None:
                _root_names = [n for n in _root_names if _kind_for_component_name(n) == kind]
            if _root_names:
                _synthesized = True
                data = {"files": [{"name": n,
                                   "location": "capi" if (
                                       n == "onnxruntime.dll"
                                       or n == "onnxruntime_pybind11_state.pyd"
                                       or n.startswith("onnxruntime_providers_"))
                                   else "gpu_runtime"} for n in _root_names]}
        if kind is None or _synthesized:
            seen_names: set[str] = set()
            pool = list(data.get("files", []))
            for entry in kinds_data.values():
                if isinstance(entry, dict):
                    pool.extend(entry.get("files", []))
            for e_item in pool:
                if isinstance(e_item, dict) and isinstance(e_item.get("name"), str) \
                        and e_item["name"] not in seen_names:
                    seen_names.add(e_item["name"])
                    target_files.append(e_item)
        else:
            entry = kinds_data.get(kind)
            if isinstance(entry, dict):
                target_files = [e for e in entry.get("files", []) if isinstance(e, dict)]
            elif (data.get("kind") or "cuda") == kind:
                target_files = [e for e in data.get("files", []) if isinstance(e, dict)]
            else:
                log_dbg(f"gpu_runtime: uninstall({kind}) skipped; no such component installed")
                return
        capi_names = [e["name"] for e in target_files
                      if e.get("location") == "capi" and e.get("name")]
        failed: list[str] = []
        if self._capi is not None:
            for name in capi_names:
                if not _is_safe_filename(name):
                    log_dbg(f"gpu_runtime: uninstall skipping unsafe capi entry {name!r}")
                    continue
                dst = self._capi / name
                backup = dst.with_name(dst.name + ".bak")
                own_copy = self._root / name
                try:
                    if dst.is_file():
                        if not own_copy.is_file():
                            log_dbg(f"gpu_runtime: cannot prove ownership of {name}; leaving it")
                            continue
                        dst_hash = calculate_sha256(dst, 65536)
                        own_hash = calculate_sha256(own_copy, 65536)
                        ours = (dst.stat().st_size == own_copy.stat().st_size
                                and bool(dst_hash) and dst_hash == own_hash)
                        if not ours:
                            log_dbg(f"gpu_runtime: {name} was replaced by something else; leaving it")
                            continue
                        # 復元する .bak が現行版の原本だと保証できない場合は、
                        # 消してから詰むより「触らない＋保留」を選ぶ。
                        if backup.is_file() and not _backup_usable(
                                backup, self.ort_module if self.ort_module is not None else _ORT_SENTINEL):
                            log_dbg(f"gpu_runtime: backup for {name} is stale/unstamped; "
                                    "deferring uninstall to next launch")
                            failed.append(name)
                            continue
                        if name in _REQUIRED_CAPI_FILES and not backup.is_file():
                            # コアDLLとPythonバインディングは .bak 無しで消すと
                            # 復元先が無く import 不能になる。provider DLL と違い、
                            # 消さず保留に回す（後始末でも同じ扱い）。
                            log_dbg(f"gpu_runtime: no backup for {name}; "
                                    "deferring uninstall to next launch")
                            failed.append(name)
                            continue
                        dst.unlink(missing_ok=True)
                    if backup.is_file():
                        os.replace(backup, dst)
                        stamp = backup.with_name(backup.name + ".version")
                        try:
                            stamp.unlink(missing_ok=True)
                        except OSError:
                            pass
                        log_dbg(f"gpu_runtime: restored the pre-existing {name} from backup")
                except OSError as exc:
                    log_dbg(f"gpu_runtime: could not restore {name} ({exc!r})")
                    failed.append(name)
        if failed:
            # 後始末は次回起動（prepare_runtime冒頭）へ委ねる。manifestと
            # gpu_runtime/側ファイルは残し、記録（marker）だけを置く。
            try:
                self._write_pending_marker(
                    kind,
                    [e["name"] for e in target_files
                     if isinstance(e.get("name"), str) and _is_safe_filename(e["name"])],
                    failed)
            except OSError as exc:
                log_dbg(f"gpu_runtime: could not record pending uninstall ({exc!r})")
            log_dbg(f"gpu_runtime: uninstall deferred for {failed}; will finish on next launch")
            return
        # 失敗が無かった分だけ、従来どおり後始末する。復元/削除済みファイルの
        # スタンプ残骸があれば消す。
        for name in capi_names:
            if _is_safe_filename(name) and self._capi is not None:
                stamp = self._capi / (name + ".bak.version")
                try:
                    stamp.unlink(missing_ok=True)
                except OSError:
                    pass
        if kind is None:
            shutil.rmtree(self._root, ignore_errors=True)
            if self._root.exists():
                # 消しきれなかったまま manifest だけ消える形にしない: 失敗を記録し、
                # manifestを残して「壊れたまま」であることを正直に保つ。
                log_dbg("gpu_runtime: uninstall could not remove gpu_runtime/ completely; "
                        "leaving the manifest in place")
            return
        # 種別を限定した場合はその種別のファイルとエントリだけを落とす。
        # root側ファイルの削除失敗は握り潰さない: manifestだけ先に消えると
        # 孤児ファイルが残り、修復プロンプトが毎回出るループになる。
        _root_failures: list[str] = []
        for e_item in target_files:
            name = e_item.get("name")
            if name and _is_safe_filename(name):
                try:
                    (self._root / name).unlink(missing_ok=True)
                except OSError as exc:
                    _root_failures.append(name)
                    log_dbg(f"gpu_runtime: could not delete {(self._root / name)} ({exc!r})")
        if _root_failures:
            log_dbg(f"gpu_runtime: uninstall({kind}) incomplete for {_root_failures}; "
                    "manifest left in place")
            return
        remaining = {k: v for k, v in kinds_data.items() if k != kind}
        if not remaining:
            try:
                manifest.unlink(missing_ok=True)
            except OSError:
                pass
            return
        first_kind = next(iter(remaining))
        first_entry = remaining[first_kind]
        payload = {
            "schema": SCHEMA,
            "kind": first_kind,
            "ort_version": first_entry.get("ort_version", data.get("ort_version", "")),
            "files": first_entry.get("files", []),
            "kinds": remaining,
        }
        try:
            tmp = self._root / (_MANIFEST_NAME + ".part")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, manifest)
        except OSError:
            pass

    # -- internals ------------------------------------------------------

    def _reset_staging(self, *, remove_only: bool = False) -> None:
        shutil.rmtree(self._staging, ignore_errors=True)
        if not remove_only:
            self._staging.mkdir(parents=True, exist_ok=True)

    def _fetch_direct(self, item: Any, log: LogCb, stop: StopCb,
                      bump: Callable[[int], None]) -> _Planned:
        if not isinstance(item, dict):
            raise GpuRuntimeError("invalid 'direct' entry")
        name = item.get("name")
        url = item.get("url")
        if not name or not url:
            raise GpuRuntimeError("'direct' entry needs name and url")
        if not _is_safe_filename(name):
            raise GpuRuntimeError(f"unsafe direct name {name!r}")
        if not _is_allowed_component_name(name):
            raise GpuRuntimeError(f"direct entry is not a DLL/pyd: {name!r}")
        if not _is_https_url(url):
            raise GpuRuntimeError(f"direct entry requires HTTPS: {url!r}")
        location = item.get("location", "gpu_runtime")
        if location not in ("gpu_runtime", "capi"):
            raise GpuRuntimeError(f"unknown location {location!r}")
        dest = self._staging / name
        log(f"downloading {name}", key="Runtime_Downloading", args={"name": name})
        self._download(url, dest, stop, bump)
        sha = self._verify(dest, item.get("sha256"), name)
        return _Planned(name=name, staged=dest, location=location, sha256=sha)

    @staticmethod
    def _parse_wheel_members(members: list) -> list[tuple[str, str, str]]:
        """Validates a wheels[].members list, returns [(arcname, out_name, location), ...].

        Split out of `_fetch_wheel` so the resume skip-check below and the actual
        extraction loop share one validated parse instead of drifting apart.
        """
        parsed: list[tuple[str, str, str]] = []
        for member in members:
            if not isinstance(member, dict):
                raise GpuRuntimeError("invalid wheel member")
            arcname = member.get("arcname")
            if not isinstance(arcname, str) or not arcname:
                raise GpuRuntimeError("wheel member needs string arcname")
            out_name = member.get("name") or _basename(arcname)
            if not out_name:
                raise GpuRuntimeError("wheel member needs arcname")
            if not _is_safe_filename(out_name):
                raise GpuRuntimeError(f"unsafe member name {out_name!r}")
            if not _is_allowed_component_name(out_name):
                raise GpuRuntimeError(f"wheel member is not a DLL/pyd: {out_name!r}")
            location = member.get("location", "gpu_runtime")
            if location not in ("gpu_runtime", "capi"):
                raise GpuRuntimeError(f"unknown member location {location!r}")
            parsed.append((arcname, out_name, location))
        return parsed

    def _fetch_wheel(self, item: Any, log: LogCb, stop: StopCb,
                     bump: Callable[[int], None]) -> list[_Planned]:
        if not isinstance(item, dict):
            raise GpuRuntimeError("invalid 'wheels' entry")
        url = item.get("url")
        members = item.get("members")
        if not url or not isinstance(members, list) or not members:
            raise GpuRuntimeError("'wheels' entry needs url and members[]")
        if not _is_https_url(url):
            raise GpuRuntimeError(f"wheels entry requires HTTPS: {url!r}")
        parsed = self._parse_wheel_members(members)

        # Resume: _download() below already skips the network entirely when the
        # .whl was fully fetched in a prior attempt (its own "dest already exists"
        # check). What it does NOT protect against is *extraction* itself being
        # interrupted (process killed mid-copyfileobj) - a member file existing in
        # staging does not mean its bytes are complete/correct (CodeRabbit review,
        # PR #23, confirmed: an earlier version of this function skipped re-extraction
        # whenever every member's output file merely existed, trusting bare
        # `is_file()` with no integrity check - a truncated file from an interrupted
        # extraction would then get placed and manifested as if verified).
        #
        # So: keep the .whl around (do NOT unlink it after extraction - only
        # install()'s success path clears staging) and unconditionally re-extract
        # every member on every call. This is cheap (local disk I/O once the wheel
        # itself is already downloaded+hash-verified) and makes the result correct
        # by construction every time: `open(staged, "wb")` always truncates and
        # rewrites the full member from scratch, so a stale/truncated leftover from
        # an interrupted earlier extraction is fully overwritten, never trusted.
        whl = self._staging / (_basename(url) or "component.whl")
        log(f"downloading {whl.name}", key="Runtime_Downloading",
            args={"name": whl.name})
        self._download(url, whl, stop, bump)
        self._verify(whl, item.get("sha256"), whl.name)

        out: list[_Planned] = []
        with zipfile.ZipFile(whl) as zf:
            names = set(zf.namelist())
            for arcname, out_name, location in parsed:
                if stop():
                    raise _Stopped("stopped")
                if arcname not in names:
                    raise GpuRuntimeError(f"{whl.name} has no member {arcname}")
                staged = self._staging / out_name
                with zf.open(arcname) as src, open(staged, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                out.append(_Planned(name=out_name, staged=staged, location=location,
                                    sha256=calculate_sha256(staged)))
        return out

    def _download(self, url: str, dest: Path, stop: StopCb, bump: Callable[[int], None]) -> None:
        """Fetches `url` into `dest`, resuming a partial `.part` from an earlier
        attempt when possible (matches the model downloader's Range-based resume;
        see `install()`'s docstring comment - staging is no longer wiped between
        attempts, so a `.part` file can genuinely survive to be resumed here).
        """
        part = dest.with_name(dest.name + ".part")
        if dest.is_file():
            # Already fully downloaded (and past this exact point) in an earlier
            # attempt. The URL is pinned per gpu_components.json, so identical bytes
            # are expected - skip the network round trip entirely. _verify() (called
            # right after this) still checks the hash and deletes+retries on mismatch,
            # so this can't let a corrupted file silently pass.
            bump(dest.stat().st_size)
            return
        downloaded = part.stat().st_size if part.is_file() else 0
        headers = {"Range": f"bytes={downloaded}-"} if downloaded else {}
        resp = self.http_get(url, headers=headers, stream=True, timeout=30)
        try:
            if downloaded > 0 and resp.status_code == 416:
                # The .part file already holds every byte the server has: most
                # likely, an earlier attempt finished writing it but was
                # interrupted before the os.replace() below ran. Requesting
                # bytes starting at that exact offset leaves nothing to send, so
                # the server correctly answers 416 Range Not Satisfiable -
                # raise_for_status() below would turn that into a hard failure
                # forever (every retry re-sends the same Range, gets the same
                # 416 back). Treat it as "already complete" instead and let
                # _verify() (run by the caller right after this returns) be the
                # actual correctness check (CodeRabbit review, PR #23).
                bump(downloaded)
                os.replace(part, dest)
                return
            resp.raise_for_status()
            resumed = downloaded > 0 and resp.status_code == 206
            if downloaded > 0 and not resumed:
                # Server returned 200 (ignored the Range request) instead of 206 -
                # can't safely append onto the partial file, so restart it clean.
                downloaded = 0
            if resumed:
                bump(downloaded)  # count what's already on disk toward progress
            with open(part, "ab" if resumed else "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if stop():
                        raise _Stopped("stopped")
                    if not chunk:
                        continue
                    f.write(chunk)
                    bump(len(chunk))
        finally:
            close = getattr(resp, "close", None)
            if callable(close):
                close()
        os.replace(part, dest)

    def _verify(self, path: Path, expected: Any, label: str) -> str:
        actual = calculate_sha256(path)
        if isinstance(expected, str) and expected and not expected.upper().startswith(SHA_PLACEHOLDER_PREFIX):
            if actual.lower() != expected.lower():
                # Delete rather than leave it in staging: _download() now treats an
                # existing dest file as "already fetched, skip" for resume purposes
                # (see below) - a corrupted file left in place would look permanently
                # "done" and never get re-fetched on retry.
                path.unlink(missing_ok=True)
                raise GpuRuntimeError(f"SHA-256 mismatch for {label}")
        else:
            log_dbg(f"gpu_runtime: {label} has no pinned SHA-256; skipping integrity check")
        return actual

    def _place(self, planned: list[_Planned], log: LogCb) -> None:
        # 全ファイルを常に gpu_runtime/ へ置く（location="capi" のものも含む）。
        # gpu_runtime/ が唯一の持ち出し可能な source of truth になり、コピーするだけで
        # 別ビルド/別マシンでも動くようにするため（Phase 4 で判明した「capi/ にしか
        # 無いファイルの存在まで求めると、コピーしただけでは『未整備』判定になる」
        # 問題への対応）。capi/ への複製は onnx_providers.preload_gpu_dlls() が
        # 毎起動 gpu_runtime/ を見て自動でやる（ONNX Runtime は provider DLL を自分と
        # 同じディレクトリからしか探さないため、capi/ への複製自体は避けられない）。
        for p in planned:
            try:
                self._root.mkdir(parents=True, exist_ok=True)
                os.replace(p.staged, self._root / p.name)
            except OSError as exc:
                raise GpuRuntimeError(f"cannot write {self._root / p.name}: {exc}") from exc
        log(f"placed {len(planned)} file(s)", key="Runtime_Placed_Files",
            args={"count": len(planned)})

    def _write_manifest(self, spec: dict, planned: list[_Planned], kind: str = "cuda") -> None:
        # 種別ごとに保持する: 既存manifestの他種別エントリを消さずに統合する。
        files = [{"name": p.name, "location": p.location, "sha256": p.sha256} for p in planned]
        kinds: dict = {}
        manifest_path = self._root / _MANIFEST_NAME
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and isinstance(existing.get("kinds"), dict):
                kinds = {k: v for k, v in existing["kinds"].items() if isinstance(v, dict)}
            if isinstance(existing, dict) and not kinds:
                # 旧形式（kinds無し）の他種別エントリを引き継ぐ。落とすと片種別だけが
                # 消えてしまう（移行時の脱落）。
                legacy_files = existing.get("files")
                legacy_kind = existing.get("kind") or "cuda"
                if isinstance(legacy_files, list) and legacy_files \
                        and isinstance(legacy_kind, str) and legacy_kind != kind:
                    kinds[legacy_kind] = {
                        "ort_version": existing.get("ort_version", ""),
                        "files": legacy_files,
                    }
        except (OSError, ValueError):
            kinds = {}
        kinds[kind] = {"ort_version": spec.get("ort_version", ""), "files": files}
        payload = {
            "schema": SCHEMA,
            "kind": kind,
            "ort_version": spec.get("ort_version", ""),
            "files": files,
            "kinds": kinds,
        }
        self._root.mkdir(parents=True, exist_ok=True)
        tmp = self._root / (_MANIFEST_NAME + ".part")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self._root / _MANIFEST_NAME)


def _is_safe_filename(name: Any) -> bool:
    """A single path component, no separators, no `.`/`..`/empty. Used for every
    filename that comes from a manifest/spec before it's joined onto a real path
    (download destination, capi/ placement, uninstall cleanup).

    `:` is rejected too (cubic review, PR #21, P1): on Windows, `pathlib`'s `/`
    treats a drive-qualified name like "C:evil.dll" as anchored, so
    `Path(root) / "C:evil.dll"` silently discards `root` entirely and resolves to
    `C:evil.dll` relative to the current directory on C: - completely escaping
    staging/capi/gpu_runtime. NTFS Alternate Data Stream names ("legit.dll:hide")
    also contain `:` and are blocked the same way.
    """
    return (isinstance(name, str) and name not in ("", ".", "..")
            and "/" not in name and "\\" not in name and ":" not in name)


def _basename(url: str | None) -> str:
    if not isinstance(url, str) or not url:
        return ""
    return url.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]


def _requests_get(url: str, *, headers: dict | None = None, stream: bool = True, timeout: int = 30):
    import requests

    return requests.get(url, headers=headers or {}, stream=stream, timeout=timeout)


__all__ = [
    "COMPONENT_SPEC_NAME", "GpuRuntimeError", "GpuRuntimeInstaller",
    "component_spec_path", "load_component_spec", "spec_total_bytes",
]
