#!/usr/bin/env python3
"""Generate gpu_components.json for a release (Phase 3/4 of the GPU plan).

Cross-platform: it does NOT need onnxruntime-gpu installed - it pulls the exact
Windows wheels straight from PyPI, so it can run from WSL/Linux/macOS just as well
as from the Windows build box.

It writes a `wheels`-only manifest (CUDA set at top level, DirectML set under
the `directml` key, both pinned to the same ort_version):

  * onnxruntime-gpu  <pinned>  win_amd64 cp310 wheel
       -> extracts onnxruntime/capi/onnxruntime_providers_cuda.dll  (location: capi)
  * nvidia-*-cu12 latest win_amd64 wheels (see NVIDIA_PACKAGES below for which,
    and why - it's evidence-based, not "grab everything")
       -> extracts every */bin/*.dll except _EXCLUDED_DLL_NAMES  (location: gpu_runtime)

Every wheel's SHA-256 + size is pinned. The app downloads these same wheels at
runtime, re-verifies, and extracts the same members. Nothing is self-hosted;
PyPI / files.pythonhosted.org stays the distributor.

Do NOT commit the generated gpu_components.json - keep it release-local.
Re-check the NVIDIA wheel versions against the onnxruntime-gpu CUDA/cuDNN
baseline (1.23.x == CUDA 12.x + cuDNN 9) before publishing.

Usage:
    python tools/gen_gpu_components.py [--ort-version 1.23.2] [--python cp310]
                                       [--out gpu_components.json] [--cache-dir DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

SCHEMA = 1
_ROOT = Path(__file__).resolve().parents[1]

# cu12 runtime packages the ONNX Runtime CUDA EP actually needs. Evidence, not
# guesswork (2026-09-13):
#   - onnxruntime's own official extras_require for onnxruntime-gpu[cuda,cudnn]
#     (https://github.com/microsoft/onnxruntime/pull/23659) lists exactly:
#     cuda={nvrtc, cuda-runtime, cufft, curand}, cudnn={cudnn}. No cublas, no
#     cusparse there - cublas/nvjitlink come in transitively as nvidia-cudnn-cu12's
#     own dependencies (confirmed: a real `pip install` of the extras above pulled
#     in nvidia-nvjitlink-cu12 without it being requested).
#   - PyInstaller's dependency scan of the actual provider DLLs
#     (onnxruntime_providers_cuda.dll / onnxruntime_providers_tensorrt.dll) named
#     cudart64_12, cublasLt64_12, cublas64_12, cufft64_11, cudnn64_9 - never
#     cusparse.
#   - A real `pip install` of this exact set never pulled in nvidia-cusparse-cu12.
# So nvidia-cublas-cu12 stays here explicitly (this tool downloads each wheel
# independently rather than relying on pip's resolver to add it), and
# nvidia-cusparse-cu12 is dropped. Adjust if a future ORT/cuDNN release changes this.
NVIDIA_PACKAGES = [
    "nvidia-cudnn-cu12",
    "nvidia-cublas-cu12",
    "nvidia-cuda-runtime-cu12",
    "nvidia-cuda-nvrtc-cu12",
    "nvidia-cufft-cu12",
    "nvidia-curand-cu12",
    "nvidia-nvjitlink-cu12",
]
_PROVIDER_ARCNAME = "onnxruntime/capi/onnxruntime_providers_cuda.dll"
_DIRECTML_PROVIDER_ARCNAMES = (
    "onnxruntime/capi/onnxruntime.dll",
    "onnxruntime/capi/DirectML.dll",
    "onnxruntime/capi/onnxruntime_providers_shared.dll",
    "onnxruntime/capi/onnxruntime_pybind11_state.pyd",
)
# nvblas64_12.dll: NVBLAS is a standalone BLAS drop-in shim, not something
# onnxruntime/cuDNN load internally (absent from the PyInstaller dependency scan
# above). Excluded so it isn't downloaded/shipped for nothing.
_EXCLUDED_DLL_NAMES = {"nvblas64_12.dll"}


def _ort_version_from_requirements() -> str | None:
    try:
        txt = (_ROOT / "requirements.txt").read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(r"^\s*onnxruntime-gpu==([0-9][0-9.]*)\s*$", txt, re.MULTILINE)
    return m.group(1) if m else None


def _pypi_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.load(resp)


def _pick_wheel(files: list[dict], *, must_contain: tuple[str, ...] = ()) -> dict:
    for f in files:
        name = f.get("filename", "")
        if (f.get("packagetype") == "bdist_wheel" and name.endswith("-win_amd64.whl")
                and all(tok in name for tok in must_contain)):
            return f
    raise SystemExit(f"no matching win_amd64 wheel among {[f.get('filename') for f in files]}")


def _download_and_hash(url: str, cache_dir: Path | None, *,
                       expected_sha256: str | None = None) -> tuple[bytes, str, int]:
    """Return (wheel_bytes, sha256_hex, size). Caches by basename when cache_dir set.

    A cache hit is only trusted when its hash matches PyPI's published
    `expected_sha256` (cubic review, PR #21) - otherwise a stale/corrupted cached
    wheel would get re-recorded as "verified" in the generated manifest. On a
    mismatch the cache entry is refreshed from the network.
    """
    base = url.split("?", 1)[0].rsplit("/", 1)[-1]
    cached_path = cache_dir / base if cache_dir is not None else None
    if cached_path is not None and cached_path.is_file():
        data = cached_path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if expected_sha256 is None or sha.lower() == expected_sha256.lower():
            return data, sha, len(data)
        print(f"  (cache mismatch for {base}, re-downloading)")

    with urllib.request.urlopen(url, timeout=180) as resp:
        data = resp.read()
    sha = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and sha.lower() != expected_sha256.lower():
        raise SystemExit(f"SHA-256 mismatch downloading {url}: "
                         f"got {sha}, PyPI says {expected_sha256}")
    if cached_path is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached_path.write_bytes(data)
    return data, sha, len(data)


def _bin_dll_members(whl_bytes: bytes) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    with zipfile.ZipFile(io.BytesIO(whl_bytes)) as zf:
        for arc in zf.namelist():
            parts = arc.split("/")
            if (len(parts) >= 2 and parts[-2] == "bin" and arc.lower().endswith(".dll")
                    and parts[-1] not in _EXCLUDED_DLL_NAMES):
                out.append({"arcname": arc, "name": parts[-1], "location": "gpu_runtime"})
    return out



def _is_pinned_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def validate_installed_onnxruntime(ort_version: str | None) -> list[str]:
    """Require the GPU distribution itself to match the build pin."""
    from importlib import metadata

    if not ort_version:
        return ["pinned ort_version is unavailable"]
    try:
        installed = metadata.version("onnxruntime-gpu")
    except (ImportError, ValueError, TypeError):
        return ["onnxruntime-gpu distribution was not found"]
    if installed != ort_version:
        return [f"installed onnxruntime-gpu {installed!r} does not match pinned {ort_version!r}"]
    return []


def validate_spec(spec: object, ort_version: str | None = None) -> list[str]:
    """生成specの契約チェック。問題があれば文字列のリストを返す（空＝正常）。

    ビルド時ゲート（ImageTaggerGUI.spec）からも再利用する。存在だけでは
    種別欠落・版ずれ・未pinの空specが素通りしてしまうため、読み込み側
    （gpu_runtime.load_component_spec）と同等の契約をここでも検証する。
    """
    problems: list[str] = []
    if not isinstance(spec, dict):
        return ["spec is not a JSON object"]
    if spec.get("schema") != SCHEMA:
        problems.append(f"schema must be {SCHEMA}")
    version = spec.get("ort_version")
    if not isinstance(version, str) or not version.strip():
        problems.append("ort_version is missing")
    elif ort_version and version != ort_version:
        problems.append(f"ort_version {version!r} != pinned {ort_version!r}")

    def _check_member(label: str, item: object, seen: set[str], *,
                      require_arcname: bool) -> dict | None:
        if not isinstance(item, dict):
            problems.append(f"{label} member is not an object")
            return None
        name = item.get("name")
        arc = item.get("arcname")
        location = item.get("location")
        if not isinstance(name, str) or not name or "/" in name or "\\" in name:
            problems.append(f"{label} member has an unsafe name")
        # direct entries are standalone downloads identified by name/url; an
        # archive member is the only place where arcname is meaningful.
        if (require_arcname or arc is not None) and (
                not isinstance(arc, str) or not arc or arc.startswith("/")
                or ".." in Path(arc).parts):
            problems.append(f"{label} member has an unsafe arcname")
        if location not in ("capi", "gpu_runtime"):
            problems.append(f"{label} member has invalid location")
        if isinstance(name, str):
            if name in seen:
                problems.append(f"{label} member name {name!r} is duplicated")
            seen.add(name)
        return item if isinstance(item, dict) else None

    def _check_section(label: str, section: object, *, version: str | None) -> tuple[bool, list[dict]]:
        if section is None:
            return False, []
        if not isinstance(section, dict):
            problems.append(f"{label} section is not an object")
            return False, []
        direct = section.get("direct", [])
        wheels = section.get("wheels", [])
        if not isinstance(direct, list) or not isinstance(wheels, list):
            problems.append(f"{label} direct/wheels must be lists")
            return False, []
        if label == "directml" and not direct and not wheels:
            problems.append("directml section is empty")
        seen: set[str] = set()
        members: list[dict] = []
        for item in direct:
            if not isinstance(item, dict) or not item.get("url"):
                problems.append(f"{label} direct entry needs url")
                continue
            if not _is_pinned_sha256(item.get("sha256")):
                problems.append(f"{label} direct entry has no pinned sha256")
            member = _check_member(label, item, seen, require_arcname=False)
            if member is not None:
                members.append(member)
        for item in wheels:
            if not isinstance(item, dict) or not item.get("url"):
                problems.append(f"{label} wheel entry needs url")
                continue
            if not _is_pinned_sha256(item.get("sha256")):
                problems.append(f"{label} wheel entry has no pinned sha256")
            url = str(item.get("url"))
            base = url.rsplit("/", 1)[-1].lower()
            if version and base.startswith(("onnxruntime_gpu-", "onnxruntime_directml-")) \
                    and f"-{version}-" not in base:
                problems.append(f"{label} wheel URL does not match ort_version {version!r}")
            rows = item.get("members")
            if not isinstance(rows, list) or not rows:
                problems.append(f"{label} wheel entry needs members[]")
                continue
            for row in rows:
                member = _check_member(label, row, seen, require_arcname=True)
                if member is not None:
                    members.append(member)
        return bool(direct or wheels), members

    if ort_version is None:
        problems.append("pinned ort_version is unavailable")
    cuda_ok, cuda_members = _check_section(
        "cuda", {"direct": spec.get("direct", []), "wheels": spec.get("wheels", [])},
        version=version)
    dml_ok, dml_members = _check_section("directml", spec.get("directml"), version=version)
    if cuda_ok:
        provider = [m for m in cuda_members if m.get("name") == "onnxruntime_providers_cuda.dll"]
        if not provider or provider[0].get("location") != "capi":
            problems.append("cuda section needs onnxruntime_providers_cuda.dll at capi")
    if dml_ok:
        if not any(m.get("name") == "onnxruntime.dll" and m.get("location") == "capi"
                   for m in dml_members):
            problems.append("directml section needs onnxruntime.dll at capi")
        if not any(m.get("name") == "DirectML.dll" for m in dml_members):
            problems.append("directml section needs DirectML.dll")
        if not any(m.get("name") == "onnxruntime_pybind11_state.pyd"
                   and m.get("location") == "capi" for m in dml_members):
            problems.append("directml section needs onnxruntime_pybind11_state.pyd at capi")
        if not any(m.get("name") == "onnxruntime_providers_shared.dll"
                   and m.get("location") == "capi" for m in dml_members):
            problems.append("directml section needs onnxruntime_providers_shared.dll at capi")
    if not cuda_ok and not dml_ok:
        problems.append("no components for any kind (empty spec)")
    return problems

def generate(ort_version: str, python_tag: str, cache_dir: Path | None,
             *, include_cuda: bool = True, include_directml: bool = True) -> dict:
    """両種別のマニフェスト仕様を組み立てる（ネットワーク取得を含む）。

    DirectML 版に指定バージョンが実在しない場合は、どちら側が欠けているか
    を明示した SystemExit で止まる（ort_version 不一致の検出）。
    """
    wheels = []

    if include_cuda:
        # 1) onnxruntime-gpu -> onnxruntime_providers_cuda.dll into capi/
        meta = _pypi_json(f"https://pypi.org/pypi/onnxruntime-gpu/{ort_version}/json")
        f = _pick_wheel(meta["urls"], must_contain=(f"-{python_tag}-{python_tag}-",))
        print(f"  onnxruntime-gpu {ort_version}: {f['filename']}")
        data, sha, size = _download_and_hash(f["url"], cache_dir,
                                             expected_sha256=f.get("digests", {}).get("sha256"))
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            if _PROVIDER_ARCNAME not in zf.namelist():
                raise SystemExit(f"{f['filename']} has no {_PROVIDER_ARCNAME}")
        wheels.append({
            "url": f["url"], "sha256": sha, "bytes": size,
            "members": [{"arcname": _PROVIDER_ARCNAME,
                         "name": "onnxruntime_providers_cuda.dll", "location": "capi"}],
        })

        # 2) NVIDIA cu12 runtime -> every */bin/*.dll into gpu_runtime/
        for pkg in NVIDIA_PACKAGES:
            meta = _pypi_json(f"https://pypi.org/pypi/{pkg}/json")
            version = meta["info"]["version"]
            f = _pick_wheel(meta.get("urls", []))
            print(f"  {pkg} {version}: {f['filename']}")
            data, sha, size = _download_and_hash(f["url"], cache_dir,
                                                 expected_sha256=f.get("digests", {}).get("sha256"))
            members = _bin_dll_members(data)
            if not members:
                raise SystemExit(f"{pkg}: no */bin/*.dll members in wheel")
            wheels.append({"url": f["url"], "sha256": sha, "bytes": size, "members": members})

    spec: dict = {"schema": SCHEMA, "ort_version": ort_version, "direct": [], "wheels": wheels}

    if include_directml:
        # 3) onnxruntime-directml -> コアDLL（DML EP内蔵）と DirectML.dll。
        #    コアDLLはGPU版と共通でないため、コンポーネント側で差し替える。
        try:
            dmeta = _pypi_json(f"https://pypi.org/pypi/onnxruntime-directml/{ort_version}/json")
            dfiles = dmeta["urls"]
        except Exception as exc:
            raise SystemExit(
                f"onnxruntime-directml {ort_version} is not available on PyPI ({exc!r}); "
                f"align both packages to a version that exists for both") from exc
        f = _pick_wheel(dfiles, must_contain=(f"-{python_tag}-{python_tag}-",))
        print(f"  onnxruntime-directml {ort_version}: {f['filename']}")
        data, sha, size = _download_and_hash(f["url"], cache_dir,
                                             expected_sha256=f.get("digests", {}).get("sha256"))
        members = []
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for arc in _DIRECTML_PROVIDER_ARCNAMES:
                if arc not in zf.namelist():
                    raise SystemExit(f"{f['filename']} has no {arc}")
                members.append({
                    "arcname": arc,
                    "name": Path(arc).name,
                    "location": ("capi" if arc.endswith(("onnxruntime.dll",
                                                       "onnxruntime_providers_shared.dll",
                                                       ".pyd"))
                                 else "gpu_runtime"),
                })
        spec["directml"] = {"direct": [], "wheels": [
            {"url": f["url"], "sha256": sha, "bytes": size, "members": members},
        ]}

    return spec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ort-version", default=_ort_version_from_requirements(),
                    help="onnxruntime version pinned for both variants (default: parsed from requirements.txt)")
    ap.add_argument("--python", default="cp310",
                    help="CPython tag of the frozen build (default cp310)")
    ap.add_argument("--out", default=str(_ROOT / "gpu_components.json"))
    ap.add_argument("--cache-dir", default=None,
                    help="keep downloaded wheels here (lets you validate install offline)")
    ap.add_argument("--cuda-only", action="store_true", help="skip the DirectML component")
    ap.add_argument("--directml-only", action="store_true", help="skip the CUDA component")
    args = ap.parse_args()
    if not args.ort_version:
        ap.error("--ort-version is required (requirements.txt had no onnxruntime-gpu== pin)")
    cache = Path(args.cache_dir) if args.cache_dir else None

    spec = generate(
        args.ort_version, args.python, cache,
        include_cuda=not args.directml_only,
        include_directml=not args.cuda_only,
    )
    _problems = validate_spec(spec, args.ort_version)
    if _problems:
        ap.error("generated spec failed validation: " + "; ".join(_problems))
    Path(args.out).write_text(json.dumps(spec, indent=2), encoding="utf-8")
    all_wheels = list(spec.get("wheels", [])) + list((spec.get("directml") or {}).get("wheels", []))
    total = sum(w["bytes"] for w in all_wheels)
    n_dll = sum(len(w["members"]) for w in all_wheels)
    print(f"\nwrote {args.out}: {len(all_wheels)} wheels, {n_dll} DLLs, "
          f"~{total / 1024 / 1024:.0f} MB total download")
    print("Do NOT commit gpu_components.json.")


if __name__ == "__main__":
    main()
