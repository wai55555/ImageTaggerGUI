"""ランタイム振り分け（CUDA/DirectML/CPU）の単体テスト。"""
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest

from tagger_engine import providers as prov


def test_route_from_vendor_ids():
    assert prov.route_from_vendor_ids([0x10DE]) == "cuda"
    assert prov.route_from_vendor_ids([0x1002, 0x8086]) == "directml"
    assert prov.route_from_vendor_ids([]) == "directml"
    assert prov.route_from_vendor_ids(None) == "directml"


def test_resolve_runtime_route_manual_overrides():
    assert prov.resolve_runtime_route("cuda", [0x1002]) == "cuda"
    assert prov.resolve_runtime_route("directml", [0x10DE]) == "directml"
    assert prov.resolve_runtime_route("cpu", [0x10DE]) == "cpu"
    assert prov.resolve_runtime_route("auto", [0x10DE]) == "cuda"
    assert prov.resolve_runtime_route("auto", [0x1002]) == "directml"
    assert prov.resolve_runtime_route("bogus", [0x10DE]) == "cuda"


def test_resolve_runtime_route_auto_uses_enumeration(monkeypatch):
    monkeypatch.setattr(prov, "enumerate_gpu_vendor_ids", lambda: [0x1002])
    assert prov.resolve_runtime_route("auto") == "directml"
    monkeypatch.setattr(prov, "enumerate_gpu_vendor_ids", lambda: None)
    assert prov.resolve_runtime_route("auto") == "directml"


class _FakeOrt:
    def __init__(self, available):
        self._available = available
        self.session_providers = None

    def get_available_providers(self):
        return list(self._available)

    def InferenceSession(self, model_path, sess_options=None, providers=None):
        self.session_providers = list(providers or [])
        if "DmlExecutionProvider" in self.session_providers and "FAIL_DML" in self._available:
            raise RuntimeError("dml session exploded")
        outer = self

        class _Sess:
            def get_providers(self):
                return outer.session_providers

        return _Sess()


def test_resolve_providers_directml_explicit(monkeypatch):
    ort = _FakeOrt(["DmlExecutionProvider", "CPUExecutionProvider"])
    assert prov.resolve_providers("directml", ort_module=ort) == [
        "DmlExecutionProvider", "CPUExecutionProvider"]


def test_resolve_providers_auto_amd_requires_ready_component(monkeypatch):
    ort = _FakeOrt(["DmlExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(prov, "gpu_runtime_ready", lambda *a, **k: False)
    assert prov.resolve_providers("auto", ort_module=ort) == ["CPUExecutionProvider"]
    monkeypatch.setattr(prov, "gpu_runtime_ready", lambda *a, **k: True)
    # auto では列挙結果で振り分けるため、列挙を差し替える。
    monkeypatch.setattr(prov, "enumerate_gpu_vendor_ids", lambda: [0x1002])
    assert prov.resolve_providers("auto", ort_module=ort) == [
        "DmlExecutionProvider", "CPUExecutionProvider"]


def test_make_session_directml_failure_falls_back_to_cpu(monkeypatch):
    ort = _FakeOrt(["DmlExecutionProvider", "CPUExecutionProvider", "FAIL_DML"])
    session = prov.make_session(Path("x.onnx"), prefer="directml", ort_module=ort)
    assert session.get_providers() == ["CPUExecutionProvider"]


def _wheel_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _load_gen_module(monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "gen_gpu_components",
        Path(__file__).resolve().parent.parent / "tools" / "gen_gpu_components.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_pypi_and_download(mod, monkeypatch, *, directml_missing=False):
    def fake_json(url):
        if "onnxruntime-directml" in url:
            if directml_missing:
                raise OSError("404")
            fname = "onnxruntime_directml-1.23.0-cp310-cp310-win_amd64.whl"
        elif "onnxruntime-gpu" in url:
            fname = "onnxruntime_gpu-1.23.0-cp310-cp310-win_amd64.whl"
        else:
            fname = url.rstrip("/").split("/")[-2] + "-1.0-py3-none-win_amd64.whl"
        return {"urls": [{"filename": fname, "url": f"https://example.invalid/{fname}",
                          "packagetype": "bdist_wheel", "digests": {"sha256": "0" * 64}}],
                "info": {"version": "1.0"}}

    def fake_download(url, cache_dir, *, expected_sha256=None):
        if "directml" in url:
            data = _wheel_bytes({
                "onnxruntime/capi/onnxruntime.dll": b"core-dml",
                "onnxruntime/capi/DirectML.dll": b"dml-dll",
            })
        elif "onnxruntime_gpu" in url:
            data = _wheel_bytes({
                "onnxruntime/capi/onnxruntime_providers_cuda.dll": b"cuda-dll",
            })
        else:
            data = _wheel_bytes({"nvidia/x/bin/runtime.dll": b"rt"})
        return data, hashlib.sha256(data).hexdigest(), len(data)

    monkeypatch.setattr(mod, "_pypi_json", fake_json)
    monkeypatch.setattr(mod, "_download_and_hash", fake_download)


def test_gen_manifest_both_kinds(monkeypatch):
    mod = _load_gen_module(monkeypatch)
    _fake_pypi_and_download(mod, monkeypatch)
    spec = mod.generate("1.23.0", "cp310", None)
    assert spec["ort_version"] == "1.23.0"
    assert spec["wheels"], "cuda wheels present"
    dml_wheels = spec["directml"]["wheels"]
    assert len(dml_wheels) == 1
    members = {m["name"]: m["location"] for m in dml_wheels[0]["members"]}
    assert members["onnxruntime.dll"] == "capi"
    assert members["DirectML.dll"] == "gpu_runtime"


def test_gen_manifest_directml_version_missing_is_detected(monkeypatch):
    mod = _load_gen_module(monkeypatch)
    _fake_pypi_and_download(mod, monkeypatch, directml_missing=True)
    with pytest.raises(SystemExit, match="directml"):
        mod.generate("9.9.9", "cp310", None, include_cuda=False)


def test_load_component_spec_validates_directml_section(tmp_path):
    import gpu_runtime

    def write_spec(directml_sha):
        payload = {
            "schema": 1, "ort_version": "1.23.0", "direct": [],
            "wheels": [{"url": "https://example.invalid/g.whl", "sha256": "a" * 64,
                        "bytes": 1, "members": [{"arcname": "x", "name": "p.dll",
                                                  "location": "capi"}]}],
            "directml": {"direct": [], "wheels": [
                {"url": "https://example.invalid/d.whl", "sha256": directml_sha,
                 "bytes": 1, "members": [{"arcname": "onnxruntime/capi/onnxruntime.dll",
                                            "name": "onnxruntime.dll", "location": "capi"}]}]},
        }
        (tmp_path / "gpu_components.json").write_text(json.dumps(payload), encoding="utf-8")

    write_spec("not-a-sha")
    assert gpu_runtime.load_component_spec(tmp_path) is None
    write_spec("b" * 64)
    assert gpu_runtime.load_component_spec(tmp_path) is not None


def test_installer_directml_kind_requires_directml_section(tmp_path):
    import gpu_runtime

    spec = {"schema": 1, "ort_version": "1.23.0", "direct": [], "wheels": []}
    installer = gpu_runtime.GpuRuntimeInstaller(base_dir=tmp_path)
    assert installer.install(spec, kind="directml") is False


def test_prompt_kind_for_device():
    assert prov.prompt_kind_for_device("cpu", [0x10DE], has_nvidia=True) is None
    assert prov.prompt_kind_for_device("cuda", None, has_nvidia=False) == "cuda"
    # 明示directmlは列挙に依らず提案する。
    assert prov.prompt_kind_for_device("directml", None, has_nvidia=False) == "directml"
    assert prov.prompt_kind_for_device("auto", [0x1002], has_nvidia=False) == "directml"
    assert prov.prompt_kind_for_device("auto", None, has_nvidia=False) is None
    assert prov.prompt_kind_for_device("auto", [0x10DE], has_nvidia=False) == "cuda"
    assert prov.prompt_kind_for_device("auto", None, has_nvidia=True) == "cuda"


def test_enumeration_is_cached_and_skipped_for_explicit(monkeypatch):
    calls = {"n": 0}

    class _Proc:
        returncode = 0
        stdout = "PCI\\VEN_1002&DEV_1234\n"

    def fake_run(*args, **kwargs):
        calls["n"] += 1
        assert kwargs.get("creationflags"), "CREATE_NO_WINDOW must be passed on Windows"
        return _Proc()

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(prov, "_vendor_ids_cache", prov._UNSET)
    if sys.platform.startswith("win"):
        first = prov.enumerate_gpu_vendor_ids()
        second = prov.enumerate_gpu_vendor_ids()
        assert first == second == [0x1002]
        assert calls["n"] == 1
    # 明示指定では列挙自体を呼ばない。
    monkeypatch.setattr(prov, "enumerate_gpu_vendor_ids",
                        lambda: (_ for _ in ()).throw(AssertionError("must not enumerate")))
    assert prov.resolve_runtime_route("directml") == "directml"
    assert prov.resolve_runtime_route("cpu") == "cpu"


def test_explicit_directml_unavailable_logs_reason(monkeypatch):
    logs: list[str] = []
    monkeypatch.setattr(prov, "_log_fn", lambda msg, *a, **k: logs.append(str(msg)))
    ort = _FakeOrt(["CPUExecutionProvider"])
    assert prov.resolve_providers("directml", ort_module=ort) == ["CPUExecutionProvider"]
    assert any("directml requested but falling back" in line for line in logs)


def _write_manifest(base: Path, payload: dict) -> None:
    root = base / "gpu_runtime"
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")


def test_read_ready_kind_check_without_ort_version(tmp_path):
    _write_manifest(tmp_path, {"schema": 1, "kind": "directml",
                               "files": [{"name": "onnxruntime.dll", "location": "capi"}]})
    (tmp_path / "gpu_runtime" / "onnxruntime.dll").write_bytes(b"core")
    # ort_version が無くても kind 不一致は弾かれる。
    assert prov._read_ready_files(tmp_path, kind="cuda") is None
    assert prov._read_ready_files(tmp_path, kind="directml") is not None


def test_installer_manifest_preserves_other_kind(tmp_path):
    import gpu_runtime

    installer = gpu_runtime.GpuRuntimeInstaller(base_dir=tmp_path)
    root = tmp_path / "gpu_runtime"
    root.mkdir(parents=True, exist_ok=True)
    (root / "onnxruntime_providers_cuda.dll").write_bytes(b"cuda")
    (root / "onnxruntime.dll").write_bytes(b"dmlcore")
    (root / "DirectML.dll").write_bytes(b"dml")
    planned_cuda = [gpu_runtime._Planned(name="onnxruntime_providers_cuda.dll",
                                         staged=root / "onnxruntime_providers_cuda.dll",
                                         location="capi", sha256="a" * 64)]
    planned_dml = [
        gpu_runtime._Planned(name="onnxruntime.dll", staged=root / "onnxruntime.dll",
                             location="capi", sha256="b" * 64),
        gpu_runtime._Planned(name="DirectML.dll", staged=root / "DirectML.dll",
                             location="gpu_runtime", sha256="c" * 64),
    ]
    installer._write_manifest({"ort_version": "1.23.0"}, planned_cuda, "cuda")
    installer._write_manifest({"ort_version": "1.23.0"}, planned_dml, "directml")
    data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert set(data["kinds"]) == {"cuda", "directml"}

    installer.uninstall(kind="directml")
    assert (root / "onnxruntime_providers_cuda.dll").is_file()
    assert not (root / "onnxruntime.dll").exists()
    data2 = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert set(data2["kinds"]) == {"cuda"}


def _prepare_runtime_subprocess(tmp_path: Path, *, preload_ort_first: bool) -> subprocess.CompletedProcess:
    site = tmp_path / "site"
    capi = site / "onnxruntime" / "capi"
    capi.mkdir(parents=True)
    (site / "onnxruntime" / "__init__.py").write_text("", encoding="utf-8")
    (capi / "onnxruntime.dll").write_bytes(b"old-core")
    base = tmp_path / "base"
    runtime = base / "gpu_runtime"
    runtime.mkdir(parents=True)
    (runtime / "onnxruntime.dll").write_bytes(b"new-dml-core")
    (runtime / "DirectML.dll").write_bytes(b"dml")
    (runtime / "manifest.json").write_text(json.dumps({
        "schema": 1, "kind": "directml", "ort_version": "1.23.0",
        "files": [{"name": "onnxruntime.dll", "location": "capi"},
                  {"name": "DirectML.dll", "location": "gpu_runtime"}],
    }), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(site) + os.pathsep + str(ROOT)
    first = "import onnxruntime\n" if preload_ort_first else ""
    code = (
        first
        + "from tagger_engine.providers import prepare_runtime\n"
        + f"print(prepare_runtime({str(base)!r}))\n"
    )
    return subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), env=env,
                          capture_output=True, text=True, timeout=120, check=False)


def test_prepare_runtime_swaps_core_before_ort_import(tmp_path):
    if not sys.platform.startswith("win"):
        pytest.skip("windows-only runtime swap")
    proc = _prepare_runtime_subprocess(tmp_path, preload_ort_first=False)
    assert proc.returncode == 0, proc.stderr
    assert "True" in proc.stdout
    capi_core = tmp_path / "site" / "onnxruntime" / "capi" / "onnxruntime.dll"
    assert capi_core.read_bytes() == b"new-dml-core"


def test_prepare_runtime_after_ort_import_fails(tmp_path):
    if not sys.platform.startswith("win"):
        pytest.skip("windows-only runtime swap")
    proc = _prepare_runtime_subprocess(tmp_path, preload_ort_first=True)
    assert proc.returncode == 0, proc.stderr
    assert "False" in proc.stdout
    # スタブ環境では実DLLがロードされていないためファイル置換自体は起きうるが、
    # ロード済みなら成功扱いにしない契約（戻り値False）だけをここで固定する。
