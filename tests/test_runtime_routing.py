"""ランタイム振り分け（CUDA/DirectML/CPU）の単体テスト。"""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
