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


def test_resolve_runtime_route_manual_overrides(monkeypatch):
    # auto の判定は実機の NVIDIA 有無に依るため、ベンダー列挙の検証として固定する。
    monkeypatch.setattr(prov, "has_nvidia_gpu", lambda: False)
    assert prov.resolve_runtime_route("cuda", [0x1002]) == "cuda"
    assert prov.resolve_runtime_route("directml", [0x10DE]) == "directml"
    assert prov.resolve_runtime_route("cpu", [0x10DE]) == "cpu"
    assert prov.resolve_runtime_route("auto", [0x10DE]) == "cuda"
    assert prov.resolve_runtime_route("auto", [0x1002]) == "directml"
    assert prov.resolve_runtime_route("bogus", [0x10DE]) == "cuda"


def test_resolve_runtime_route_auto_uses_enumeration(monkeypatch):
    monkeypatch.setattr(prov, "has_nvidia_gpu", lambda: False)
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
        ("DmlExecutionProvider", {"performance_preference": "high_performance"}),
        ("DmlExecutionProvider", {"device_id": 0}),
        "CPUExecutionProvider",
    ]


def test_resolve_providers_auto_amd_requires_ready_component(monkeypatch):
    ort = _FakeOrt(["DmlExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(prov, "gpu_runtime_ready", lambda *a, **k: False)
    assert prov.resolve_providers("auto", ort_module=ort) == ["CPUExecutionProvider"]
    monkeypatch.setattr(prov, "gpu_runtime_ready", lambda *a, **k: True)
    # auto では列挙結果で振り分けるため、列挙を差し替える。
    monkeypatch.setattr(prov, "has_nvidia_gpu", lambda: False)
    monkeypatch.setattr(prov, "enumerate_gpu_vendor_ids", lambda: [0x1002])
    assert prov.resolve_providers("auto", ort_module=ort) == [
        ("DmlExecutionProvider", {"performance_preference": "high_performance"}),
        ("DmlExecutionProvider", {"device_id": 0}),
        "CPUExecutionProvider",
    ]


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
                "onnxruntime/capi/onnxruntime_providers_shared.dll": b"shared-dml",
                "onnxruntime/capi/onnxruntime_pybind11_state.pyd": b"pyd-dml",
            })
        elif "onnxruntime_gpu" in url:
            data = _wheel_bytes({
                "onnxruntime/capi/onnxruntime_providers_cuda.dll": b"cuda-dll",
            })
        else:
            pkg = url.rsplit("/", 1)[-1].split("-1.0")[0]
            data = _wheel_bytes({f"nvidia/{pkg}/bin/{pkg}.dll": b"rt"})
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
    assert members["onnxruntime_pybind11_state.pyd"] == "capi"
    assert members["onnxruntime_providers_shared.dll"] == "capi"
    assert all(m.get("location") for m in spec["wheels"][1]["members"])
    assert mod.validate_spec(spec, "1.23.0") == []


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
    monkeypatch.setattr(prov, "_VENDOR_IDS_CACHE", prov._UNSET)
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
    # 旧形式で版が欠落するmanifestは使わない（dev側の厳格化をマージで取り込んだ）。
    assert prov._read_ready_files(tmp_path, kind="cuda") is None
    assert prov._read_ready_files(tmp_path, kind="directml") is None
    # 版が揃えば kind 不一致だけが弾かれる。
    _write_manifest(tmp_path, {"schema": 1, "kind": "directml", "ort_version": "1.23.0",
                               "files": [{"name": "onnxruntime.dll", "location": "capi"},
                                         {"name": "onnxruntime_pybind11_state.pyd", "location": "capi"},
                                         {"name": "onnxruntime_providers_shared.dll", "location": "capi"},
                                         {"name": "DirectML.dll", "location": "gpu_runtime"}]})
    for n in ("onnxruntime_pybind11_state.pyd", "onnxruntime_providers_shared.dll", "DirectML.dll"):
        (tmp_path / "gpu_runtime" / n).write_bytes(b"x")

    class _FakeOrt:
        __version__ = "1.23.0"

    assert prov._read_ready_files(tmp_path, kind="cuda", ort_module=_FakeOrt()) is None
    assert prov._read_ready_files(tmp_path, kind="directml", ort_module=_FakeOrt()) is not None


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
    (capi / "onnxruntime_pybind11_state.pyd").write_bytes(b"old-pyd")
    (capi / "onnxruntime_providers_shared.dll").write_bytes(b"old-shared")
    base = tmp_path / "base"
    runtime = base / "gpu_runtime"
    runtime.mkdir(parents=True)
    (runtime / "onnxruntime.dll").write_bytes(b"new-dml-core")
    (runtime / "onnxruntime_pybind11_state.pyd").write_bytes(b"new-dml-pyd")
    (runtime / "onnxruntime_providers_shared.dll").write_bytes(b"new-dml-shared")
    (runtime / "DirectML.dll").write_bytes(b"dml")
    (runtime / "manifest.json").write_text(json.dumps({
        "schema": 1, "kind": "directml", "ort_version": "1.23.0",
        "files": [{"name": "onnxruntime.dll", "location": "capi"},
                  {"name": "onnxruntime_pybind11_state.pyd", "location": "capi"},
                  {"name": "onnxruntime_providers_shared.dll", "location": "capi"},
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


# --- 第2回レビュー指摘（prepare の種別連動・版ロック・コア復元・保留） ------

def _two_kind_manifest(base: Path) -> Path:
    root = base / "gpu_runtime"
    root.mkdir(parents=True, exist_ok=True)
    (root / "onnxruntime.dll").write_bytes(b"dml-core")
    (root / "onnxruntime_pybind11_state.pyd").write_bytes(b"dml-pyd")
    (root / "onnxruntime_providers_shared.dll").write_bytes(b"dml-shared")
    (root / "DirectML.dll").write_bytes(b"dml")
    (root / "onnxruntime_providers_cuda.dll").write_bytes(b"cuda-prov")
    payload = {
        "schema": 1, "kind": "cuda", "ort_version": "1.23.0",
        "files": [{"name": "onnxruntime_providers_cuda.dll", "location": "capi"}],
        "kinds": {
            "cuda": {"ort_version": "1.23.0",
                     "files": [{"name": "onnxruntime_providers_cuda.dll", "location": "capi"}]},
            "directml": {"ort_version": "1.23.0",
                         "files": [{"name": "onnxruntime.dll", "location": "capi"},
                                   {"name": "onnxruntime_pybind11_state.pyd", "location": "capi"},
                                   {"name": "onnxruntime_providers_shared.dll", "location": "capi"},
                                   {"name": "DirectML.dll", "location": "gpu_runtime"}]},
        },
    }
    (root / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    return root


def _fake_capi_env(tmp_path, monkeypatch):
    capi = tmp_path / "site" / "onnxruntime" / "capi"
    capi.mkdir(parents=True)
    (capi / "onnxruntime.dll").write_bytes(b"orig-core")
    (capi / "onnxruntime_pybind11_state.pyd").write_bytes(b"orig-pyd")
    (capi / "onnxruntime_providers_shared.dll").write_bytes(b"orig-shared")
    monkeypatch.setattr(prov, "capi_dir", lambda *a, **k: capi)
    monkeypatch.setattr(prov, "_ort_loaded", lambda: False)
    monkeypatch.setattr(prov, "_installed_ort_version", lambda *a, **k: "1.23.0")
    monkeypatch.setattr(prov, "_directml_core_prepared", False)
    monkeypatch.setattr(prov, "_prepared_device", None)
    return capi


def test_prepare_switches_target_kind_and_restores_core(tmp_path, monkeypatch):
    """両種別保持時も、設定値で差し替え対象とコア復元が切り替わる（#2）。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)

    assert prov.prepare_runtime(tmp_path, device="directml") is True
    assert (capi / "onnxruntime.dll").read_bytes() == b"dml-core"
    bak = capi / "onnxruntime.dll.bak"
    assert bak.read_bytes() == b"orig-core"
    assert (capi / "onnxruntime.dll.bak.version").read_text(encoding="utf-8") == "1.23.0"

    # cuda へ切り替えると DirectML コアは原本へ戻り、CUDA provider がミラーされる。
    assert prov.prepare_runtime(tmp_path, device="cuda") is True
    assert (capi / "onnxruntime.dll").read_bytes() == b"orig-core"
    assert not bak.exists()
    assert (capi / "onnxruntime_pybind11_state.pyd").read_bytes() == b"orig-pyd"
    assert (capi / "onnxruntime_providers_shared.dll").read_bytes() == b"orig-shared"
    assert (capi / "onnxruntime_providers_cuda.dll").read_bytes() == b"cuda-prov"
    assert prov.prepare_failure_reason() is None


def test_prepare_version_lock_blocks_old_core_before_import(tmp_path, monkeypatch):
    """manifest の版がインストール版と食い違う旧コアは、import 前でも差し替えない（#4）。"""
    root = _two_kind_manifest(tmp_path)
    data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    data["kinds"]["directml"]["ort_version"] = "0.0.1"
    data["ort_version"] = "1.23.0"
    (root / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    capi = _fake_capi_env(tmp_path, monkeypatch)

    assert prov.prepare_runtime(tmp_path, device="directml") is False
    assert (capi / "onnxruntime.dll").read_bytes() == b"orig-core"
    reason = prov.prepare_failure_reason()
    assert reason and "different onnxruntime version" in reason


def test_gpu_runtime_partial_is_per_kind(tmp_path, monkeypatch):
    """他種別が正常でも対象種別が未導入なら partial でない（#9）。"""
    monkeypatch.setattr(prov, "_installed_ort_version", lambda *a, **k: "1.23.0")
    root = _two_kind_manifest(tmp_path)
    assert prov.gpu_runtime_ready(tmp_path, provider_name="CUDAExecutionProvider") is True
    assert prov.gpu_runtime_partial(tmp_path, kind="cuda") is False
    assert prov.gpu_runtime_partial(tmp_path, kind="directml") is False

    # cuda側を壊すと cuda だけ partial になり、directml は巻き込まれない。
    (root / "onnxruntime_providers_cuda.dll").unlink()
    assert prov.gpu_runtime_partial(tmp_path, kind="cuda") is True
    assert prov.gpu_runtime_partial(tmp_path, kind="directml") is False


def test_uninstall_defers_when_backup_stale_and_next_launch_finishes(tmp_path, monkeypatch):
    """古い .bak しか無いアンインストールは保留され、次回起動で後始末される（#6）。"""
    import gpu_runtime

    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)

    class _FakeOrt:
        __version__ = "1.23.0"

        def __init__(self, capi_dir_path):
            self.__file__ = str(capi_dir_path.parent / "__init__.py")

    fake = _FakeOrt(capi)
    # DirectMLコアを差し替え済みの状態（capi側=ours、.bak は古い版スタンプ）
    (capi / "onnxruntime.dll").write_bytes(b"dml-core")
    (capi / "onnxruntime.dll.bak").write_bytes(b"ancient-core")
    (capi / "onnxruntime.dll.bak.version").write_text("0.0.1", encoding="utf-8")

    installer = gpu_runtime.GpuRuntimeInstaller(base_dir=tmp_path, ort_module=fake)
    installer.uninstall(kind="directml")

    root = tmp_path / "gpu_runtime"
    marker = root / "uninstall_pending.json"
    assert marker.is_file(), "後始末の記録が残る"
    assert (root / "manifest.json").is_file(), "manifest は保留中消さない"
    assert (root / "onnxruntime.dll").is_file(), "gpu_runtime側も保留中残す"
    assert (capi / "onnxruntime.dll").read_bytes() == b"dml-core"

    # 次回起動: .bak が使えない（stale）場合は、我々の差し替えコアを残したまま
    # 後始末だけ完了させ、理由を記録してこの起動だけ失敗を返す（#3回復路）。
    # marker は消えるので次回起動は詰まらない。
    assert prov.prepare_runtime(tmp_path, device="cpu") is False
    assert not marker.exists()
    assert not (capi / "onnxruntime.dll.bak").exists()
    assert not (root / "onnxruntime.dll").exists()
    assert (capi / "onnxruntime.dll").read_bytes() == b"dml-core"  # コア自体は残置
    assert "left in place" in (prov.prepare_failure_reason() or "")
    data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert set(data["kinds"]) == {"cuda"}

    # 次の起動では marker が無いので通常どおり進む（回復路が開いている）。
    # 残置コアの素性記録により、cpu起動でも「.bak無し」として理由が残り続ける（#1）。
    assert prov.prepare_runtime(tmp_path, device="cpu") is False
    assert "no backup" in (prov.prepare_failure_reason() or "")


def test_preload_default_directml_prepares_without_importing_ort(tmp_path, monkeypatch):
    """公開API（モジュール指定なし）でも、ORTをロードせずにDirectML化できる（#3）。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    loaded_before = "onnxruntime" in sys.modules

    assert prov.preload_gpu_dlls(tmp_path, device="directml") is True
    assert (capi / "onnxruntime.dll").read_bytes() == b"dml-core"
    assert ("onnxruntime" in sys.modules) == loaded_before or loaded_before


def test_installed_ort_version_parses_init_without_import(tmp_path, monkeypatch):
    """版ロック用の版取得は import せず __init__.py から読める（#4）。"""
    pkg = tmp_path / "site" / "onnxruntime"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text('__version__ = "9.8.7"\n', encoding="utf-8")
    monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    import importlib

    importlib.invalidate_caches()
    assert prov._installed_ort_version() == "9.8.7"


def test_prepare_not_ready_still_restores_original_core(tmp_path, monkeypatch):
    """対象種別が ready でなくても、残った差し替えコアは原本へ戻す（#1）。"""
    root = _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (root / "DirectML.dll").unlink()  # directml は不完全になる
    (capi / "onnxruntime.dll").write_bytes(b"dml-core")
    (capi / "onnxruntime.dll.bak").write_bytes(b"orig-core")
    (capi / "onnxruntime.dll.bak.version").write_text("1.23.0", encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="directml") is False
    assert (capi / "onnxruntime.dll").read_bytes() == b"orig-core"
    assert not (capi / "onnxruntime.dll.bak").exists()


def test_install_refused_while_same_kind_uninstall_pending(tmp_path):
    """保留中アンインストールがある種別への再インストールは止める（#2）。"""
    import gpu_runtime

    root = tmp_path / "gpu_runtime"
    root.mkdir(parents=True)
    (root / "uninstall_pending.json").write_text(
        json.dumps({"kinds": ["directml"], "files": ["onnxruntime.dll"],
                    "capi": ["onnxruntime.dll"]}), encoding="utf-8")
    logs: list[str] = []
    installer = gpu_runtime.GpuRuntimeInstaller(base_dir=tmp_path)
    spec = {"schema": 1, "ort_version": "1.23.0", "direct": [], "wheels": [],
            "directml": {"direct": [], "wheels": []}}
    assert installer.install(
        spec, kind="directml",
        log_cb=lambda m, *a, **k: logs.append(m)) is False
    assert any("pending uninstall" in m for m in logs)


def test_pending_marker_merges_kinds_instead_of_overwriting(tmp_path):
    """別種別の保留markerを上書きして孤児化しない（#2）。"""
    import gpu_runtime

    installer = gpu_runtime.GpuRuntimeInstaller(base_dir=tmp_path)
    installer._write_pending_marker("directml", ["onnxruntime.dll"], ["onnxruntime.dll"])
    installer._write_pending_marker("cuda", ["cudnn64_9.dll"], [])
    data = json.loads(
        (tmp_path / "gpu_runtime" / "uninstall_pending.json").read_text(encoding="utf-8"))
    assert set(data["kinds"]) == {"cuda", "directml"}
    assert set(data["files"]) == {"onnxruntime.dll", "cudnn64_9.dll"}


def test_mirror_rebacks_up_current_file_when_bak_is_stale(tmp_path, monkeypatch):
    """古い .bak があるままミラーしても、現在の原本を退避し直す（#4）。"""
    root = _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime_providers_cuda.dll").write_bytes(b"shipped-prov")
    (capi / "onnxruntime_providers_cuda.dll.bak").write_bytes(b"ancient-prov")
    (capi / "onnxruntime_providers_cuda.dll.bak.version").write_text(
        "0.0.1", encoding="utf-8")
    files = prov._read_ready_files(tmp_path, kind="cuda")
    assert files is not None

    prov._mirror_capi_files(files, root, prov._ORT_DEFAULT)
    assert (capi / "onnxruntime_providers_cuda.dll").read_bytes() == b"cuda-prov"
    assert (capi / "onnxruntime_providers_cuda.dll.bak").read_bytes() == b"shipped-prov"
    assert (capi / "onnxruntime_providers_cuda.dll.bak.version").read_text(
        encoding="utf-8") == "1.23.0"


def test_read_ready_required_form_checks_kind_and_version(tmp_path, monkeypatch):
    """旧形式 required manifest も種別・版を照合する（#9）。"""
    monkeypatch.setattr(prov, "_installed_ort_version", lambda *a, **k: "1.23.0")
    root = tmp_path / "gpu_runtime"
    root.mkdir(parents=True)
    (root / "a.dll").write_bytes(b"a")
    (root / "manifest.json").write_text(json.dumps(
        {"required": ["a.dll"], "kind": "cuda", "ort_version": "0.0.1"}), encoding="utf-8")
    assert prov._read_ready_files(tmp_path, kind="cuda") is None  # 版不一致

    (root / "manifest.json").write_text(json.dumps(
        {"required": ["a.dll"], "kind": "cuda", "ort_version": "1.23.0"}), encoding="utf-8")
    assert prov._read_ready_files(tmp_path, kind="directml") is None  # 種別不一致
    assert prov._read_ready_files(tmp_path, kind="cuda") is not None


def test_write_manifest_carries_over_legacy_kind(tmp_path):
    """旧形式manifestの他種別エントリが移行で脱落しない（#10）。"""
    import gpu_runtime

    installer = gpu_runtime.GpuRuntimeInstaller(base_dir=tmp_path)
    root = tmp_path / "gpu_runtime"
    root.mkdir(parents=True)
    (root / "onnxruntime_providers_cuda.dll").write_bytes(b"cuda")
    (root / "onnxruntime.dll").write_bytes(b"dmlcore")
    (root / "manifest.json").write_text(json.dumps({
        "schema": 1, "kind": "cuda", "ort_version": "1.23.0",
        "files": [{"name": "onnxruntime_providers_cuda.dll", "location": "capi",
                   "sha256": "a" * 64}],
    }), encoding="utf-8")
    planned_dml = [gpu_runtime._Planned(name="onnxruntime.dll",
                                        staged=root / "onnxruntime.dll",
                                        location="capi", sha256="b" * 64)]
    installer._write_manifest({"ort_version": "1.23.0"}, planned_dml, "directml")
    data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert set(data["kinds"]) == {"cuda", "directml"}
    assert data["kinds"]["cuda"]["files"][0]["name"] == "onnxruntime_providers_cuda.dll"


def test_core_sha256_mismatch_is_not_ready(tmp_path, monkeypatch):
    """コアDLLのsha256が食い違えば ready でない（#11）。"""
    import hashlib as _hl

    monkeypatch.setattr(prov, "_installed_ort_version", lambda *a, **k: "1.23.0")
    root = _two_kind_manifest(tmp_path)
    data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    entry = data["kinds"]["directml"]["files"][0]
    assert entry["name"] == "onnxruntime.dll"
    entry["sha256"] = _hl.sha256(b"somebody-else").hexdigest()
    (root / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    assert prov._read_ready_files(tmp_path, kind="directml") is None

    entry["sha256"] = _hl.sha256(b"dml-core").hexdigest()
    (root / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    assert prov._read_ready_files(tmp_path, kind="directml") is not None


def test_load_component_spec_accepts_directml_only(tmp_path):
    """--directml-only 生成specも読み込み側で受け付ける（#12）。"""
    import gpu_runtime

    payload = {
        "schema": 1, "ort_version": "1.23.0", "direct": [], "wheels": [],
        "directml": {"direct": [], "wheels": [
            {"url": "https://example.invalid/d.whl", "sha256": "b" * 64,
             "bytes": 1, "members": [{"arcname": "onnxruntime/capi/onnxruntime.dll",
                                       "name": "onnxruntime.dll", "location": "capi"}]}]},
    }
    (tmp_path / "gpu_components.json").write_text(json.dumps(payload), encoding="utf-8")
    assert gpu_runtime.load_component_spec(tmp_path) is not None


def test_make_cpu_session_options_zero_never_loads_ort(monkeypatch):
    """threads=0 では ORT をロードしない（#5）。"""
    from tagger_engine import core as _core

    def _boom():
        raise AssertionError("must not load onnxruntime")

    monkeypatch.setattr(_core, "_load_ort", _boom)
    assert _core.make_cpu_session_options(0) is None


def test_ort_version_public_api_reads_without_import(monkeypatch):
    """ort_version() は import せず版を返す（#5）。"""
    import tagger_engine

    stub = type(sys)("onnxruntime")
    stub.__version__ = "7.7.7"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", stub)
    assert tagger_engine.ort_version() == "7.7.7"


# --- 第4回レビュー指摘分 ---------------------------------------------------

def test_restore_core_when_dst_missing_and_bak_usable(tmp_path, monkeypatch):
    """dst欠落＋使える.bak では復元する（#1）。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime.dll").unlink()
    (capi / "onnxruntime.dll.bak").write_bytes(b"orig-core")
    (capi / "onnxruntime.dll.bak.version").write_text("1.23.0", encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="cpu") is True
    assert (capi / "onnxruntime.dll").read_bytes() == b"orig-core"


def test_restore_core_swapped_without_backup_records_reason(tmp_path, monkeypatch):
    """差し替え済みコア＋.bak無しは無言で成功にしない（#1）。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime.dll").write_bytes(b"dml-core")  # rootコピーと一致＝差し替え済み

    assert prov.prepare_runtime(tmp_path, device="cpu") is False
    assert "no backup" in (prov.prepare_failure_reason() or "")


def test_restore_core_old_swapped_copy_via_manifest_sha(tmp_path, monkeypatch):
    """rootコピーが更新済みでも、manifest sha一致の旧コピーは復元対象（#1）。"""
    import hashlib as _hl

    root = _two_kind_manifest(tmp_path)
    data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    data["kinds"]["directml"]["files"][0]["sha256"] = _hl.sha256(b"dml-core").hexdigest()
    (root / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    (root / "onnxruntime.dll").write_bytes(b"newer-dml-core")  # 再DLで置き換わった新コピー
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime.dll").write_bytes(b"dml-core")  # capiには旧差し替えコア
    (capi / "onnxruntime.dll.bak").write_bytes(b"orig-core")
    (capi / "onnxruntime.dll.bak.version").write_text("1.23.0", encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="cpu") is True
    assert (capi / "onnxruntime.dll").read_bytes() == b"orig-core"


def test_mirror_does_not_rebackup_known_swapped_copy(tmp_path, monkeypatch):
    """dstが既知の差し替えコピーなら再退避で原本を上書きしない（#2）。"""
    import hashlib as _hl

    root = _two_kind_manifest(tmp_path)
    data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    data["kinds"]["directml"]["files"][0]["sha256"] = _hl.sha256(b"old-swapped").hexdigest()
    (root / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    (root / "onnxruntime.dll").write_bytes(b"new-core")
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime.dll").write_bytes(b"old-swapped")
    (capi / "onnxruntime.dll.bak").write_bytes(b"ancient-core")
    (capi / "onnxruntime.dll.bak.version").write_text("0.0.1", encoding="utf-8")

    files = [{"name": "onnxruntime.dll", "location": "capi"}]
    assert prov._mirror_capi_files(files, root, prov._ORT_DEFAULT) is True
    assert (capi / "onnxruntime.dll").read_bytes() == b"new-core"
    # .bak は差し替えコピーで上書きされず、スタンプも旧まま（公開順序の安全側）。
    assert (capi / "onnxruntime.dll.bak").read_bytes() == b"ancient-core"
    assert (capi / "onnxruntime.dll.bak.version").read_text(encoding="utf-8") == "0.0.1"


def test_mirror_same_size_different_content_is_not_skipped(tmp_path, monkeypatch):
    """サイズ一致だけではスキップせず内容を直す／失敗を伝播する（#6）。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime_providers_cuda.dll").write_bytes(b"XXXX-XXXX")  # 同サイズ・別内容
    files = prov._read_ready_files(tmp_path, kind="cuda")
    assert files is not None
    assert prov._mirror_capi_files(files, tmp_path / "gpu_runtime", prov._ORT_DEFAULT) is True
    assert (capi / "onnxruntime_providers_cuda.dll").read_bytes() == b"cuda-prov"

    # ソース欠落は失敗として伝播する。
    assert prov._mirror_capi_files(
        [{"name": "nope.dll", "location": "capi"}], tmp_path / "gpu_runtime",
        prov._ORT_DEFAULT) is False


def test_prepare_cuda_propagates_mirror_failure(tmp_path, monkeypatch):
    """CUDA側prepareはミラー失敗を成功扱いにしない（#6）。"""
    _two_kind_manifest(tmp_path)
    _fake_capi_env(tmp_path, monkeypatch)
    monkeypatch.setattr(prov, "_mirror_capi_files", lambda *a, **k: False)

    assert prov.prepare_runtime(tmp_path, device="cuda") is False
    assert "could not be mirrored" in (prov.prepare_failure_reason() or "")


def test_corrupt_pending_marker_recovers_next_launch(tmp_path, monkeypatch):
    """破損markerは除去され、次回起動が詰まらない（#3）。"""
    _two_kind_manifest(tmp_path)
    _fake_capi_env(tmp_path, monkeypatch)
    (tmp_path / "gpu_runtime" / "uninstall_pending.json").write_text(
        "not json", encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="cpu") is False
    assert not (tmp_path / "gpu_runtime" / "uninstall_pending.json").exists()
    assert prov.prepare_runtime(tmp_path, device="cpu") is True


def test_uninstall_root_delete_failure_keeps_manifest(tmp_path):
    """root側削除失敗時はmanifestを消さず孤児化も成功扱いもしない（#5）。"""
    import gpu_runtime

    root = tmp_path / "gpu_runtime"
    (root / "x.dll").mkdir(parents=True)  # unlinkできない「ファイル」
    (root / "manifest.json").write_text(json.dumps({
        "schema": 1, "kind": "cuda", "ort_version": "1.23.0",
        "files": [{"name": "x.dll", "location": "gpu_runtime"}],
        "kinds": {"cuda": {"ort_version": "1.23.0",
                           "files": [{"name": "x.dll", "location": "gpu_runtime"}]}},
    }), encoding="utf-8")
    gpu_runtime.GpuRuntimeInstaller(base_dir=tmp_path).uninstall(kind="cuda")
    assert (root / "manifest.json").is_file()


def test_session_active_provider_mismatch_is_recorded():
    """要求EPと実効EPの食い違いを理由として残す（#7）。"""

    class _FakeOrtMismatch:
        __version__ = "1.23.0"

        def get_available_providers(self):
            return ["DmlExecutionProvider", "CPUExecutionProvider"]

        class _Sess:
            def get_providers(self):
                return ["CPUExecutionProvider"]

        def InferenceSession(self, *a, **k):
            return self._Sess()

    prov.make_session(Path("x.onnx"), prefer="directml", ort_module=_FakeOrtMismatch())
    reason = prov.last_runtime_fallback_reason()
    assert reason and "active provider" in reason


def test_validate_spec_gate():
    """生成spec検証：種別欠落・版ずれ・未pin・空specを弾く（#3）。"""
    mod = _load_gen_module(None)
    good_dml = {
        "schema": 1, "ort_version": "1.23.0", "direct": [], "wheels": [],
        "directml": {"direct": [], "wheels": [
            {"url": "https://example.invalid/onnxruntime_directml-1.23.0-cp310-cp310-win_amd64.whl",
             "sha256": "b" * 64,
             "members": [
                 {"arcname": "onnxruntime/capi/onnxruntime.dll",
                  "name": "onnxruntime.dll", "location": "capi"},
                 {"arcname": "onnxruntime/capi/DirectML.dll",
                  "name": "DirectML.dll", "location": "gpu_runtime"},
                 {"arcname": "onnxruntime/capi/onnxruntime_pybind11_state.pyd",
                  "name": "onnxruntime_pybind11_state.pyd", "location": "capi"},
                 {"arcname": "onnxruntime/capi/onnxruntime_providers_shared.dll",
                  "name": "onnxruntime_providers_shared.dll", "location": "capi"}]}]},
    }
    assert mod.validate_spec(good_dml, "1.23.0") == []
    direct = json.loads(json.dumps(good_dml))
    direct["direct"] = [
        {"name": "onnxruntime_providers_cuda.dll",
         "url": "https://example.invalid/onnxruntime_providers_cuda.dll",
         "sha256": "d" * 64, "location": "capi"},
        {"name": "standalone.dll",
         "url": "https://example.invalid/standalone.dll",
         "sha256": "c" * 64, "location": "gpu_runtime"},
    ]
    assert mod.validate_spec(direct, "1.23.0") == []
    wheel_without_arc = json.loads(json.dumps(good_dml))
    del wheel_without_arc["directml"]["wheels"][0]["members"][0]["arcname"]
    assert any("arcname" in p
               for p in mod.validate_spec(wheel_without_arc, "1.23.0"))
    assert mod.validate_spec(good_dml, "9.9.9")  # 版ずれ
    assert mod.validate_spec({"schema": 1, "ort_version": "1.23.0",
                              "direct": [], "wheels": []}, "1.23.0")  # 空spec
    bad_pin = json.loads(json.dumps(good_dml))
    bad_pin["directml"]["wheels"][0]["sha256"] = "TODO"
    assert mod.validate_spec(bad_pin, "1.23.0")  # 未pin


def test_uninstall_without_manifest_cleans_root_files(tmp_path):
    """manifest不在でも種別ファイル（root直下）を掃除できる（#2）。"""
    import gpu_runtime

    root = tmp_path / "gpu_runtime"
    root.mkdir(parents=True)
    (root / "onnxruntime_providers_cuda.dll").write_bytes(b"cuda")
    (root / "cudnn64_9.dll").write_bytes(b"cudnn")
    gpu_runtime.GpuRuntimeInstaller(base_dir=tmp_path).uninstall(kind="cuda")
    assert not (root / "onnxruntime_providers_cuda.dll").exists()
    assert not (root / "cudnn64_9.dll").exists()
    assert prov.gpu_runtime_partial(tmp_path, kind="cuda") is False


def test_prepare_silent_when_kind_cleanly_absent(tmp_path, monkeypatch):
    """未導入 (auto含む) は失敗として記録・表示しない（#5）。"""
    monkeypatch.setattr(prov, "_ort_loaded", lambda: False)
    assert prov.prepare_runtime(tmp_path, device="cuda") is False
    assert prov.prepare_failure_reason() is None


def test_uninstall_core_without_backup_defers_and_keeps_core(tmp_path, monkeypatch):
    """.bak 無しの差し替え済みコアは消さず保留に回す（#1）。"""
    import gpu_runtime

    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)

    class _FakeOrt:
        __version__ = "1.23.0"

        def __init__(self, capi_dir_path):
            self.__file__ = str(capi_dir_path.parent / "__init__.py")

    (capi / "onnxruntime.dll").write_bytes(b"dml-core")  # rootコピーと一致＝差し替え済み
    installer = gpu_runtime.GpuRuntimeInstaller(base_dir=tmp_path, ort_module=_FakeOrt(capi))
    installer.uninstall(kind="directml")
    assert (capi / "onnxruntime.dll").read_bytes() == b"dml-core"
    marker = tmp_path / "gpu_runtime" / "uninstall_pending.json"
    assert marker.is_file()
    assert (tmp_path / "gpu_runtime" / "manifest.json").is_file()


def test_pending_finish_core_without_backup_keeps_core_and_recovers(tmp_path, monkeypatch):
    """保留後始末でも .bak 無しの差し替え済みコアを消さない（#1）。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime.dll").write_bytes(b"dml-core")
    root = tmp_path / "gpu_runtime"
    (root / "uninstall_pending.json").write_text(json.dumps(
        {"kinds": ["directml"], "files": ["onnxruntime.dll", "DirectML.dll"],
         "capi": ["onnxruntime.dll"]}), encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="cpu") is False  # degraded（1回だけ）
    assert (capi / "onnxruntime.dll").read_bytes() == b"dml-core"  # コアは残置
    assert not (root / "uninstall_pending.json").exists()
    # 素性記録があるため次回以降も理由は残る（marker自体で詰まることはない）。
    assert prov.prepare_runtime(tmp_path, device="cpu") is False
    assert "no backup" in (prov.prepare_failure_reason() or "")


def test_leftover_core_provenance_prevents_rebackup_as_original(tmp_path, monkeypatch):
    """残置コアの素性を記録し、再導入時に原本として再退避しない（#1）。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime.dll").write_bytes(b"dml-core")  # rootコピー一致＝差し替え済み
    root = tmp_path / "gpu_runtime"
    (root / "uninstall_pending.json").write_text(json.dumps(
        {"kinds": ["directml"], "files": ["onnxruntime.dll", "DirectML.dll"],
         "capi": ["onnxruntime.dll"]}), encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="cpu") is False  # degraded（1回だけ）
    record = capi / "onnxruntime.dll.leftover.json"
    assert record.is_file(), "残置コアの素性が記録される"

    # 版更新後の再導入を模す: 新しいコアとDirectML一式を置き直す。
    (root / "onnxruntime.dll").write_bytes(b"new-core")
    (root / "DirectML.dll").write_bytes(b"dml")
    data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    data["kinds"]["directml"] = {"ort_version": "1.23.0", "files": [
        {"name": "onnxruntime.dll", "location": "capi"},
        {"name": "onnxruntime_pybind11_state.pyd", "location": "capi"},
        {"name": "onnxruntime_providers_shared.dll", "location": "capi"},
        {"name": "DirectML.dll", "location": "gpu_runtime"}]}
    data["kind"] = "directml"
    data["files"] = data["kinds"]["directml"]["files"]
    (root / "manifest.json").write_text(json.dumps(data), encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="directml") is True
    assert (capi / "onnxruntime.dll").read_bytes() == b"new-core"
    # 旧コアは現行版スタンプ付き .bak（原本）として退避されていない。
    assert not (capi / "onnxruntime.dll.bak").exists()
    assert not record.exists()


def test_prepare_cuda_twice_tolerates_added_provider_without_backup(tmp_path, monkeypatch):
    """CUDA provider is copied in without a .bak; a later prepare must not fail."""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    assert prov.prepare_runtime(tmp_path, device="cuda") is True
    assert (capi / "onnxruntime_providers_cuda.dll").is_file()
    assert not (capi / "onnxruntime_providers_cuda.dll.bak").exists()
    assert prov.prepare_runtime(tmp_path, device="cuda") is True
    assert prov.prepare_failure_reason() is None


def test_uninstall_pyd_without_backup_defers_and_keeps_binding(tmp_path, monkeypatch):
    """The DirectML binding must not be removed without a usable backup."""
    import gpu_runtime

    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime_pybind11_state.pyd").write_bytes(b"dml-pyd")

    class _FakeOrt:
        __version__ = "1.23.0"

        def __init__(self, capi_dir_path):
            self.__file__ = str(capi_dir_path.parent / "__init__.py")

    installer = gpu_runtime.GpuRuntimeInstaller(base_dir=tmp_path, ort_module=_FakeOrt(capi))
    installer.uninstall(kind="directml")
    assert (capi / "onnxruntime_pybind11_state.pyd").read_bytes() == b"dml-pyd"
    marker = tmp_path / "gpu_runtime" / "uninstall_pending.json"
    assert "onnxruntime_pybind11_state.pyd" in marker.read_text(encoding="utf-8")


def test_pending_finish_keeps_pyd_without_backup(tmp_path, monkeypatch):
    """Deferred cleanup also keeps the binding and records a degraded reason."""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime_pybind11_state.pyd").write_bytes(b"dml-pyd")
    root = tmp_path / "gpu_runtime"
    (root / "uninstall_pending.json").write_text(json.dumps(
        {"kinds": ["directml"], "files": ["onnxruntime_pybind11_state.pyd"],
         "capi": ["onnxruntime_pybind11_state.pyd"]}), encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="cpu") is False
    assert (capi / "onnxruntime_pybind11_state.pyd").read_bytes() == b"dml-pyd"
    assert not (root / "uninstall_pending.json").exists()
    assert "left in place" in (prov.prepare_failure_reason() or "")


def test_manifest_less_uninstall_treats_binding_as_capi(tmp_path, monkeypatch):
    """Synthesized manifests place the binding in capi, not only in root."""
    import gpu_runtime

    capi = _fake_capi_env(tmp_path, monkeypatch)
    root = tmp_path / "gpu_runtime"
    root.mkdir(parents=True, exist_ok=True)
    (root / "onnxruntime_pybind11_state.pyd").write_bytes(b"dml-pyd")
    (capi / "onnxruntime_pybind11_state.pyd").write_bytes(b"dml-pyd")
    (capi / "onnxruntime_pybind11_state.pyd.bak").write_bytes(b"orig-pyd")
    (capi / "onnxruntime_pybind11_state.pyd.bak.version").write_text(
        "1.23.0", encoding="utf-8")

    class _FakeOrt:
        __version__ = "1.23.0"

        def __init__(self, capi_dir_path):
            self.__file__ = str(capi_dir_path.parent / "__init__.py")

    installer = gpu_runtime.GpuRuntimeInstaller(base_dir=tmp_path, ort_module=_FakeOrt(capi))
    installer.uninstall(kind="directml")
    assert (capi / "onnxruntime_pybind11_state.pyd").read_bytes() == b"orig-pyd"
    assert not (root / "onnxruntime_pybind11_state.pyd").exists()


def test_manifest_less_uninstall_only_cleans_requested_kind(tmp_path):
    """manifest不在の合成掃除は要求種別だけに限定する（#2）。"""
    import gpu_runtime

    root = tmp_path / "gpu_runtime"
    root.mkdir(parents=True)
    (root / "onnxruntime_providers_cuda.dll").write_bytes(b"cuda")
    (root / "cudnn64_9.dll").write_bytes(b"cudnn")
    (root / "DirectML.dll").write_bytes(b"dml")
    (root / "onnxruntime.dll").write_bytes(b"core")
    gpu_runtime.GpuRuntimeInstaller(base_dir=tmp_path).uninstall(kind="cuda")
    assert not (root / "onnxruntime_providers_cuda.dll").exists()
    assert not (root / "cudnn64_9.dll").exists()
    assert (root / "DirectML.dll").is_file()
    assert (root / "onnxruntime.dll").is_file()


def test_gpu_components_example_passes_validation():
    import json
    from pathlib import Path

    mod = _load_gen_module(None)
    data = json.loads((Path(__file__).resolve().parent.parent /
                       "gpu_components.example.json").read_text(encoding="utf-8"))
    assert mod.validate_spec(data, "1.23.0") == []


def test_validate_spec_rejects_missing_required_members_and_version_url():
    mod = _load_gen_module(None)
    spec = {"schema": 1, "ort_version": "1.23.0", "direct": [], "wheels": []}
    assert mod.validate_spec(spec, None)
    bad = {
        "schema": 1, "ort_version": "1.23.0", "direct": [], "wheels": [],
        "directml": {"direct": [], "wheels": [{
            "url": "https://example.invalid/onnxruntime_directml-9.9.9-win_amd64.whl",
            "sha256": "0" * 64,
            "members": [{"arcname": "onnxruntime/capi/onnxruntime.dll",
                         "name": "onnxruntime.dll", "location": "capi"}],
        }]},
    }
    problems = mod.validate_spec(bad, "1.23.0")
    assert any("DirectML.dll" in p for p in problems)
    assert any("does not match ort_version" in p for p in problems)


def test_fallback_reason_is_cleared_for_cpu_and_no_candidate(monkeypatch):
    import tagger_engine.providers as prov

    class _Ort:
        __version__ = "1.23.0"
        def get_available_providers(self):
            return ["CPUExecutionProvider"]

    prov._last_fallback_reason = "stale"
    assert prov.resolve_providers("cpu", ort_module=_Ort()) == prov.CPU_ONLY
    assert prov.last_runtime_fallback_reason() is None
    prov._last_fallback_reason = "stale"
    assert prov.resolve_providers("auto", ort_module=_Ort()) == prov.CPU_ONLY
    assert prov.last_runtime_fallback_reason() is None


def test_pinned_sha256_rejects_trailing_whitespace_and_short_hex():
    import gpu_runtime
    from tools.gen_gpu_components import _is_pinned_sha256 as gen_pin

    bad = "a" * 63 + " "
    assert gpu_runtime._is_pinned_sha256(bad) is False
    assert gen_pin(bad) is False
    assert gpu_runtime._is_pinned_sha256("a" * 64) is True
    assert gen_pin("a" * 64) is True


def test_validate_spec_rejects_explicit_empty_directml_section():
    mod = _load_gen_module(None)
    cuda = {
        "schema": 1, "ort_version": "1.23.0", "direct": [], "wheels": [{
            "url": "https://example.invalid/onnxruntime_gpu-1.23.0-win_amd64.whl",
            "sha256": "0" * 64,
            "members": [{"arcname": "onnxruntime/capi/onnxruntime_providers_cuda.dll",
                         "name": "onnxruntime_providers_cuda.dll", "location": "capi"}],
        }],
    }
    assert mod.validate_spec(cuda, "1.23.0") == []
    cuda["directml"] = {"direct": [], "wheels": []}
    assert any("directml section is empty" in p for p in mod.validate_spec(cuda, "1.23.0"))


def test_installed_onnxruntime_gate_uses_distribution_version(monkeypatch):
    import importlib.metadata
    mod = _load_gen_module(None)
    monkeypatch.setattr(importlib.metadata, "version",
                        lambda name: "1.23.0" if name == "onnxruntime-gpu" else (_ for _ in ()).throw(ValueError()))
    assert mod.validate_installed_onnxruntime("1.23.0") == []
    assert mod.validate_installed_onnxruntime("1.24.0")
    monkeypatch.setattr(importlib.metadata, "version",
                        lambda name: "1.23.0" if name == "onnxruntime" else (_ for _ in ()).throw(ValueError()))
    assert mod.validate_installed_onnxruntime("1.23.0")
