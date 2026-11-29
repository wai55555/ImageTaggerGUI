"""Phase 9（CI／配布まわり）の前提チェック。

REQ-9.1〜9.3（U-7 の決定: CI は pytest／ruff／pyright ＋前提チェックまで、
フルビルドは行わない）を、PyInstaller を入れずに pytest で固定する。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _gpu_components_path() -> Path:
    """gpu_components.json はリリース時に生成する（.gitignore 済み）。

    CI には tracked の example しか無いため、実体があればそれを、無ければ
    example を検証対象にする（スキーマは同一）。
    """
    generated = ROOT / "gpu_components.json"
    return generated if generated.is_file() else ROOT / "gpu_components.example.json"


def _gpu_components_spec() -> dict:
    return json.loads(_gpu_components_path().read_text(encoding="utf-8"))


def test_gpu_components_manifest_has_the_expected_shape():
    """gpu_components.json が壊れると spec がビルドを失敗させる（R6-7）。

    ここでは「スキーマが保たれていること」だけを CI で検査する。
    """
    data = _gpu_components_spec()
    assert isinstance(data, dict)
    assert data.get("schema") == 1
    direct = data.get("direct", [])
    wheels = data.get("wheels", [])
    assert isinstance(direct, list)
    assert isinstance(wheels, list) and wheels
    for entry in direct:
        assert entry.get("name") and entry.get("url")
        assert str(entry["url"]).startswith("https://")
        assert entry.get("location", "gpu_runtime") in ("gpu_runtime", "capi")
        sha = entry.get("sha256")
        assert isinstance(sha, str) and len(sha) == 64
    for wheel in wheels:
        assert wheel.get("url")
        assert str(wheel["url"]).startswith("https://")
        assert isinstance(wheel.get("sha256"), str)
        assert isinstance(wheel.get("members", []), list)
    # staging の衝突検証（R10-2）と同じ規則: name は一意
    names = [entry["name"] for entry in direct]
    for wheel in wheels:
        names.extend(m.get("name") or Path(m.get("arcname", "")).name
                     for m in wheel.get("members", []))
    assert len(names) == len(set(names)), "gpu_components.json に重複した name がある"


def test_ci_workflow_runs_lint_types_and_tests():
    """REQ-9.2 / U-7: CI は lint・型・テストまで。フルビルドは行わない。"""
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    # lint/型は「新規警告を増やさない」ゲート（tools/ci_gate.py）経由で回す
    assert "tools/ci_gate.py ruff" in workflow
    assert "tools/ci_gate.py pyright" in workflow
    assert "pytest" in workflow
    # フルビルド（PyInstaller）は CI に含めない
    assert "pyinstaller" not in workflow.lower()


def test_packaged_data_files_exist():
    """spec が要求するデータが repo に揃っている（R6-7 の前提）。"""
    required = [
        ROOT / "ImageTaggerGUI.spec",
        _gpu_components_path(),
        ROOT / "resources.qrc",
        ROOT / "src" / "resources_rc.py",
        ROOT / "icons",
        ROOT / "lang",
        ROOT / "models",
    ]
    for path in required:
        assert path.exists(), path
    assert list((ROOT / "lang").glob("*.ini"))
    assert list((ROOT / "models").glob("*/model_config.json"))


def test_user_data_dir_follows_localappdata(monkeypatch, tmp_path):
    """REQ-9.4 / U-5: 退避先は %LOCALAPPDATA%\\ImageTaggerGUI（無ければ OS 既定）。"""
    import constants

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    assert constants._user_data_dir() == tmp_path / "local" / constants.APP_DIR_NAME

    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert constants._user_data_dir().name == constants.APP_DIR_NAME


def test_writable_probe_writes_and_cleans_up(tmp_path):
    import constants

    target = tmp_path / "probe_target"
    assert constants._is_writable(target) is True
    assert target.is_dir()
    assert list(target.glob(".write_probe_*")) == []
