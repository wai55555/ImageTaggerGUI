"""Phase 8D（起動・フォルダ・その他）の回帰テスト。

対象: R6-9、R9-2、R16-1、R16-2、R16-4、R17-1、R21-2、R26-1（§6 の判定を含む）。
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest


def _qt_app():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _make_window(monkeypatch, tmp_path: Path):
    app = _qt_app()
    from tagger_engine import providers as onnx_providers

    import main_window

    monkeypatch.setattr(onnx_providers, "has_nvidia_gpu", lambda *a, **k: False)
    monkeypatch.setattr(main_window.MainWindow, "_maybe_prompt_gpu_setup", lambda self: None)
    monkeypatch.setattr(main_window.MainWindow, "_maybe_prompt_update_check", lambda self: None)
    window = main_window.MainWindow()
    app.processEvents()
    window.update_log = lambda *a, **k: None
    return app, window, main_window


# ---------------------------------------------------------------------------
# REQ-8D.1 / R26-1: 相対パスは永続化前に絶対化する
# ---------------------------------------------------------------------------


def test_relative_folder_is_stored_as_an_absolute_path(monkeypatch, tmp_path):
    app, window, _ = _make_window(monkeypatch, tmp_path)
    try:
        window._update_input_dir("relative_dir")
        assert Path(window.settings.paths.input_dir).is_absolute()
    finally:
        window.close()
        app.processEvents()


# ---------------------------------------------------------------------------
# REQ-8D.1 / R16-1: config 由来の存在しないフォルダを作り直さない
# ---------------------------------------------------------------------------


def test_missing_folder_from_config_is_not_recreated(monkeypatch, tmp_path):
    app, window, _ = _make_window(monkeypatch, tmp_path)
    missing = tmp_path / "does_not_exist"
    try:
        window.settings.paths.input_dir = str(missing)
        window.reload_image_list(create_missing=False)
        app.processEvents()
        assert missing.exists() is False
        assert window.image_list.count() == 0
    finally:
        window.close()
        app.processEvents()


def test_user_drop_still_creates_the_folder(monkeypatch, tmp_path):
    app, window, _ = _make_window(monkeypatch, tmp_path)
    new_dir = tmp_path / "new_folder"
    try:
        window._handle_folder_drop(str(new_dir))
        app.processEvents()
        assert new_dir.is_dir()          # 明示操作では従来どおり作成する
    finally:
        window.close()
        app.processEvents()


# ---------------------------------------------------------------------------
# REQ-8D.2 / R16-2・R21-2
# ---------------------------------------------------------------------------


def test_startup_log_does_not_claim_a_download_started():
    root = Path(__file__).resolve().parents[1]
    text = (root / "src" / "main_window.py").read_text(encoding="utf-8")
    assert "Info_Model_NotFound_Start_Download" not in text
    assert "Info_Model_NotFound_Download_Mode" in text


def test_window_geometry_default_has_one_definition():
    root = Path(__file__).resolve().parents[1]
    text = (root / "src" / "app_settings.py").read_text(encoding="utf-8")
    assert text.count("986x976+50+50") == 1
    assert "DEFAULT_WINDOW_GEOMETRY" in text


# ---------------------------------------------------------------------------
# REQ-8D.3 / R9-2: バージョン比較のゼロ詰め
# ---------------------------------------------------------------------------


def test_version_tuples_are_zero_padded():
    from update_checker import parse_version

    assert parse_version("v2.0") == (2, 0, 0)
    assert parse_version("2.0.0") == (2, 0, 0)
    assert parse_version("v2.0") < parse_version("2.0.1")
    assert parse_version("1.10.0") > parse_version("1.9.9")


def test_unreadable_version_still_returns_none():
    from update_checker import parse_version

    assert parse_version("v1.7.0-beta") is None
    assert parse_version("") is None
