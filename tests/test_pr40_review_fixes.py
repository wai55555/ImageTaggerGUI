"""PR #40 の AI レビューで採用した指摘の回帰テスト。

採用: caption 保存の非破壊化、config.ini の退避、VLM JSON の退避判定と保存中止、
複合 Undo の恒久失敗の引き継ぎ、redo の上書き防止、長パス存在判定、DL 開始ガード、
TLS 検証オフ時の一覧取得の確認、GPU DLL の所有権確認と .bak の原子的公開。
不採用: 「GPU 導入後に capi へ置けなかった場合を失敗扱いにする」（スコープ外）。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


def _qt_app():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _make_window(monkeypatch, tmp_path):
    app = _qt_app()
    import main_window
    import onnx_providers

    monkeypatch.setattr(onnx_providers, "has_nvidia_gpu", lambda *a, **k: False)
    monkeypatch.setattr(main_window.MainWindow, "_maybe_prompt_gpu_setup", lambda self: None)
    monkeypatch.setattr(main_window.MainWindow, "_maybe_prompt_update_check", lambda self: None)
    window = main_window.MainWindow()
    app.processEvents()
    window.settings.paths.input_dir = str(tmp_path)
    window.update_log = lambda *a, **k: None
    return app, window, main_window


def _image(path: Path) -> Path:
    from PIL import Image

    Image.new("RGB", (4, 4)).save(path)
    return path


# ---------------------------------------------------------------------------
# caption 保存: 未編集の欄でディスクを上書きしない / 失敗を返す
# ---------------------------------------------------------------------------


def test_untouched_editor_does_not_overwrite_the_file(monkeypatch, tmp_path):
    app, window, _ = _make_window(monkeypatch, tmp_path)
    try:
        image = _image(tmp_path / "a.png")
        txt = image.with_suffix(".txt")
        txt.write_text("worker output", encoding="utf-8")
        monkeypatch.setattr(window, "_is_text_output_mode", lambda: True)
        window._current_caption_image_path = image
        window._caption_loaded_text = "stale A"          # 画面には A が残っている
        window.caption_text_edit.setPlainText("stale A")

        assert window._save_current_caption() is True
        assert txt.read_text(encoding="utf-8") == "worker output"
    finally:
        window.close()
        app.processEvents()


def test_failed_caption_save_is_reported_and_the_edit_is_kept(monkeypatch, tmp_path):
    app, window, _ = _make_window(monkeypatch, tmp_path)
    try:
        image = _image(tmp_path / "a.png")
        txt = image.with_suffix(".txt")
        txt.write_text("original", encoding="utf-8")
        monkeypatch.setattr(window, "_is_text_output_mode", lambda: True)
        window._current_caption_image_path = image
        window._caption_loaded_text = "original"
        window.caption_text_edit.setPlainText("edited")

        real_read = Path.read_text

        def boom(self, *a, **k):
            if self == txt:
                raise OSError("locked")
            return real_read(self, *a, **k)

        monkeypatch.setattr(Path, "read_text", boom)
        assert window._save_current_caption() is False

        window._reset_folder_state()
        assert window.caption_text_edit.toPlainText() == "edited"
        assert window._current_caption_image_path == image
    finally:
        window.close()
        app.processEvents()


def test_folder_switch_flushes_before_clearing_the_history(monkeypatch, tmp_path):
    app, window, _ = _make_window(monkeypatch, tmp_path)
    old = tmp_path / "old"
    old.mkdir()
    new = tmp_path / "new"
    new.mkdir()
    try:
        image = _image(old / "a.png")
        txt = image.with_suffix(".txt")
        txt.write_text("before", encoding="utf-8")
        monkeypatch.setattr(window, "_is_text_output_mode", lambda: True)
        window._current_caption_image_path = image
        window._caption_loaded_text = "before"
        window.caption_text_edit.setPlainText("after")
        monkeypatch.setattr(window, "reload_image_list", lambda *a, **k: None)
        monkeypatch.setattr(window, "reload_tags_only", lambda *a, **k: None)

        window._handle_folder_drop(str(new))

        assert txt.read_text(encoding="utf-8") == "after"   # 旧フォルダへ確定済み
        assert window.undo_manager.can_undo() is False      # 履歴には残さない
    finally:
        window.close()
        app.processEvents()


# ---------------------------------------------------------------------------
# config.ini: 解析できなかった原本を退避する
# ---------------------------------------------------------------------------


def test_unparseable_config_is_backed_up(monkeypatch, tmp_path):
    import app_settings

    config_path = tmp_path / "config.ini"
    config_path.write_text("this is not an ini file\n", encoding="utf-8")
    monkeypatch.setattr(app_settings, "CONFIG_PATH", config_path)

    config = app_settings.load_config()

    backups = list(tmp_path.glob("config.ini.broken-*.bak"))
    assert backups and backups[0].read_text(encoding="utf-8") == "this is not an ini file\n"
    assert config.has_section("General") or config.sections()  # 既定値で起動できる


# ---------------------------------------------------------------------------
# VLM JSON: ローダーが拒否する原本も退避し、退避できなければ保存しない
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("payload", [
    json.dumps({"version": 2, "connections": []}),          # 未知バージョン
    json.dumps({"version": 1, "connections": "not-a-list"}),
    "\ufeff" + json.dumps({"version": 1, "connections": []}),  # BOM 付き
])
def test_json_the_loader_refuses_is_backed_up(monkeypatch, tmp_path, payload):
    import vlm_config

    path = tmp_path / "vlm_connections.json"
    path.write_text(payload, encoding="utf-8")
    monkeypatch.setattr(vlm_config, "VLM_CONNECTIONS_PATH", path)

    assert vlm_config.save_custom_connections([{"connection_id": "c1"}]) is True
    assert list(tmp_path.glob("vlm_connections.json.broken-*.bak"))


def test_save_is_aborted_when_the_backup_fails(monkeypatch, tmp_path):
    import vlm_config

    path = tmp_path / "vlm_connections.json"
    original = "{ broken"
    path.write_text(original, encoding="utf-8")
    monkeypatch.setattr(vlm_config, "VLM_CONNECTIONS_PATH", path)

    monkeypatch.setattr(vlm_config, "_backup_unreadable", lambda *a, **k: False)
    assert vlm_config.save_custom_connections([{"connection_id": "c1"}]) is False
    assert path.read_text(encoding="utf-8") == original


# ---------------------------------------------------------------------------
# Undo: 複合の恒久失敗 / redo の上書き防止
# ---------------------------------------------------------------------------


def test_composite_propagates_a_childs_permanent_failure(monkeypatch, tmp_path):
    import undo_manager as U

    path = tmp_path / "a.txt"
    path.write_text("x, y", encoding="utf-8")
    child = U.BulkAddTagsAction(file_tags=[(path, ["y"])], position="append")

    def denied(*_a, **_k):
        raise PermissionError("denied")

    monkeypatch.setattr(U, "atomic_write_text", denied)

    composite = U.CompositeUndoAction([child])
    manager = U.UndoManager()
    manager.push(composite)
    assert manager.undo() is False
    assert manager.undo_stack == []        # 恒久失敗は履歴から外す（デッドロックしない）


def test_redo_does_not_overwrite_content_written_by_someone_else(tmp_path):
    import undo_manager as U

    path = tmp_path / "a.txt"
    path.write_text("external edit", encoding="utf-8")
    action = U.OverwriteFileAction(file_path=path, previous_content="old", new_content="mine")

    assert action.redo() is False
    assert path.read_text(encoding="utf-8") == "external edit"


# ---------------------------------------------------------------------------
# 長パス存在判定 / DL 開始ガード
# ---------------------------------------------------------------------------


def test_batch_runner_uses_the_long_path_aware_existence_check():
    import batch_runner
    import text_io

    assert batch_runner.text_is_file is text_io.is_file
    assert text_io.is_file(Path(__file__)) is True
    assert text_io.is_file(Path(__file__).with_name("nope.txt")) is False


def test_download_start_is_blocked_while_another_run_is_active(monkeypatch, tmp_path):
    app, window, _ = _make_window(monkeypatch, tmp_path)
    try:
        window._is_bulk_deleting = True
        window._start_download_thread()
        assert window._download_thread is None
    finally:
        window._is_bulk_deleting = False
        window.close()
        app.processEvents()


# ---------------------------------------------------------------------------
# TLS 検証オフ時のモデル一覧取得 / GPU DLL の所有権と .bak
# ---------------------------------------------------------------------------


def test_model_list_fetch_asks_before_sending_without_tls_verification(monkeypatch):
    from custom_connection_dialog import CustomConnectionDialog

    _qt_app()
    asked: list[str] = []

    def fake_warning(_parent, _title, text, *args, **kwargs):
        asked.append(text)
        from PySide6.QtWidgets import QMessageBox

        return QMessageBox.StandardButton.No

    monkeypatch.setattr("custom_connection_dialog.QMessageBox.warning", staticmethod(fake_warning))
    dialog = CustomConnectionDialog(lambda s, k, **kw: k)
    try:
        dialog.base_url_edit.setText("https://example.invalid/v1")
        dialog.model_edit.setCurrentText("m")
        dialog.verify_tls_check.setChecked(False)
        starts: list[int] = []
        monkeypatch.setattr("custom_connection_dialog.QThread", lambda *a, **k: starts.append(1) or None)

        dialog._fetch_model_list()

        assert asked and "Custom_Verify_Tls_Warning" in asked[0]
        assert starts == []          # 同意しない限り通信しない
    finally:
        dialog.close()


def test_uninstall_leaves_capi_files_it_cannot_prove_ownership_of(monkeypatch, tmp_path):
    import gpu_runtime

    root = tmp_path / "gpu_runtime"
    capi = tmp_path / "capi"
    root.mkdir()
    capi.mkdir()
    (capi / "provider.dll").write_bytes(b"someone else's dll")
    (root / "manifest.json").write_text(
        json.dumps({"files": [{"name": "provider.dll", "location": "capi"}]}), encoding="utf-8")

    installer = gpu_runtime.GpuRuntimeInstaller(base_dir=tmp_path,
                                               ort_module=SimpleNamespace(__file__=str(capi.parent / "ort.py")))
    installer._root = root
    installer._staging = root / ".staging"
    installer._capi = capi

    installer.uninstall()

    assert (capi / "provider.dll").exists()      # 所有を証明できないので消さない


def test_mirror_keeps_the_existing_dll_when_the_backup_fails(monkeypatch, tmp_path):
    import onnx_providers

    root = tmp_path / "gpu_runtime"
    capi = tmp_path / "capi"
    root.mkdir()
    capi.mkdir()
    (root / "provider.dll").write_bytes(b"new")
    (capi / "provider.dll").write_bytes(b"old")

    real_copy = onnx_providers.shutil.copy2

    def copy2(src, dst, *a, **k):
        if str(dst).endswith(".bak.part"):
            raise OSError("backup denied")
        return real_copy(src, dst, *a, **k)

    monkeypatch.setattr(onnx_providers.shutil, "copy2", copy2)
    monkeypatch.setattr(onnx_providers, "capi_dir", lambda _ort=None: capi)

    onnx_providers._mirror_capi_files(
        [{"name": "provider.dll", "location": "capi"}], root,
        SimpleNamespace(__file__=str(capi.parent / "ort.py")))

    assert (capi / "provider.dll").read_bytes() == b"old"   # 上書きしない
    assert not (capi / "provider.dll.bak").exists()
