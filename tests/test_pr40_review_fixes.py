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
    from tagger_engine import providers as onnx_providers

    import main_window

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
    from tagger_engine import text_io

    import batch_runner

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
    from tagger_engine import providers as onnx_providers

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


# ---------------------------------------------------------------------------
# 2nd review round: empty hash / grid guards / transition abort / keyring restore
# ---------------------------------------------------------------------------


def test_uninstall_requires_non_empty_matching_hashes(monkeypatch, tmp_path):
    """A: 読み取りに失敗した（空ハッシュの）ファイルを所有物とみなさない。"""
    import gpu_runtime

    root = tmp_path / "gpu_runtime"
    capi = tmp_path / "capi"
    root.mkdir()
    capi.mkdir()
    (root / "provider.dll").write_bytes(b"same size")
    (capi / "provider.dll").write_bytes(b"same size")
    (root / "manifest.json").write_text(
        json.dumps({"files": [{"name": "provider.dll", "location": "capi"}]}), encoding="utf-8")
    monkeypatch.setattr(gpu_runtime, "calculate_sha256", lambda *a, **k: "")

    installer = gpu_runtime.GpuRuntimeInstaller(
        base_dir=tmp_path, ort_module=SimpleNamespace(__file__=str(tmp_path / "ort.py")))
    installer._root = root
    installer._staging = root / ".staging"
    installer._capi = capi

    installer.uninstall()

    assert (capi / "provider.dll").exists()


def test_grid_save_updates_the_loaded_baseline_when_disk_already_matches(tmp_path):
    """B: ディスクと一致したら基準も更新する（次の画像読込を dirty 扱いしない）。"""
    import grid_view_widget
    from locale_manager import LocaleManager

    _qt_app()
    lang = Path(grid_view_widget.__file__).resolve().parent.parent / "lang"
    cell = grid_view_widget.ImageEditCellWidget(LocaleManager("en", lang))
    try:
        a = tmp_path / "a.png"
        a.write_bytes(b"x")
        b = tmp_path / "b.png"
        b.write_bytes(b"x")
        (tmp_path / "a.txt").write_text("edited", encoding="utf-8")
        (tmp_path / "b.txt").write_text("from b", encoding="utf-8")
        cell._image_path = a
        cell.set_caption_mode(True)
        cell.caption_edit.setPlainText("edited")      # 別経路が同じ内容を保存済み
        assert cell._save_caption() is True
        assert cell._caption_loaded_text == "edited"

        cell._image_path = b
        cell._load_caption_text()
        assert cell.caption_edit.toPlainText() == "from b"
    finally:
        cell.deleteLater()


def test_grid_flush_does_not_overwrite_a_newer_file_with_an_unedited_cell(tmp_path):
    """C: 未編集のセルは、他経路で保存された新しい内容を上書きしない。"""
    import grid_view_widget
    from locale_manager import LocaleManager

    _qt_app()
    lang = Path(grid_view_widget.__file__).resolve().parent.parent / "lang"
    cell = grid_view_widget.ImageEditCellWidget(LocaleManager("en", lang))
    try:
        image = tmp_path / "a.png"
        image.write_bytes(b"x")
        txt = image.with_suffix(".txt")
        txt.write_text("old", encoding="utf-8")
        cell._image_path = image
        cell.set_caption_mode(True)                   # 表示は "old" で読み込み済み
        txt.write_text("new", encoding="utf-8")        # メイン画面が更新した

        assert cell._save_caption() is True
        assert txt.read_text(encoding="utf-8") == "new"
    finally:
        cell.deleteLater()


def test_folder_switch_is_aborted_when_the_caption_cannot_be_saved(monkeypatch, tmp_path):
    """D: 旧フォルダの編集を保存できないときは切替を中止する。"""
    app, window, _ = _make_window(monkeypatch, tmp_path)
    old = tmp_path / "old"
    old.mkdir()
    new = tmp_path / "new"
    new.mkdir()
    try:
        image = _image(old / "a.png")
        txt = image.with_suffix(".txt")
        txt.write_text("original", encoding="utf-8")
        monkeypatch.setattr(window, "_is_text_output_mode", lambda: True)
        window._current_caption_image_path = image
        window._caption_loaded_text = "original"
        window.caption_text_edit.setPlainText("edited")
        window.input_line.setText(str(old))
        window._loaded_input_dir = str(old)   # 一覧が示しているフォルダ

        real_read = Path.read_text

        def boom(self, *a, **k):
            if self == txt:
                raise OSError("locked")
            return real_read(self, *a, **k)

        monkeypatch.setattr(Path, "read_text", boom)
        window._handle_folder_drop(str(new))

        assert window.input_line.text() == str(old)          # 切り替わっていない
        assert window.settings.paths.input_dir == str(old)   # 設定も一覧と一致させる
        assert window._current_caption_image_path == image
        assert window.caption_text_edit.toPlainText() == "edited"
    finally:
        window.close()
        app.processEvents()


def test_image_switch_keeps_the_unsaved_caption_when_saving_fails(monkeypatch, tmp_path):
    app, window, _ = _make_window(monkeypatch, tmp_path)
    try:
        a = _image(tmp_path / "a.png")
        b = _image(tmp_path / "b.png")
        txt = a.with_suffix(".txt")
        txt.write_text("original", encoding="utf-8")
        monkeypatch.setattr(window, "_is_text_output_mode", lambda: True)
        window._current_caption_image_path = a
        window._caption_loaded_text = "original"
        window.caption_text_edit.setPlainText("edited")

        real_read = Path.read_text

        def boom(self, *args, **kwargs):
            if self == txt:
                raise OSError("locked")
            return real_read(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", boom)
        window._load_caption_for_image(b)

        assert window._current_caption_image_path == a
        assert window.caption_text_edit.toPlainText() == "edited"
    finally:
        window.close()
        app.processEvents()


def test_undo_uses_the_long_path_aware_existence_check(monkeypatch, tmp_path):
    """E: 存在判定も長パス変換を通す（見えない既存ファイルを上書きしない）。"""
    import undo_manager as U

    path = tmp_path / "a.txt"
    path.write_text("external", encoding="utf-8")
    action = U.OverwriteFileAction(file_path=path, previous_content="old", new_content="mine")

    monkeypatch.setattr(U, "text_is_file", lambda _p: False)   # 素の exists では見えない状況
    assert action.redo() is True
    assert path.read_text(encoding="utf-8") == "mine"

    monkeypatch.undo()
    path.write_text("external again", encoding="utf-8")
    assert action.redo() is False
    assert path.read_text(encoding="utf-8") == "external again"


class _FakeKeyring:
    def __init__(self, values: dict[tuple[str, str], str]):
        self.values = values

    def get_password(self, service, ref):
        return self.values.get((service, ref))

    def set_password(self, service, ref, value):
        self.values[(service, ref)] = value

    def delete_password(self, service, ref):
        if (service, ref) not in self.values:
            raise KeyError("not found")
        del self.values[(service, ref)]


def test_restore_secret_puts_back_both_the_keyring_and_the_session(monkeypatch):
    """G: セッションだけ・keyring だけの状態も編集前へ戻せる。"""
    import vlm_secrets

    store = {(vlm_secrets._SERVICE, "ref"): "K"}
    monkeypatch.setattr(vlm_secrets, "keyring", _FakeKeyring(store))
    monkeypatch.setitem(vlm_secrets._session_store, "ref", "S")

    # 子ダイアログが永続キー P を書いた（セッションは残っている）
    store[(vlm_secrets._SERVICE, "ref")] = "P"
    assert vlm_secrets.restore_secret("ref", session_value="S", keyring_value="K") is True
    assert store[(vlm_secrets._SERVICE, "ref")] == "K"
    assert vlm_secrets._session_store["ref"] == "S"

    # 新規接続（変更前は未登録）は keyring から消す
    assert vlm_secrets.restore_secret("ref", session_value=None, keyring_value=None) is True
    assert (vlm_secrets._SERVICE, "ref") not in store
    assert "ref" not in vlm_secrets._session_store


def test_settings_dialog_snapshots_and_restores_both_secret_layers(monkeypatch):
    import app_settings
    import vlm_secrets
    from vlm_settings_dialog import VlmSettingsDialog

    _qt_app()
    monkeypatch.setattr(vlm_secrets, "read_persisted_secret", lambda ref: (True, "K"))
    # snapshot は「生のセッション値」を使う（get_secret は keyring 値を返しうる）
    monkeypatch.setattr(vlm_secrets, "session_secret", lambda ref: "S")
    calls: list[tuple] = []
    monkeypatch.setattr(
        vlm_secrets, "restore_secret",
        lambda ref, *, session_value, keyring_value, keyring_known=True: calls.append(
            (ref, session_value, keyring_value, keyring_known)) or True)

    settings = app_settings.load_settings(app_settings.get_default_config())
    dialog = VlmSettingsDialog(settings, lambda s, k, **kw: k)
    try:
        dialog._snapshot_secret({"auth": {"secret_ref": "vlm/custom/x"}})
        dialog._restore_touched_secrets()
        assert calls == [("vlm/custom/x", "S", "K", True)]
        assert dialog._secret_snapshots == {}
    finally:
        dialog.close()


# ---------------------------------------------------------------------------
# 3rd review round: locked cells, refused switches, input-line sync, keyring reads
# ---------------------------------------------------------------------------


def test_locked_cell_with_unsaved_text_reports_failure(monkeypatch, tmp_path):
    """#3: 錠中でも未保存の本文を「保存済み」と偽らない（別画像へ持ち越さない）。"""
    import grid_view_widget
    from locale_manager import LocaleManager

    _qt_app()
    lang = Path(grid_view_widget.__file__).resolve().parent.parent / "lang"
    cell = grid_view_widget.ImageEditCellWidget(LocaleManager("en", lang))
    try:
        image = tmp_path / "a.png"
        image.write_bytes(b"x")
        txt = image.with_suffix(".txt")
        txt.write_text("old", encoding="utf-8")
        cell._image_path = image
        cell.set_caption_mode(True)
        cell.caption_edit.setPlainText("typed but unsaved")

        # 錠をかける際の flush が失敗した状態を作る（既存 .txt が読めない）
        real_read = Path.read_text

        def boom(self, *a, **k):
            if self == txt:
                raise OSError("locked")
            return real_read(self, *a, **k)

        monkeypatch.setattr(Path, "read_text", boom)
        cell.set_editing_enabled(False)
        assert cell._editing_enabled is False
        assert cell._save_caption() is False              # 未保存として扱う
        assert cell.load_data(tmp_path / "b.png", 1) is False
        assert cell._image_path == image                  # 切替もしない

        monkeypatch.undo()
        cell.caption_edit.setPlainText("old")             # 未編集なら保存済み扱い
        assert cell._save_caption() is True
    finally:
        cell.deleteLater()


def test_display_page_logs_cells_that_kept_their_previous_image(monkeypatch, tmp_path):
    """#2: 切替を拒否したセルはページ描画側でログに残す（表示のずれを追跡できる）。"""
    import grid_view_widget

    _qt_app()
    logs: list[str] = []
    monkeypatch.setattr(grid_view_widget, "write_debug_log", lambda m, *a, **k: logs.append(str(m)))

    widget = grid_view_widget.GridViewWidget.__new__(grid_view_widget.GridViewWidget)
    widget._image_paths = [_image(tmp_path / "a.png")]
    widget._filtered_image_paths = list(widget._image_paths)
    widget._current_page = 0
    widget._search_text = ""
    widget.cells = [SimpleNamespace(
        load_data=lambda path, idx: False,
        set_search_text=lambda text: None,
        show=lambda: None)]
    widget._update_pagination_controls = lambda: None

    widget._display_page()

    assert any("kept its previous image" in line for line in logs)


def test_typing_a_new_folder_and_failing_keeps_settings_and_list_in_sync(monkeypatch, tmp_path):
    """#4: 手入力の順序（textChanged→editingFinished）でも中止後に食い違わない。"""
    app, window, _ = _make_window(monkeypatch, tmp_path)
    old = tmp_path / "old"
    old.mkdir()
    new = tmp_path / "new"
    new.mkdir()
    try:
        image = _image(old / "a.png")
        txt = image.with_suffix(".txt")
        txt.write_text("original", encoding="utf-8")
        monkeypatch.setattr(window, "_is_text_output_mode", lambda: True)
        window._current_caption_image_path = image
        window._caption_loaded_text = "original"
        window.caption_text_edit.setPlainText("edited")
        window._loaded_input_dir = str(old)

        real_read = Path.read_text

        def boom(self, *a, **k):
            if self == txt:
                raise OSError("locked")
            return real_read(self, *a, **k)

        monkeypatch.setattr(Path, "read_text", boom)
        # 入力欄の textChanged（設定更新）→ editingFinished（切替）の順に再現する
        window._update_input_dir(str(new))
        assert window.settings.paths.input_dir == str(new)
        window._handle_folder_drop(str(new))

        assert window.settings.paths.input_dir == str(old)
        assert window.input_line.text() == str(old)
    finally:
        window.close()
        app.processEvents()


def test_snapshot_records_a_keyring_read_failure_and_restore_keeps_the_key(monkeypatch):
    """#5: 読めなかった keyring を「未登録」と誤認して削除しない。"""
    import vlm_secrets

    store = {(vlm_secrets._SERVICE, "ref"): "K"}
    monkeypatch.setattr(vlm_secrets, "keyring", _FakeKeyring(store))

    # 読み取り失敗を記録し、復元では keyring に触らず「未復元」として残す
    assert vlm_secrets.restore_secret("ref", session_value=None, keyring_value=None,
                                      keyring_known=False) is False
    assert store[(vlm_secrets._SERVICE, "ref")] == "K"


# ---------------------------------------------------------------------------
# 4th review round: clear_data keeps unsaved text, raw session snapshot
# ---------------------------------------------------------------------------


def test_clear_data_keeps_an_unsaved_caption(monkeypatch, tmp_path):
    """#1: 保存に失敗したセルはクリアしない（hide だけで編集を保持）。"""
    import grid_view_widget
    from locale_manager import LocaleManager

    _qt_app()
    lang = Path(grid_view_widget.__file__).resolve().parent.parent / "lang"
    cell = grid_view_widget.ImageEditCellWidget(LocaleManager("en", lang))
    try:
        image = tmp_path / "a.png"
        image.write_bytes(b"x")
        txt = image.with_suffix(".txt")
        txt.write_text("old", encoding="utf-8")
        cell._image_path = image
        cell.set_caption_mode(True)
        cell.caption_edit.setPlainText("typed")

        real_read = Path.read_text

        def boom(self, *a, **k):
            if self == txt:
                raise OSError("locked")
            return real_read(self, *a, **k)

        monkeypatch.setattr(Path, "read_text", boom)
        cell.clear_data()

        assert cell._image_path == image
        assert cell.caption_edit.toPlainText() == "typed"

        monkeypatch.undo()
        cell.clear_data()                       # 保存できれば通常どおりクリア
        assert cell._image_path is None
    finally:
        cell.deleteLater()


def test_snapshot_records_the_raw_session_value(monkeypatch):
    """#2: keyring の値（有効値）をセッション値として記録しない。"""
    import app_settings
    import vlm_secrets
    from vlm_settings_dialog import VlmSettingsDialog

    _qt_app()
    monkeypatch.setattr(vlm_secrets, "read_persisted_secret", lambda ref: (True, "K"))
    monkeypatch.setattr(vlm_secrets, "session_secret", lambda ref: None)
    monkeypatch.setattr(vlm_secrets, "get_secret", lambda ref: "K")

    settings = app_settings.load_settings(app_settings.get_default_config())
    dialog = VlmSettingsDialog(settings, lambda s, k, **kw: k)
    try:
        dialog._snapshot_secret({"auth": {"secret_ref": "vlm/custom/y"}})
        assert dialog._secret_snapshots["vlm/custom/y"] == (None, "K", True)
    finally:
        dialog.close()


def test_session_secret_ignores_the_keyring(monkeypatch):
    import vlm_secrets

    store = {(vlm_secrets._SERVICE, "ref"): "K"}
    monkeypatch.setattr(vlm_secrets, "keyring", _FakeKeyring(store))

    assert vlm_secrets.session_secret("ref") is None     # keyring の K は返さない
    vlm_secrets._session_store["ref"] = "S"
    try:
        assert vlm_secrets.session_secret("ref") == "S"
    finally:
        vlm_secrets._session_store.pop("ref", None)
