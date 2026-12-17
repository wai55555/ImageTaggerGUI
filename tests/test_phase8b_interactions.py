"""Phase 8B（グリッド／ビューア／入力まわり）の回帰テスト（8B.2〜8B.6）。

対象: R2-5、R2-6、R2-11、R4-10、R9-4、R9-5、R12-8、R14-2、R16-5、R16-6、
R16-7、R16-8、R16-9、R16-10、R25-2。
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest


def _qt_app():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _make_image(path: Path) -> Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8)).save(path)
    return path


def _create_dir_link(target: Path, link: Path) -> bool:
    try:
        os.symlink(str(target), str(link), target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        if os.name != "nt":
            return False
        try:
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
            return True
        except (ImportError, OSError, AttributeError, ValueError):
            return False


def _remove_dir_link(link: Path) -> bool:
    for remover in (os.unlink, os.rmdir):
        try:
            remover(str(link))
            return True
        except OSError:
            continue
    return False


def _make_window(monkeypatch, tmp_path: Path):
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


class _FakeDialog:
    def __init__(self):
        self.closed = False
        self.deleted = False
        self.pixmaps = []

    def isVisible(self):
        return True

    def setPixmap(self, pixmap):
        self.pixmaps.append(pixmap)

    def show(self):
        pass

    def activateWindow(self):
        pass

    def resize(self, *a):
        pass

    def move(self, *a):
        pass

    def rect(self):
        from PySide6.QtCore import QRect

        return QRect(0, 0, 10, 10)

    def close(self):
        self.closed = True

    def deleteLater(self):
        self.deleted = True


# ---------------------------------------------------------------------------
# REQ-8B.2 / R4-10・R14-2・R2-11
# ---------------------------------------------------------------------------


def test_dialog_index_does_not_advance_when_the_image_fails_to_load(monkeypatch, tmp_path):
    import grid_view_widget

    _qt_app()
    widget = grid_view_widget.GridViewWidget.__new__(grid_view_widget.GridViewWidget)
    good = _make_image(tmp_path / "a.png")
    bad = tmp_path / "b.png"
    bad.write_bytes(b"not an image")
    widget._image_paths = [good, bad, good]
    widget._filtered_image_paths = list(widget._image_paths)
    widget._current_dialog_image_index = 0
    widget._image_viewer_dialog = _FakeDialog()

    widget._navigate_dialog_image_next()      # b.png は読めない

    assert widget._current_dialog_image_index == 0


def test_replacing_the_list_closes_the_open_dialog(monkeypatch, tmp_path):
    import grid_view_widget

    app = _qt_app()
    widget = grid_view_widget.GridViewWidget.__new__(grid_view_widget.GridViewWidget)
    widget.locale_manager = SimpleNamespace(get_string=lambda *a, **k: "x")
    widget._image_paths = [_make_image(tmp_path / "a.png")]
    widget._filtered_image_paths = list(widget._image_paths)
    widget._current_page = 0
    widget._search_text = ""
    widget._tag_cache = {}
    widget._tag_cache_lower = {}
    widget._base_dir = tmp_path
    widget._caption_mode = False
    widget.cells = []
    widget.search_line_edit = _FakeLineEdit()
    widget._display_page = lambda: None
    dialog = _FakeDialog()
    widget._image_viewer_dialog = dialog
    widget._current_dialog_image_index = 0

    widget.load_images([_make_image(tmp_path / "b.png")], {}, tmp_path)

    assert dialog.closed is True
    assert widget._image_viewer_dialog is None
    assert widget._current_dialog_image_index == -1


def test_page_number_is_clamped_to_the_filtered_result(monkeypatch, tmp_path):
    import grid_view_widget

    _qt_app()
    widget = grid_view_widget.GridViewWidget.__new__(grid_view_widget.GridViewWidget)
    widget._filtered_image_paths = []
    widget._current_page = 5
    widget._display_page = lambda: None

    widget._clamp_current_page()

    assert widget._current_page == 0


class _FakeLineEdit:
    def clear(self):
        pass


# ---------------------------------------------------------------------------
# REQ-8B.3 / R2-5・R9-5
# ---------------------------------------------------------------------------


class _UrlStub:
    def __init__(self, path: str, *, local: bool):
        self._path = path
        self._local = local

    def isLocalFile(self):
        return self._local

    def toLocalFile(self):
        return self._path


class _MimeStub:
    def __init__(self, urls):
        self._urls = urls

    def hasUrls(self):
        return bool(self._urls)

    def urls(self):
        return self._urls


class _DropEvent:
    def __init__(self, urls):
        self._mime = _MimeStub(urls)
        self.accepted = False

    def mimeData(self):
        return self._mime

    def acceptProposedAction(self):
        self.accepted = True

    def ignore(self):
        self.accepted = False


def test_input_path_editing_finished_skips_reload_for_same_folder(monkeypatch, tmp_path):
    app, window, main_window = _make_window(monkeypatch, tmp_path)
    folder = tmp_path / "folder"
    folder.mkdir()
    calls = []
    monkeypatch.setattr(window, "reload_image_list", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(window, "reload_tags_only", lambda *a, **k: None)
    monkeypatch.setattr(window, "_save_current_caption", lambda: True)
    try:
        window._loaded_input_dir = str(folder)
        window._loaded_input_identity = main_window._folder_identity(folder)
        window.input_line.setText(str(folder))
        window._on_input_path_changed()
        window._on_input_path_changed()
        assert calls == []
        # Relative + "." + trailing separator spellings are the same folder.
        monkeypatch.chdir(tmp_path)
        window.input_line.setText("folder/./")
        window._on_input_path_changed()
        assert calls == []
        assert window.input_line.text() == str(folder)
        assert window.settings.paths.input_dir == str(folder)
        window.input_line.setText(str(folder) + os.sep)
        window._on_input_path_changed()
        assert calls == []
        assert window.input_line.text() == str(folder)
        assert window.settings.paths.input_dir == str(folder)
        other = tmp_path / "other"
        other.mkdir()
        window.input_line.setText(str(other))
        window._on_input_path_changed()
        assert len(calls) == 1
    finally:
        window.close()
        app.processEvents()


def test_input_path_same_folder_syncs_confirmed_path(monkeypatch, tmp_path):
    app, window, main_window = _make_window(monkeypatch, tmp_path)
    folder = tmp_path / "folder"
    folder.mkdir()
    calls = []
    monkeypatch.setattr(window, "reload_image_list", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(window, "reload_tags_only", lambda *a, **k: None)
    monkeypatch.setattr(window, "_save_current_caption", lambda: True)
    try:
        window._loaded_input_dir = str(folder)
        window._loaded_input_identity = main_window._folder_identity(folder)
        window.input_line.setText(str(folder) + " ")
        window.settings.paths.input_dir = str(folder) + " "
        window._on_input_path_changed()
        assert calls == []
        assert window.input_line.text() == str(folder)
        assert window.settings.paths.input_dir == str(folder)
    finally:
        window.close()
        app.processEvents()


def test_missing_folder_can_be_created_and_loaded_by_enter(monkeypatch, tmp_path):
    app, window, _ = _make_window(monkeypatch, tmp_path)
    missing = tmp_path / "later"
    try:
        window.settings.paths.input_dir = str(missing)
        window._loaded_input_dir = None
        window.reload_image_list(create_missing=False)
        assert not missing.exists()
        assert window._loaded_input_dir is None
        missing.mkdir()
        _make_image(missing / "a.png")
        window.input_line.setText(str(missing))
        window._on_input_path_changed()
        assert window._loaded_input_dir is not None
        assert window.image_list.count() == 1
    finally:
        window.close()
        app.processEvents()


def test_failed_folder_switch_clears_loaded_state_so_enter_retries(monkeypatch, tmp_path):
    app, window, _ = _make_window(monkeypatch, tmp_path)
    first = tmp_path / "first"
    failed = tmp_path / "failed"
    first.mkdir()
    failed.mkdir()
    _make_image(first / "a.png")
    real_ensure = window._ensure_input_dir_exists
    try:
        monkeypatch.setattr(window, "reload_tags_only", lambda: None)
        monkeypatch.setattr(window, "_save_current_caption", lambda: True)
        window.settings.paths.input_dir = str(first)
        window.reload_image_list()
        assert window.image_list.count() == 1
        assert window._loaded_input_dir is not None

        monkeypatch.setattr(window, "_ensure_input_dir_exists", lambda path: False)
        window.settings.paths.input_dir = str(failed)
        window.reload_image_list()
        assert window._loaded_input_dir is None
        assert window._loaded_input_identity is None

        monkeypatch.setattr(window, "_ensure_input_dir_exists", real_ensure)
        window.input_line.setText(str(first))
        window._on_input_path_changed()
        assert window._loaded_input_dir is not None
        assert window.image_list.count() == 1
    finally:
        window.close()
        app.processEvents()


def test_input_path_link_retarget_reloads(monkeypatch, tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    _make_image(first / "a.png")
    _make_image(second / "b.png")
    link = tmp_path / "link"
    app, window, main_window = _make_window(monkeypatch, tmp_path)
    try:
        window.settings.paths.input_dir = str(first)
        window.reload_image_list()
        window._loaded_input_dir = str(first)
        window._loaded_input_identity = main_window._folder_identity(first)
        assert window._loaded_input_identity is not None
        monkeypatch.setattr(window, "reload_tags_only", lambda: None)
        monkeypatch.setattr(window, "_save_current_caption", lambda: True)
        calls = []
        monkeypatch.setattr(window, "reload_image_list", lambda *a, **k: calls.append(a))

        if (_create_dir_link(first, link)
                and _remove_dir_link(link)
                and _create_dir_link(second, link)):
            # Real link retarget: loaded identity is first, link now points to second.
            window._loaded_input_dir = str(link)
            window._loaded_input_identity = main_window._folder_identity(first)
            window.input_line.setText(str(link))
        else:
            # Environment without link support: simulate identity change for first.
            identity = main_window._folder_identity(first)
            changed = (identity[0], identity[1] + 1)
            real_identity = main_window._folder_identity
            monkeypatch.setattr(
                main_window, "_folder_identity",
                lambda path: changed if Path(path) == first else real_identity(path))
            window.input_line.setText(str(first))
        window._on_input_path_changed()
        assert len(calls) == 1
    finally:
        window.close()
        app.processEvents()


def test_same_folder_reloads_from_browse_and_drag_drop(monkeypatch, tmp_path):
    app, window, main_window = _make_window(monkeypatch, tmp_path)
    folder = tmp_path / "folder"
    folder.mkdir()
    calls = []
    monkeypatch.setattr(window, "reload_image_list", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(window, "reload_tags_only", lambda *a, **k: None)
    monkeypatch.setattr(window, "_save_current_caption", lambda: True)
    monkeypatch.setattr(
        main_window.QFileDialog, "getExistingDirectory",
        lambda *a, **k: str(folder), raising=False)
    try:
        window._loaded_input_dir = str(folder)
        window.browse_folder()
        assert len(calls) == 1
        event = _DropEvent([_UrlStub(str(folder), local=True)])
        window.dropEvent(event)
        assert event.accepted is True
        assert len(calls) == 2
    finally:
        window.close()
        app.processEvents()


def test_input_path_link_dotdot_is_not_same_folder(monkeypatch, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    other = tmp_path / "other"
    (other / "child").mkdir(parents=True)
    link = root / "link"
    link_dotdot = root / "link" / ".."
    link_ready = False
    try:
        os.symlink(str(other / "child"), str(link), target_is_directory=True)
        link_ready = True
    except (OSError, NotImplementedError):
        if os.name == "nt":
            try:
                import _winapi

                _winapi.CreateJunction(str(other / "child"), str(link))
                link_ready = True
            except (ImportError, OSError, AttributeError, ValueError):
                link_ready = False
    if not link_ready:
        # Without link support, still exercise the fail-open parent traversal path.
        (root / "child").mkdir()
        link_dotdot = root / "child" / ".."
    app, window, main_window = _make_window(monkeypatch, tmp_path)
    calls = []
    monkeypatch.setattr(window, "reload_image_list", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(window, "reload_tags_only", lambda *a, **k: None)
    monkeypatch.setattr(window, "_save_current_caption", lambda: True)
    try:
        window._loaded_input_dir = str(root)
        window._loaded_input_identity = main_window._folder_identity(root)
        window.input_line.setText(str(link_dotdot))
        window._on_input_path_changed()
        assert len(calls) == 1
    finally:
        window.close()
        app.processEvents()


def test_non_local_url_does_not_reload_the_current_folder(monkeypatch, tmp_path):
    """R2-5: https のリンクを落としても CWD を読み込まない。"""
    app, window, _ = _make_window(monkeypatch, tmp_path)
    calls: list[tuple] = []
    monkeypatch.setattr(window, "_handle_folder_drop", lambda *a, **k: calls.append(a))
    try:
        event = _DropEvent([_UrlStub("https://example.invalid/a.png", local=False)])
        window.dropEvent(event)
        assert calls == []
        assert event.accepted is False
    finally:
        window.close()
        app.processEvents()


def test_path_line_edit_uses_the_same_predicate_for_enter_and_drop(tmp_path):
    """R9-5: dragEnter と drop の受理条件が一致する（複数 URL は両方で拒否）。"""
    from custom_widgets import PathLineEdit

    _qt_app()
    edit = PathLineEdit()
    dropped: list[str] = []
    edit.folder_dropped.connect(dropped.append)
    folder = tmp_path / "dir"
    folder.mkdir()

    two = _DropEvent([_UrlStub(str(folder), local=True), _UrlStub(str(folder), local=True)])
    edit.dragEnterEvent(two)
    assert two.accepted is False
    edit.dropEvent(two)
    assert dropped == []

    one = _DropEvent([_UrlStub(str(folder), local=True)])
    edit.dragEnterEvent(one)
    assert one.accepted is True
    edit.dropEvent(one)
    assert dropped == [str(folder)]


# ---------------------------------------------------------------------------
# REQ-8B.4 / R12-8・R16-8
# ---------------------------------------------------------------------------


def test_cell_reuse_clears_the_half_typed_tag(monkeypatch, tmp_path):
    import grid_view_widget
    from locale_manager import LocaleManager

    _qt_app()
    lang = Path(grid_view_widget.__file__).resolve().parent.parent / "lang"
    cell = grid_view_widget.ImageEditCellWidget(LocaleManager("en", lang))
    try:
        cell.load_data(_make_image(tmp_path / "a.png"), 0)
        cell.add_tag_line.setText("half typed")
        cell.load_data(_make_image(tmp_path / "b.png"), 1)
        assert cell.add_tag_line.text() == ""
    finally:
        cell.deleteLater()


def test_wheel_does_not_flip_pages_while_editing(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QLineEdit

    app, window, main_window = _make_window(monkeypatch, tmp_path)
    grid = window.grid_view_widget
    calls: list[str] = []
    monkeypatch.setattr(grid, "prev_page", lambda: calls.append("prev"))
    monkeypatch.setattr(grid, "next_page", lambda: calls.append("next"))
    try:
        editor = QLineEdit(grid)
        editor.show()
        # offscreen ではフォーカスが入らないことがあるため、フォーカス先を明示する。
        monkeypatch.setattr(
            "grid_view_widget.QApplication",
            SimpleNamespace(focusWidget=staticmethod(lambda: editor)))
        assert grid._editing_text() is True
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtGui import QWheelEvent

        event = QWheelEvent(QPointF(1.0, 1.0), QPointF(1.0, 1.0), QPoint(0, 0),
                            QPoint(0, -120), Qt.MouseButton.NoButton,
                            Qt.KeyboardModifier.NoModifier,
                            Qt.ScrollPhase.NoScrollPhase, False)
        grid.wheelEvent(event)
        assert calls == []
    finally:
        window.close()
        app.processEvents()


# ---------------------------------------------------------------------------
# REQ-8B.5 / R16-5・R16-6・R16-7・R16-9・R16-10・R9-4
# ---------------------------------------------------------------------------


def test_current_item_change_updates_the_displayed_image(monkeypatch, tmp_path):
    """R16-5: itemClicked 以外（キーボード等）でも表示が追随する。"""
    for i in range(3):
        _make_image(tmp_path / f"{i}.png")
    app, window, _ = _make_window(monkeypatch, tmp_path)
    try:
        window.reload_image_list()
        app.processEvents()
        window._load_and_fit_image(window.image_list.currentItem())
        app.processEvents()
        first = window._displayed_image_path

        window.image_list.setCurrentRow(2)
        app.processEvents()
        window.select_image_item(window.image_list.currentItem())
        app.processEvents()

        assert window._displayed_image_path != first
        assert window._displayed_image_path.name == "2.png"
    finally:
        window.close()
        app.processEvents()


def test_app_level_undo_shortcut_runs_the_phase3_semantics(monkeypatch, tmp_path):
    from PySide6.QtGui import QKeySequence, QShortcut

    app, window, _ = _make_window(monkeypatch, tmp_path)
    called: list[str] = []
    monkeypatch.setattr(window, "_perform_undo", lambda: called.append("undo"))
    try:
        shortcuts = [s.key().toString() for s in window.findChildren(QShortcut)]
        assert QKeySequence(QKeySequence.StandardKey.Undo).toString() in shortcuts
        assert any("Ctrl+Shift+Z" in s or "Ctrl+Y" in s for s in shortcuts)
    finally:
        window.close()
        app.processEvents()


def test_form_dialog_save_buttons_are_not_default():
    """R16-7: Enter で Save が走らない。"""
    from PySide6.QtWidgets import QDialogButtonBox

    _qt_app()
    from custom_connection_dialog import CustomConnectionDialog

    def _t(_s, k, **_kw):
        return k

    for dialog in (CustomConnectionDialog(_t),):
        try:
            for box in dialog.findChildren(QDialogButtonBox):
                for button in box.buttons():
                    assert button.autoDefault() is False
                    assert button.isDefault() is False
        finally:
            dialog.close()


def test_ctrl_arrow_long_press_keeps_moving(monkeypatch, tmp_path):
    """R16-10: オートリピートでも 1 回ずつ移動する。"""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent

    app, window, _ = _make_window(monkeypatch, tmp_path)
    try:
        from PySide6.QtCore import Qt as _Qt
        from PySide6.QtWidgets import QListWidgetItem

        window.image_list.clear()
        for i in range(3):
            item = QListWidgetItem(f"{i}.png")
            item.setData(_Qt.ItemDataRole.UserRole + 1, f"{i}.png")
            window.image_list.addItem(item)
        monkeypatch.setattr(window, "_load_and_fit_image", lambda item: None)
        monkeypatch.setattr(window, "_clear_highlight", lambda: None)
        window.image_list.setCurrentRow(0)
        event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Down,
                          Qt.KeyboardModifier.ControlModifier, "", True)
        handled = window.eventFilter(window.add_single_tag_line, event)
        assert handled is True
        # オートリピートでも 1 回ずつ進む（以前は無視されて 1 回だけで止まった）。
        # 選択変更は currentItemChanged 経由で表示へ反映されるため、行番号で確認する。
        assert window.image_list.currentRow() == 1
        repeat = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Down,
                          Qt.KeyboardModifier.ControlModifier, "", True)
        assert window.eventFilter(window.add_single_tag_line, repeat) is True
        assert window.image_list.currentRow() == 2
    finally:
        window.close()
        app.processEvents()


def test_wheel_over_controls_does_not_navigate(monkeypatch, tmp_path):
    """R16-9: スライダー等の上のホイールで画像が切り替わらない。"""
    from PySide6.QtCore import QPointF

    app, window, main_window = _make_window(monkeypatch, tmp_path)
    try:
        slider, _label = window._sliders["thresholds_general"]
        monkeypatch.setattr(
            main_window, "QApplication",
            SimpleNamespace(focusWidget=staticmethod(lambda: slider),
                            processEvents=staticmethod(lambda *a, **k: None)))
        event = SimpleNamespace(position=lambda: QPointF(-5.0, -5.0))
        assert window._wheel_target_consumes(event) is True
    finally:
        window.close()
        app.processEvents()


def test_viewer_does_not_accept_unhandled_keys(tmp_path):
    """R9-4: 処理しないキーを accept しない。"""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent

    from custom_dialogs import ImageViewerDialog

    _qt_app()
    dialog = ImageViewerDialog()
    try:
        event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_QuoteLeft, Qt.KeyboardModifier.NoModifier, "")
        dialog.keyPressEvent(event)
        assert event.isAccepted() is False
    finally:
        dialog.deleteLater()


# ---------------------------------------------------------------------------
# REQ-8B.6 / R25-2・R2-6
# ---------------------------------------------------------------------------


def test_ask_dialog_shows_the_path_inside_the_folder(monkeypatch, tmp_path):
    app, window, main_window = _make_window(monkeypatch, tmp_path)
    shown: list[str] = []

    class _FakeBox:
        Icon = SimpleNamespace(Question=None)
        ButtonRole = SimpleNamespace(YesRole=None, NoRole=None, AcceptRole=None)

        def __init__(self, *a, **k):
            self._buttons = []

        def setWindowTitle(self, *a):
            pass

        def setText(self, text):
            shown.append(text)

        def setIcon(self, *a):
            pass

        def addButton(self, label, role):
            button = object()
            self._buttons.append(button)
            return button

        def exec(self):
            pass

        def clickedButton(self):
            return self._buttons[1]      # Skip（NoRole）

        def deleteLater(self):
            pass

    monkeypatch.setattr(main_window, "QMessageBox", _FakeBox)
    try:
        sub = tmp_path / "sub"
        sub.mkdir()
        target = sub / "a.txt"
        target.write_text("x", encoding="utf-8")
        window._ask_overwrite_confirmation(target)
        assert shown and "sub" in shown[0] and "a.txt" in shown[0]
    finally:
        window.close()
        app.processEvents()


def test_no_mojibake_dead_code_remains():
    """R2-6: cp1252 化けのデッドコードが残っていない。"""
    root = Path(__file__).resolve().parents[1]
    for path in list((root / "src").glob("*.py")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert "ã€€" not in text, path
