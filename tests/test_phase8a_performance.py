"""Phase 8A（性能）の回帰テスト。

対象: REQ-8A.2〜8A.4（R1-5、R1-6、R12-1〜R12-4、G）。
計測は tools/bench_phase8a.py（付録 C.3 の固定条件）で行い、ここでは
「余計な仕事をしていないこと」を構造として固定する。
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


def _make_image(path: Path) -> Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8)).save(path)
    return path


def _make_window(monkeypatch, tmp_path: Path):
    app = _qt_app()
    from tagger_engine import providers as onnx_providers

    import main_window

    monkeypatch.setattr(onnx_providers, "has_nvidia_gpu", lambda *a, **k: False)
    monkeypatch.setattr(main_window.MainWindow, "_maybe_prompt_gpu_setup", lambda self: None)
    monkeypatch.setattr(main_window.MainWindow, "_maybe_prompt_update_check", lambda self: None)
    window = main_window.MainWindow()
    window.resize(1000, 700)
    app.processEvents()
    window.settings.paths.input_dir = str(tmp_path)
    window.update_log = lambda *a, **k: None
    return app, window, main_window


# ---------------------------------------------------------------------------
# REQ-8A.2 / R1-5: 1 ファイルの変更で全件再構築しない
# ---------------------------------------------------------------------------


def test_grid_tag_change_updates_only_the_entry(monkeypatch, tmp_path):
    app, window, _main_window = _make_window(monkeypatch, tmp_path)
    try:
        image = _make_image(tmp_path / "a.png")
        _make_image(tmp_path / "b.png")
        window.settings.paths.input_dir = str(tmp_path)
        window.reload_image_list()
        app.processEvents()

        def boom():
            raise AssertionError("_build_tag_cache must not run for a single-file change")

        monkeypatch.setattr(window, "_build_tag_cache", boom)
        window._tag_cache = {"a.png": set(), "b.png": set()}
        (tmp_path / "a.txt").write_text("solo", encoding="utf-8")

        window._on_gridview_tags_added(image, ["solo"])

        assert window._tag_cache["a.png"] == {"solo"}
    finally:
        window.close()
        app.processEvents()


# ---------------------------------------------------------------------------
# REQ-8A.2 / R1-6: 検索はデバウンスされ、小文字キャッシュを使う
# ---------------------------------------------------------------------------


def test_search_is_debounced(monkeypatch, tmp_path):
    app, window, _ = _make_window(monkeypatch, tmp_path)
    grid = window.grid_view_widget
    try:
        grid._image_paths = [_make_image(tmp_path / "a.png"), _make_image(tmp_path / "b.png")]
        grid._filtered_image_paths = list(grid._image_paths)
        grid._base_dir = tmp_path
        grid.update_tag_cache({"a.png": {"solo"}, "b.png": {"duo"}})

        grid._on_search_changed("sol")

        # タイマー満了前はフィルタしない（キー入力ごとに全走査しない）
        assert grid._filtered_image_paths == grid._image_paths
        grid._run_search()
        assert [p.name for p in grid._filtered_image_paths] == ["a.png"]
    finally:
        window.close()
        app.processEvents()


def test_lowercase_cache_matches_the_uncached_result():
    import grid_view_widget

    base = Path("/tmp/base")
    paths = [base / "a.png", base / "b.png"]
    cache = {"a.png": {"Solo", "Blue Eyes"}, "b.png": {"Duo"}}
    lower = {k: {t.lower() for t in v} for k, v in cache.items()}

    assert (grid_view_widget.filter_images_by_tag(paths, cache, "solo", base)
            == grid_view_widget.filter_images_by_tag(paths, cache, "solo", base,
                                                     tags_lower_cache=lower))
    assert (grid_view_widget.filter_images_by_tag(paths, cache, "blue,eyes", base)
            == grid_view_widget.filter_images_by_tag(paths, cache, "blue,eyes", base,
                                                     tags_lower_cache=lower))


# ---------------------------------------------------------------------------
# REQ-8A.3 / R12-1: リサイズは保持済み pixmap から作り直す（再デコードしない）
# ---------------------------------------------------------------------------


def test_resize_does_not_decode_the_image_again(monkeypatch, tmp_path):
    app, window, main_window = _make_window(monkeypatch, tmp_path)
    try:
        _make_image(tmp_path / "a.png")
        window.settings.paths.input_dir = str(tmp_path)
        window.reload_image_list()
        app.processEvents()
        window._load_and_fit_image(window.image_list.currentItem())
        app.processEvents()
        assert window._original_image_pixmap is not None

        def boom(*_a, **_k):
            raise AssertionError("resize must not decode the image again")

        monkeypatch.setattr(main_window, "QImage", boom)
        window._handle_resize_debounced()
        app.processEvents()
    finally:
        window.close()
        app.processEvents()


# ---------------------------------------------------------------------------
# REQ-8A.3 / G: セルは元 pixmap を保持し、パスが変わったときだけ読み直す
# ---------------------------------------------------------------------------


def test_cell_keeps_the_decoded_pixmap(monkeypatch, tmp_path):
    import grid_view_widget
    from locale_manager import LocaleManager

    _qt_app()
    calls: list[str] = []

    class _FakePixmap:
        def __init__(self, path=""):
            calls.append(str(path))

        def isNull(self):
            return False

        def scaled(self, *a, **k):
            return self

    class _LabelSink:
        """setPixmap/width/height だけを持つ差し替え（QPixmap の偽物を受け取る）。"""

        def setPixmap(self, pixmap):
            self.pixmap = pixmap

        def width(self):
            return 200

        def height(self):
            return 140

        def size(self):
            from PySide6.QtCore import QSize

            return QSize(200, 140)

    monkeypatch.setattr(grid_view_widget, "QPixmap", _FakePixmap)
    lang = Path(grid_view_widget.__file__).resolve().parent.parent / "lang"
    cell = grid_view_widget.ImageEditCellWidget(LocaleManager("en", lang))
    try:
        cell.image_label = _LabelSink()
        image = _make_image(tmp_path / "a.png")
        cell.resize(220, 180)
        cell.load_data(image, 0)
        first = len(calls)
        cell._rescale_image()
        cell._rescale_image()
        assert len(calls) == first       # 2 回目以降はデコードしない

        cell.load_data(_make_image(tmp_path / "b.png"), 1)
        assert len(calls) > first        # パスが変わったら読み直す
    finally:
        cell.deleteLater()


# ---------------------------------------------------------------------------
# REQ-8A.4 / R12-4: フォルダ走査は 1 周（結果の集合と順序は同じ）
# ---------------------------------------------------------------------------


def test_folder_scan_matches_the_previous_result(monkeypatch, tmp_path):
    app, window, _ = _make_window(monkeypatch, tmp_path)
    try:
        _make_image(tmp_path / "a.png")
        _make_image(tmp_path / "sub" / "b.png")
        (tmp_path / "c.txt").write_text("x", encoding="utf-8")

        found = window._get_image_paths(tmp_path)

        expected = sorted([tmp_path / "a.png", tmp_path / "sub" / "b.png"])
        assert found == expected
    finally:
        window.close()
        app.processEvents()


# ---------------------------------------------------------------------------
# REQ-8A.4 / R12-2: ホバーの解除は直前に塗った項目だけ
# ---------------------------------------------------------------------------


def test_clear_highlight_only_touches_painted_items(monkeypatch, tmp_path):
    app, window, _ = _make_window(monkeypatch, tmp_path)
    try:
        for name in ("a.png", "b.png", "c.png"):
            _make_image(tmp_path / name)
        window.settings.paths.input_dir = str(tmp_path)
        window.reload_image_list()
        app.processEvents()
        window.image_list.setCurrentItem(window.image_list.item(2))  # c.png を選択
        window._tag_cache = {"a.png": {"solo"}, "b.png": {"solo"}, "c.png": set()}

        touched: list[str] = []
        real_item = window.image_list.item

        def item(i):
            it = real_item(i)
            if it is not None:
                original = it.setBackground

                def setBackground(brush, _it=it, _orig=original):
                    touched.append(_it.text())
                    return _orig(brush)

                it.setBackground = setBackground
            return it

        monkeypatch.setattr(window.image_list, "item", item)
        window._highlight_files_for_tag("solo")
        touched.clear()
        window._clear_highlight()

        assert sorted(touched) == ["a.png", "b.png"]   # 塗った 2 件だけを戻す
    finally:
        window.close()
        app.processEvents()
