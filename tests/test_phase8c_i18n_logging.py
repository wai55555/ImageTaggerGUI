"""Phase 8C（i18n／ログ／観測可能性）の回帰テスト。

対象: R4-8、R7-1〜R7-3、R7-5、R7-7、R8-4〜R8-7、R14-6、R17-3、R18-6、M、P。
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


# ---------------------------------------------------------------------------
# REQ-8C.2 / R4-8: 裸の % を含む翻訳値でも落ちない
# ---------------------------------------------------------------------------


def test_percent_in_a_translation_does_not_raise(tmp_path):
    from locale_manager import LocaleManager

    lang = tmp_path / "lang"
    lang.mkdir()
    (lang / "en.ini").write_text("[S]\nK = 100% done {name}\n", encoding="utf-8")
    manager = LocaleManager("en", lang)
    assert manager.get_string("S", "K", name="x") == "100% done x"


def test_broken_placeholder_returns_the_raw_text(tmp_path):
    from locale_manager import LocaleManager

    lang = tmp_path / "lang"
    lang.mkdir()
    (lang / "en.ini").write_text("[S]\nK = hello {missing}\n", encoding="utf-8")
    manager = LocaleManager("en", lang)
    assert manager.get_string("S", "K") == "hello {missing}"


# ---------------------------------------------------------------------------
# REQ-8C.4 / R7-7・R14-6・R17-3
# ---------------------------------------------------------------------------


def test_log_messages_are_html_escaped(monkeypatch, tmp_path):
    from tagger_engine import providers as onnx_providers

    import main_window

    app = _qt_app()
    monkeypatch.setattr(onnx_providers, "has_nvidia_gpu", lambda *a, **k: False)
    monkeypatch.setattr(main_window.MainWindow, "_maybe_prompt_gpu_setup", lambda self: None)
    monkeypatch.setattr(main_window.MainWindow, "_maybe_prompt_update_check", lambda self: None)
    window = main_window.MainWindow()
    app.processEvents()
    try:
        window.update_log("<b>not bold</b> & <i>x</i>", "red")
        html = window.log_output.toHtml()
        assert "&lt;b&gt;" in html
        assert "&amp;" in html
    finally:
        window.close()
        app.processEvents()


def test_debug_log_keeps_traceback_indentation(monkeypatch, tmp_path):
    import utils

    log_path = tmp_path / "debug_log.txt"
    monkeypatch.setattr(utils, "LOG_FILE_PATH", log_path)
    monkeypatch.setattr(utils, "_LOG_FH", None)
    monkeypatch.setattr(utils, "get_debug_settings",
                        lambda: type("S", (), {"debug_log_enabled": True})())
    try:
        utils.write_debug_log("Traceback:\n  File \"a.py\", line 1\n    raise ValueError\nValueError: x")
        text = log_path.read_text(encoding="utf-8")
        assert "    raise ValueError" in text          # 行頭インデントが残る
    finally:
        utils._LOG_FH = None


def test_logger_does_not_raise_when_stderr_is_missing(monkeypatch, tmp_path):
    import sys

    import utils

    monkeypatch.setattr(utils, "LOG_FILE_PATH", tmp_path / "debug_log.txt")
    monkeypatch.setattr(utils, "_LOG_FH", None)
    monkeypatch.setattr(utils, "get_debug_settings",
                        lambda: type("S", (), {"debug_log_enabled": True})())
    monkeypatch.setattr(sys, "stderr", None)

    def boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr("builtins.open", boom)
    utils.write_debug_log("x")          # 例外を投げない
    utils._LOG_FH = None


# ---------------------------------------------------------------------------
# REQ-8C.5 / R18-6: 翻訳列の順序は 1 箇所
# ---------------------------------------------------------------------------


def test_translation_order_has_a_single_source():
    import locale_manager

    assert locale_manager.translation_index("日本語") == 0
    assert locale_manager.translation_index("한국어") == 7
    assert locale_manager.translation_index("nope") == -1
    # 各所の実装は locale_manager に委譲している（重複定義が無い）
    for path in ("src/main_window.py", "src/tag_panel.py", "src/grid_view_widget.py"):
        text = Path(path).read_text(encoding="utf-8")
        assert "lang_map = {" not in text, path


# ---------------------------------------------------------------------------
# REQ-8C.3 / R7-2: 読めなかったことを「空フォルダ」と区別して知らせる
# ---------------------------------------------------------------------------


def test_tag_loader_reports_unreadable_files(tmp_path):
    from PIL import Image

    import workers

    Image.new("RGB", (4, 4)).save(tmp_path / "a.png")
    bad = tmp_path / "a.txt"
    bad.write_bytes(b"\xff\xfe\x00bad")          # utf-8-sig で読めないバイト列

    messages: list[tuple[str, str]] = []
    loaded: list[list] = []
    loader = workers.TagLoader(tmp_path, lambda s, k, **kw: k)
    loader.log_message.connect(lambda m, c: messages.append((m, c)))
    loader.tags_loaded.connect(loaded.append)
    loader.run()

    assert any("TagLoader_Some_Files_Failed" in m for m, _ in messages)
    assert loaded == [[]]                        # シグナルの形は変えない（KEEP-2）


# ---------------------------------------------------------------------------
# REQ-8C.7 / P: custom prompt 有効時は prompt_mode も overridden
# ---------------------------------------------------------------------------


def test_prompt_mode_is_overridden_by_a_custom_prompt():
    from vlm_profiles import GenerationProfile
    from vlm_prompt_preview import build_prompt_preview

    preview = build_prompt_preview(GenerationProfile(custom_system_prompt="be brief"))
    settings = {item.name: item for item in preview.settings}
    assert settings["prompt_mode"].overridden is True

    plain = build_prompt_preview(GenerationProfile())
    assert {item.name: item for item in plain.settings}["prompt_mode"].overridden is False
