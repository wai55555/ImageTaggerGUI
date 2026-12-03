"""v1.0 既定モデル化で食い違った既定値・説明の回帰テスト。

翻訳ローダ側のテストは `test_pixai_v1_translation_map.py` に置いている
（同じ fixture を使うため）。
"""
from __future__ import annotations

import inspect

import pytest


def test_downloader_worker_defaults_to_the_current_model():
    """引数無し構築でもアプリと同じ既定モデルを使う。"""
    pytest.importorskip("PySide6")
    import workers

    default = inspect.signature(workers.DownloaderWorker.__init__).parameters["model_id"].default

    assert default == "pixai-tagger-v1.0"


def test_downloader_worker_default_matches_the_application_default():
    """worker の既定とアプリ設定の既定が食い違うと、引数無し経路だけ古いモデルを掴む。"""
    pytest.importorskip("PySide6")
    import app_settings
    import workers

    default = inspect.signature(workers.DownloaderWorker.__init__).parameters["model_id"].default

    assert default == app_settings.Model().model_id


def test_current_model_entry_docstring_describes_the_v09_fallback():
    """フォールバック先は v0.9 擬似エントリで、表示順の先頭ではない。"""
    pytest.importorskip("PySide6")
    import main_window

    doc = main_window.MainWindow._current_model_entry.__doc__ or ""

    assert "v0.9" in doc
    assert "always first" not in doc
