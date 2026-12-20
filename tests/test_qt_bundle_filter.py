"""Tests for the PySide6 bundle filter used by ImageTaggerGUI.spec."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _filter_module():
    path = ROOT / "tools" / "qt_bundle_filter.py"
    spec = importlib.util.spec_from_file_location("_qt_bundle_filter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _entry(name):
    return (name, "src", "BINARY")


def _base_entries():
    names = [
        "PySide6/translations/qt_ja.qm",
        "PySide6/translations/qt_help_ja.qm",
        "PySide6/translations/qtbase_ja.qm",
        "PySide6/translations/qt_en.qm",
        "PySide6/translations/qt_help_en.qm",
        "PySide6/translations/qtbase_en.qm",
        "PySide6/plugins/platforms/qwindows.dll",
        "PySide6/plugins/styles/qmodernwindowsstyle.dll",
        "PySide6/plugins/imageformats/qico.dll",
        "PySide6/plugins/imageformats/qjpeg.dll",
        "PySide6/plugins/imageformats/qwebp.dll",
        "PySide6/QtCore.pyd",
        "_internal/models/example/model_config.json",
    ]
    return [_entry(name) for name in names]


def test_qt_bundle_filter_drops_unused_and_keeps_required():
    mod = _filter_module()
    entries = _base_entries() + [
        _entry("PySide6/translations/qtbase_de.qm"),
        _entry("PySide6/plugins/platforms/qminimal.dll"),
        _entry("PySide6/plugins/tls/qopensslbackend.dll"),
        _entry("PySide6/plugins/imageformats/qsvg.dll"),
        _entry("PySide6/plugins/iconengines/qsvgicon.dll"),
        _entry("PySide6/Qt6Svg.dll"),
        _entry("PySide6/opengl32sw.dll"),
    ]
    filtered = mod.filter_qt_entries(entries)
    names = [entry[0] for entry in filtered]
    assert "PySide6/QtCore.pyd" in names
    assert "_internal/models/example/model_config.json" in names
    assert "PySide6/translations/qtbase_de.qm" not in names
    assert "PySide6/plugins/platforms/qminimal.dll" not in names
    assert "PySide6/plugins/imageformats/qsvg.dll" not in names
    assert "PySide6/plugins/iconengines/qsvgicon.dll" not in names
    assert "PySide6/Qt6Svg.dll" not in names
    assert "PySide6/opengl32sw.dll" not in names
    mod.validate_qt_entries(filtered)


def test_qt_bundle_filter_validation_rejects_missing_required():
    mod = _filter_module()
    missing_required = [
        entry for entry in _base_entries()
        if not entry[0].endswith("qwindows.dll")]
    with pytest.raises(SystemExit):
        mod.validate_qt_entries(missing_required)
    with pytest.raises(SystemExit):
        mod.validate_qt_entries([])


def test_qt_bundle_filter_validation_rejects_excluded_payloads():
    mod = _filter_module()
    with pytest.raises(SystemExit):
        mod.validate_qt_entries(
            _base_entries() + [_entry("PySide6/Qt/opengl32sw.dll")])
    with pytest.raises(SystemExit):
        mod.validate_qt_entries(
            _base_entries() + [_entry("PySide6/plugins/imageformats/qsvg.dll")])
    with pytest.raises(SystemExit):
        mod.validate_qt_entries(
            _base_entries() + [_entry("PySide6/translations/qtbase_de.qm")])
