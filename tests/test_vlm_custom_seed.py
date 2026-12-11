"""One-time example custom connection (REQ-C1/C2)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import vlm_config
from app_settings import Vlm
from vlm_connections import ConnectionKind, VlmConnection


def _isolate(monkeypatch, tmp_path) -> Path:
    path = tmp_path / "vlm_connections.json"
    monkeypatch.setattr(vlm_config, "VLM_CONNECTIONS_PATH", path)
    vlm_config._clear_problem(path.name)
    return path


def test_seed_is_inserted_once_and_has_the_required_defaults(monkeypatch, tmp_path):
    path = _isolate(monkeypatch, tmp_path)
    settings = Vlm()
    assert vlm_config.ensure_seed_custom_connection(settings) is True
    assert settings.custom_connections_seeded is True
    saved = vlm_config.load_custom_connections()
    assert len(saved) == 1
    conn = VlmConnection.from_mapping(saved[0])
    assert conn.connection_id == vlm_config.SEED_CUSTOM_CONNECTION_ID
    assert conn.display_name == "local test"
    assert conn.kind is ConnectionKind.CUSTOM_LOCAL
    assert conn.protocol == "openai_chat_completions"
    assert conn.base_url == "http://127.0.0.1:8080/v1"
    assert conn.model_id == ""
    assert conn.auth.type == "none"
    assert conn.is_custom is True

    assert vlm_config.ensure_seed_custom_connection(settings) is False
    assert len(vlm_config.load_custom_connections()) == 1
    assert path.is_file()


def test_existing_custom_connections_are_not_replaced(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    existing = [{
        "connection_id": "custom-user", "display_name": "user",
        "kind": "custom_external", "protocol": "openai_chat_completions",
        "base_url": "https://example.invalid/v1", "model_id": "m",
        "auth": {"type": "none"},
    }]
    assert vlm_config.save_custom_connections(existing) is True
    settings = Vlm()
    assert vlm_config.ensure_seed_custom_connection(settings) is True
    assert settings.custom_connections_seeded is True
    saved = vlm_config.load_custom_connections()
    assert [c["connection_id"] for c in saved] == ["custom-user"]

    # Deleting all custom connections after the one-time marker must not reseed.
    vlm_config.save_custom_connections([])
    assert vlm_config.ensure_seed_custom_connection(settings) is False
    assert vlm_config.load_custom_connections() == []


def test_deleted_seed_is_not_recreated(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    settings = Vlm()
    assert vlm_config.ensure_seed_custom_connection(settings) is True
    assert vlm_config.save_custom_connections([]) is True
    assert vlm_config.ensure_seed_custom_connection(settings) is False
    assert vlm_config.load_custom_connections() == []


def test_broken_connection_file_is_not_overwritten_by_seeding(monkeypatch, tmp_path):
    path = _isolate(monkeypatch, tmp_path)
    path.write_text("{broken", encoding="utf-8")
    before = path.read_bytes()
    settings = Vlm()
    assert vlm_config.ensure_seed_custom_connection(settings) is False
    assert path.read_bytes() == before
    assert settings.custom_connections_seeded is False
    assert "vlm_connections.json" in vlm_config.load_problems()


def test_seed_round_trips_through_the_normal_custom_connection_format(
        monkeypatch, tmp_path):
    path = _isolate(monkeypatch, tmp_path)
    settings = Vlm()
    assert vlm_config.ensure_seed_custom_connection(settings) is True
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["version"] == vlm_config.VLM_CONNECTIONS_VERSION
    assert payload["connections"][0]["display_name"] == "local test"


def test_invalid_entries_are_not_overwritten_by_seeding(monkeypatch, tmp_path):
    path = _isolate(monkeypatch, tmp_path)
    original = json.dumps({"version": 1, "connections": [{"display_name": "bad"}]})
    path.write_text(original, encoding="utf-8")
    settings = Vlm()
    assert vlm_config.ensure_seed_custom_connection(settings) is False
    assert path.read_text(encoding="utf-8") == original
    assert "vlm_connections.json" in vlm_config.load_problems()


def test_seed_marker_round_trips_and_deletion_stays_deleted(monkeypatch, tmp_path):
    import app_settings
    _isolate(monkeypatch, tmp_path)
    config = tmp_path / "config.ini"
    monkeypatch.setattr(app_settings, "CONFIG_PATH", config)
    settings = app_settings.load_settings(app_settings.get_default_config())
    assert vlm_config.ensure_seed_custom_connection(settings.vlm) is True
    assert app_settings.save_config(settings) is True
    reloaded = app_settings.load_settings(app_settings.load_config())
    assert reloaded.vlm.custom_connections_seeded is True
    assert vlm_config.save_custom_connections([]) is True
    assert vlm_config.ensure_seed_custom_connection(reloaded.vlm) is False
    assert vlm_config.load_custom_connections() == []


def test_broken_config_is_flagged_and_backed_up(monkeypatch, tmp_path):
    import app_settings
    config = tmp_path / "config.ini"
    config.write_text("not an ini file", encoding="utf-8")
    monkeypatch.setattr(app_settings, "CONFIG_PATH", config)
    app_settings.load_config()
    assert app_settings.config_load_was_broken() is True
    assert list(tmp_path.glob("config.ini.broken-*.bak"))


def test_cancel_does_not_overwrite_a_broken_config(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication

    import app_settings
    from vlm_settings_dialog import VlmSettingsDialog

    _app = QApplication.instance() or QApplication([])
    config = tmp_path / "config.ini"
    config.write_text("broken", encoding="utf-8")
    monkeypatch.setattr(app_settings, "CONFIG_PATH", config)
    app_settings.load_config()
    assert app_settings.config_load_was_broken() is True
    before = config.read_bytes()
    settings = app_settings.load_settings(app_settings.get_default_config())
    dlg = VlmSettingsDialog(settings, lambda sec, key, **kw: key)
    try:
        dlg._restore_unsaved_vlm()
        assert config.read_bytes() == before
    finally:
        dlg.close()


def test_new_custom_connection_prefills_the_local_8080_url():
    from PySide6.QtWidgets import QApplication

    from custom_connection_dialog import CustomConnectionDialog

    _app = QApplication.instance() or QApplication([])
    dialog = CustomConnectionDialog(lambda sec, key, **kw: key)
    try:
        assert dialog.base_url_edit.text() == "http://127.0.0.1:8080/v1"
    finally:
        dialog.close()


def test_seed_marker_is_independent_of_config_save(monkeypatch, tmp_path):
    path = _isolate(monkeypatch, tmp_path)
    settings = Vlm()
    assert vlm_config.ensure_seed_custom_connection(settings) is True
    assert path.with_name(path.name + ".seeded").is_file()
    assert vlm_config.save_custom_connections([]) is True
    assert vlm_config.ensure_seed_custom_connection(Vlm()) is True
    assert vlm_config.load_custom_connections() == []


def test_automatic_save_is_blocked_for_broken_config(monkeypatch, tmp_path):
    import app_settings
    config = tmp_path / "config.ini"
    config.write_text("broken", encoding="utf-8")
    monkeypatch.setattr(app_settings, "CONFIG_PATH", config)
    app_settings._CONFIG_LOAD_BROKEN = True
    settings = app_settings.load_settings(app_settings.get_default_config())
    assert app_settings.save_config(settings) is False
    assert config.read_text(encoding="utf-8") == "broken"
    assert app_settings.save_config(settings, allow_broken=True) is True
