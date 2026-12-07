"""Connection + model selection, fallback equivalence, and live-list persistence."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import vlm_config
import vlm_models as M
from app_settings import Vlm
from vlm_router import RouterPolicy, select_candidates


def _settings(connection: str = "", model: str = "", order: str = "") -> Vlm:
    s = Vlm()
    s.model_connection_id = connection
    s.selected_model_id = model
    if order:
        s.connection_order = order
    return s


def test_explicit_selection_and_new_live_model_without_catalog() -> None:
    M.set_live_models("gemini", [M.LiveModel("gemma-4-26b-a4b-it"),
                                 M.LiveModel("gemini-9.9-astra-preview")])
    s = _settings("builtin-gemini", "gemini-9.9-astra-preview")
    assert vlm_config.selection_for_settings(s) == (
        "builtin-gemini", "gemini-9.9-astra-preview")
    profiles = vlm_config.available_profiles(s)
    assert any("gemini-9.9-astra-preview" in p.profile_id for p in profiles)
    assert vlm_config.resolve_model_profile(s).binding_for("gemini").model_id == (
        "gemini-9.9-astra-preview")


def test_default_is_first_connection_then_first_live_vlm() -> None:
    M.set_live_models("gemini", [M.LiveModel("gemini-first"),
                                 M.LiveModel("gemini-second")])
    M.set_live_models("openrouter", [M.LiveModel("vendor/other")])
    assert vlm_config.selection_for_settings(_settings()) == (
        "builtin-gemini", "gemini-first")


def test_selected_model_missing_from_loaded_list_is_not_replaced() -> None:
    M.set_live_models("gemini", [M.LiveModel("gemini-other")])
    s = _settings("builtin-gemini", "gemini-removed")
    profile = vlm_config.resolve_model_profile(s)
    assert profile.binding_for("gemini").model_id == "gemini-removed"
    assert M.is_live_model("gemini", "gemini-removed") is False
    cm = vlm_config.build_connection_map(s, profile)
    assert cm["builtin-gemini"].enabled is False


def test_fallback_uses_frozen_equivalence_row_for_different_provider_ids() -> None:
    M.set_live_models("gemini", [M.LiveModel("gemma-4-26b-a4b-it")])
    M.set_live_models("openrouter",
                      [M.LiveModel("google/gemma-4-26b-a4b-it:free")])
    s = _settings("builtin-gemini", "gemma-4-26b-a4b-it",
                  "gemini,openrouter")
    profile = vlm_config.resolve_model_profile(s)
    assert profile.binding_for("openrouter").model_id == (
        "google/gemma-4-26b-a4b-it:free")
    cm = vlm_config.build_connection_map(s, profile)
    result = select_candidates(
        profile, cm,
        RouterPolicy(allow_provider_fallback=True),
        has_auth={"builtin-gemini": True, "builtin-openrouter": True})
    assert result.connection_ids == ["builtin-gemini", "builtin-openrouter"]


def test_fallback_without_equivalence_row_requires_identical_id() -> None:
    model = "future/vendor-vision-1"
    M.set_live_models("gemini", [M.LiveModel(model)])
    M.set_live_models("openrouter", [M.LiveModel(model)])
    s = _settings("builtin-gemini", model, "gemini,openrouter")
    profile = vlm_config.resolve_model_profile(s)
    assert profile.binding_for("openrouter").model_id == model

    M.set_live_models("openrouter", [M.LiveModel("future/vendor-vision-1-alt")])
    profile = vlm_config.resolve_model_profile(s)
    assert profile.binding_for("openrouter") is None


def test_equivalence_table_contains_all_former_binding_rows() -> None:
    from vlm_model_equivalents import MODEL_EQUIVALENT_GROUPS
    assert len(MODEL_EQUIVALENT_GROUPS) == 19
    assert sum(len(group) for group in MODEL_EQUIVALENT_GROUPS) == 57


def test_live_list_is_saved_per_provider_and_restored() -> None:
    M.set_live_models("gemini", [
        M.LiveModel("gemini-live", "Gemini Live", True, True, "metadata")])
    path = M.LIVE_MODEL_LISTS_DIR / "gemini.json"
    assert path.is_file()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["provider_id"] == "gemini"
    assert payload["fetched_at"]
    assert payload["models"] == [{
        "model_id": "gemini-live",
        "display_name": "Gemini Live",
        "supports_image_input": True,
        "supports_text_output": True,
        "capability_source": "metadata",
    }]

    M.clear_live_models()
    assert M.live_models_loaded("gemini") is False
    assert M.load_saved_live_models() == 1
    assert M.live_models_loaded("gemini") is True
    assert M.live_models("gemini")[0].model_id == "gemini-live"
    assert M.live_models("gemini")[0].supports_image_input is True


def test_broken_saved_list_is_ignored_as_unfetched() -> None:
    M.LIVE_MODEL_LISTS_DIR.mkdir(parents=True, exist_ok=True)
    (M.LIVE_MODEL_LISTS_DIR / "broken.json").write_text("{not json", encoding="utf-8")
    M.clear_live_models()
    assert M.load_saved_live_models() == 0
    assert M.live_models_loaded("broken") is False


def test_failed_fetch_does_not_overwrite_saved_list() -> None:
    from PySide6.QtWidgets import QApplication
    import app_settings
    from vlm_errors import VlmAttemptError, VlmErrorReason
    from vlm_settings_dialog import VlmSettingsDialog

    _app = QApplication.instance() or QApplication([])
    M.set_live_models("gemini", [M.LiveModel("gemini-live")])
    path = M.LIVE_MODEL_LISTS_DIR / "gemini.json"
    before = path.read_bytes()
    before_memory = M.live_models("gemini")
    settings = app_settings.load_settings(app_settings.get_default_config())
    dialog = VlmSettingsDialog(settings, lambda sec, key, **kw: key)
    try:
        dialog._on_model_list(
            "builtin-gemini",
            VlmAttemptError(VlmErrorReason.TIMEOUT, None, "timeout"))
        assert path.read_bytes() == before
        assert M.live_models("gemini") == before_memory
    finally:
        dialog.close()


def test_prompt_profile_and_model_selection_are_independent() -> None:
    M.set_live_models("gemini", [M.LiveModel("gemini-live")])
    s = _settings("builtin-gemini", "gemini-live")
    s.generation_profile_id = "default-tags-en"
    assert vlm_config.selection_for_settings(s) == (
        "builtin-gemini", "gemini-live")
    s.selected_model_id = "gemini-other"
    assert s.generation_profile_id == "default-tags-en"


def test_legacy_profile_id_migrates_to_connection_and_model() -> None:
    M.clear_live_models()
    s = _settings(order="xai,openrouter")
    s.model_profile_id = "grok-4-6"
    assert vlm_config.selection_for_settings(s) == ("builtin-xai", "grok-4.6")


def test_legacy_profile_without_a_binding_starts_unselected() -> None:
    s = _settings(order="gemini")
    s.model_profile_id = "unknown-legacy-profile"
    assert vlm_config.selection_for_settings(s) is None


def test_settings_picker_selects_connection_model_pair(monkeypatch) -> None:
    from PySide6.QtWidgets import QApplication
    import app_settings

    _app = QApplication.instance() or QApplication([])
    M.set_live_models("gemini", [
        M.LiveModel("gemini-live-a"), M.LiveModel("gemini-live-b")])
    s = app_settings.load_settings(app_settings.get_default_config())
    from vlm_settings_dialog import VlmSettingsDialog
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        labels = [dlg.profile_combo.itemData(i)
                  for i in range(dlg.profile_combo.count())]
        chosen = next(p for p in labels if "gemini-live-b" in p)
        dlg.profile_combo.setCurrentIndex(dlg.profile_combo.findData(chosen))
        dlg._on_profile_changed()
        assert dlg._vlm.model_connection_id == "builtin-gemini"
        assert dlg._vlm.selected_model_id == "gemini-live-b"
        assert dlg._vlm.model_profile_id == ""
    finally:
        dlg.close()


def test_equivalence_row_suppresses_exact_id_for_providers_outside_row() -> None:
    M.set_live_models("gemini", [M.LiveModel("gemma-4-26b-a4b-it")])
    # openrouter has the exact gemini spelling but the frozen row maps it to
    # google/gemma-4-26b-a4b-it:free, so the exact spelling is not the row value.
    M.set_live_models("openrouter", [M.LiveModel("gemma-4-26b-a4b-it")])
    s = _settings("builtin-gemini", "gemma-4-26b-a4b-it",
                  "gemini,openrouter")
    profile = vlm_config.resolve_model_profile(s)
    assert profile.binding_for("openrouter") is None


def test_available_profiles_are_not_filtered_by_connection_order() -> None:
    M.set_live_models("openrouter", [M.LiveModel("vendor/model")])
    s = _settings(order="gemini")
    assert any("vendor/model" in p.profile_id
               for p in vlm_config.available_profiles(s))


def test_fallback_to_an_unfetched_provider_keeps_the_mapped_id() -> None:
    M.set_live_models("gemini", [M.LiveModel("gemma-4-26b-a4b-it")])
    # openrouter has no fetched list in this test; it is unknown, not absent.
    s = _settings("builtin-gemini", "gemma-4-26b-a4b-it",
                  "gemini,openrouter")
    profile = vlm_config.resolve_model_profile(s)
    assert profile.binding_for("openrouter").model_id == (
        "google/gemma-4-26b-a4b-it:free")


def test_empty_successful_list_is_cached_and_marks_selected_unlisted() -> None:
    from PySide6.QtWidgets import QApplication
    import app_settings
    from vlm_settings_dialog import VlmSettingsDialog

    _app = QApplication.instance() or QApplication([])
    M.set_live_models("gemini", [M.LiveModel("gemini-live")])
    settings = app_settings.load_settings(app_settings.get_default_config())
    settings.vlm.model_connection_id = "builtin-gemini"
    settings.vlm.selected_model_id = "gemini-live"
    dialog = VlmSettingsDialog(settings, lambda sec, key, **kw: key)
    try:
        dialog._on_model_list("builtin-gemini", [])
        assert M.live_models_loaded("gemini") is True
        assert M.live_models("gemini") == ()
        payload = json.loads((M.LIVE_MODEL_LISTS_DIR / "gemini.json").read_text(
            encoding="utf-8"))
        assert payload["models"] == []
        assert settings.vlm.selected_model_id == "gemini-live"
    finally:
        dialog.close()


def test_saved_file_with_an_invalid_row_is_not_registered() -> None:
    M.LIVE_MODEL_LISTS_DIR.mkdir(parents=True, exist_ok=True)
    (M.LIVE_MODEL_LISTS_DIR / "gemini.json").write_text(json.dumps({
        "version": M.LIVE_MODEL_LISTS_VERSION,
        "provider_id": "gemini",
        "fetched_at": "2026-12-07T00:00:00+00:00",
        "models": [{"model_id": "ok"}, {"model_id": ""}],
    }), encoding="utf-8")
    M.clear_live_models()
    assert M.load_saved_live_models() == 0
    assert M.live_models_loaded("gemini") is False


def test_unresolved_legacy_profile_does_not_use_a_default_model() -> None:
    M.set_live_models("gemini", [M.LiveModel("gemini-live")])
    s = _settings()
    s.model_profile_id = "removed-profile"
    assert vlm_config.selection_for_settings(s) is None


def test_fallback_off_does_not_send_to_another_provider(monkeypatch) -> None:
    import vlm_secrets
    from vlm_worker import VlmCaptionWorker

    monkeypatch.setattr(vlm_secrets, "get_secret", lambda ref: "key")
    M.set_live_models("gemini", [M.LiveModel("gemini-other")])
    M.set_live_models("openrouter",
                      [M.LiveModel("google/gemma-4-26b-a4b-it:free")])
    s = _settings("builtin-gemini", "gemma-4-26b-a4b-it",
                  "gemini,openrouter")
    s.provider_fallback = False
    from types import SimpleNamespace
    worker = VlmCaptionWorker(SimpleNamespace(vlm=s),
                              get_string=lambda *a, **k: a[-1] if a else "")
    runtime = worker._build_runtime()
    assert runtime is not None
    assert runtime["candidates"].connection_ids == []
