"""Connection + model selection, fallback equivalence, and live-list persistence."""
from __future__ import annotations

import json
import sys
from pathlib import Path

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
    assert vlm_config.selected_route_profile(s).binding_for("gemini").model_id == (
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
    profile = vlm_config.selected_route_profile(s)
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
    profile = vlm_config.selected_route_profile(s)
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
    profile = vlm_config.selected_route_profile(s)
    assert profile.binding_for("openrouter").model_id == model

    M.set_live_models("openrouter", [M.LiveModel("future/vendor-vision-1-alt")])
    profile = vlm_config.selected_route_profile(s)
    assert profile.binding_for("openrouter") is None


def test_equivalence_table_contains_all_former_binding_rows() -> None:
    from vlm_model_equivalents import MODEL_EQUIVALENT_GROUPS
    expected = ((('cloudflare', '@cf/google/gemma-4-26b-a4b-it'),
  ('gemini', 'gemma-4-26b-a4b-it'),
  ('huggingface', 'google/gemma-4-26B-A4B-it'),
  ('openrouter', 'google/gemma-4-26b-a4b-it:free'),
  ('vercel', 'google/gemma-4-26b-a4b-it')),
 (('gemini', 'gemma-4-31b-it'),
  ('huggingface', 'google/gemma-4-31B-it'),
  ('nvidia', 'google/gemma-4-31b-it'),
  ('openrouter', 'google/gemma-4-31b-it:free'),
  ('vercel', 'google/gemma-4-31b-it')),
 (('groq', 'qwen/qwen3.8-27b'), ('openrouter', 'qwen/qwen3.8-27b')),
 (('openrouter', 'qwen/qwen3.6-27b'),),
 (('openai', 'gpt-5.6-sol'),
  ('openrouter', 'openai/gpt-5.6-sol'),
  ('vercel', 'openai/gpt-5.6-sol')),
 (('openai', 'gpt-5.6-terra'),
  ('openrouter', 'openai/gpt-5.6-terra'),
  ('vercel', 'openai/gpt-5.6-terra')),
 (('openai', 'gpt-5.6-luna'),
  ('openrouter', 'openai/gpt-5.6-luna'),
  ('vercel', 'openai/gpt-5.6-luna')),
 (('anthropic', 'claude-fable-5-1'),
  ('openrouter', 'anthropic/claude-fable-5.1'),
  ('vercel', 'anthropic/claude-fable-5.1')),
 (('anthropic', 'claude-fable-5'),
  ('openrouter', 'anthropic/claude-fable-5'),
  ('vercel', 'anthropic/claude-fable-5')),
 (('anthropic', 'claude-opus-5'),
  ('openrouter', 'anthropic/claude-opus-5'),
  ('vercel', 'anthropic/claude-opus-5')),
 (('anthropic', 'claude-opus-4-8'),
  ('openrouter', 'anthropic/claude-opus-4.8'),
  ('vercel', 'anthropic/claude-opus-4.8')),
 (('anthropic', 'claude-opus-4-7'),
  ('openrouter', 'anthropic/claude-opus-4.7'),
  ('vercel', 'anthropic/claude-opus-4.7')),
 (('anthropic', 'claude-opus-4-6'),
  ('openrouter', 'anthropic/claude-opus-4.6'),
  ('vercel', 'anthropic/claude-opus-4.6')),
 (('anthropic', 'claude-opus-4-5-20251101'),
  ('openrouter', 'anthropic/claude-opus-4.5'),
  ('vercel', 'anthropic/claude-opus-4.5')),
 (('anthropic', 'claude-sonnet-5'),
  ('openrouter', 'anthropic/claude-sonnet-5'),
  ('vercel', 'anthropic/claude-sonnet-5')),
 (('anthropic', 'claude-sonnet-4-6'),
  ('openrouter', 'anthropic/claude-sonnet-4.6'),
  ('vercel', 'anthropic/claude-sonnet-4.6')),
 (('anthropic', 'claude-sonnet-4-5-20250929'),
  ('openrouter', 'anthropic/claude-sonnet-4.5'),
  ('vercel', 'anthropic/claude-sonnet-4.5')),
 (('anthropic', 'claude-haiku-4-5-20251001'),
  ('openrouter', 'anthropic/claude-haiku-4.5'),
  ('vercel', 'anthropic/claude-haiku-4.5')),
 (('openrouter', 'x-ai/grok-4.6'), ('xai', 'grok-4.6')))
    assert MODEL_EQUIVALENT_GROUPS == expected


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
        M.LiveModel("gemini-a"), M.LiveModel("gemini-b")])
    s = app_settings.load_settings(app_settings.get_default_config())
    from vlm_settings_dialog import VlmSettingsDialog
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg._set_route_model("builtin-gemini", "gemini-b")
        assert dlg._draft_primary_cid == "builtin-gemini"
        assert dlg._draft_primary_model == "gemini-b"
        assert dlg._legacy_profile_id == ""
        dlg._on_save()
        assert dlg._dialog_saved is True
        reloaded = app_settings.load_settings(app_settings.load_config())
        assert reloaded.vlm.model_connection_id == "builtin-gemini"
        assert reloaded.vlm.selected_model_id == "gemini-b"
    finally:
        dlg.close()


def test_equivalence_row_suppresses_exact_id_for_providers_outside_row() -> None:
    M.set_live_models("gemini", [M.LiveModel("gemma-4-26b-a4b-it")])
    # openrouter has the exact gemini spelling but the frozen row maps it to
    # google/gemma-4-26b-a4b-it:free, so the exact spelling is not the row value.
    M.set_live_models("openrouter", [M.LiveModel("gemma-4-26b-a4b-it")])
    s = _settings("builtin-gemini", "gemma-4-26b-a4b-it",
                  "gemini,openrouter")
    profile = vlm_config.selected_route_profile(s)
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
    profile = vlm_config.selected_route_profile(s)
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


def test_unfetched_provider_is_unknown_not_absent() -> None:
    M.clear_live_models()
    assert M.is_live_model("gemini", "anything") is True
    M.set_live_models("gemini", [M.LiveModel("gemini-live")])
    assert M.is_live_model("gemini", "anything") is False


def test_router_excludes_unconfirmed_binding_and_reports_no_candidate() -> None:
    from vlm_router import RouterPolicy, select_candidates
    M.set_live_models("gemini", [M.LiveModel("gemma-4-26b-a4b-it")])
    M.set_live_models("openrouter",
                      [M.LiveModel("google/gemma-4-26b-a4b-it:free")])
    profile = M.VlmModelProfile(
        "r", "r", "m",
        bindings={
            "gemini": M.ModelBinding("gemini", "gemma-4-26b-a4b-it", False),
            "openrouter": M.ModelBinding(
                "openrouter", "google/gemma-4-26b-a4b-it:free", False),
        })
    s = _settings(order="gemini,openrouter")
    conns = vlm_config.build_connection_map(s, profile)
    result = select_candidates(
        profile, conns, RouterPolicy(allow_provider_fallback=True),
        has_auth={"builtin-gemini": True, "builtin-openrouter": True})
    assert result.connection_ids == []
    assert result.excluded == {
        "builtin-gemini": "vlm_capable_unconfirmed",
        "builtin-openrouter": "vlm_capable_unconfirmed",
    }
    assert result.rejected_reason == "no_verified_candidate"


def test_router_builtin_fallback_keeps_connection_order() -> None:
    from vlm_router import (
        RouterPolicy,
        order_connections_by_provider,
        select_candidates,
    )
    M.set_live_models("gemini", [M.LiveModel("gemma-4-26b-a4b-it")])
    M.set_live_models("openrouter",
                      [M.LiveModel("google/gemma-4-26b-a4b-it:free")])
    profile = M.VlmModelProfile(
        "r", "r", "m",
        bindings={
            "gemini": M.ModelBinding("gemini", "gemma-4-26b-a4b-it", True),
            "openrouter": M.ModelBinding(
                "openrouter", "google/gemma-4-26b-a4b-it:free", True),
        })
    s = _settings(order="openrouter,gemini")
    conns = vlm_config.build_connection_map(s, profile)
    conns = order_connections_by_provider(conns, ["openrouter", "gemini"])
    result = select_candidates(
        profile, conns, RouterPolicy(allow_provider_fallback=True),
        has_auth={"builtin-gemini": True, "builtin-openrouter": True})
    assert result.connection_ids == ["builtin-openrouter", "builtin-gemini"]


def test_unlisted_selected_model_is_gray_in_the_picker() -> None:
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QApplication

    from vlm_model_picker_dialog import VlmModelPickerDialog

    _app = QApplication.instance() or QApplication([])
    dlg = VlmModelPickerDialog(
        "gemini", "gemini", [M.LiveModel("gemini-other")],
        "gemini-removed", lambda sec, key, **kw: key)
    try:
        first = dlg.tree.topLevelItem(0)
        assert first.data(0, dlg.MODEL_ROLE) == "gemini-removed"
        assert "ModelPicker_Unlisted" in first.text(0)
        assert first.foreground(0).color().name() == QColor("gray").name()
    finally:
        dlg.close()


def test_default_skips_a_text_only_first_model() -> None:
    M.set_live_models("gemini", [
        M.LiveModel("gemini-text", supports_image_input=False),
        M.LiveModel("gemini-vision", supports_image_input=True),
    ])
    assert vlm_config.selection_for_settings(_settings()) == (
        "builtin-gemini", "gemini-vision")


def test_equivalence_table_does_not_add_picker_choices() -> None:
    M.set_live_models("gemini", [M.LiveModel("gemma-4-26b-a4b-it")])
    s = _settings(order="gemini")
    profiles = vlm_config.available_profiles(s)
    assert len(profiles) == 1
    assert "cloudflare" not in profiles[0].profile_id


def test_fallback_accepts_a_bare_live_id_for_a_free_row() -> None:
    # OpenRouter's live list can expose the bare id even though the frozen row's
    # provider spelling carries :free.
    M.set_live_models("gemini", [M.LiveModel("gemma-4-26b-a4b-it")])
    M.set_live_models("openrouter", [M.LiveModel("google/gemma-4-26b-a4b-it")])
    s = _settings("builtin-gemini", "gemma-4-26b-a4b-it", "gemini,openrouter")
    profile = vlm_config.selected_route_profile(s)
    assert profile.binding_for("openrouter").model_id == (
        "google/gemma-4-26b-a4b-it:free")


def test_saved_list_timestamp_is_exposed_after_restore() -> None:
    M.set_live_models("gemini", [M.LiveModel("gemini-a")])
    stamp = M.live_models_fetched_at("gemini")
    assert stamp
    M.clear_live_models()
    M.load_saved_live_models()
    assert M.live_models_fetched_at("gemini") == stamp


def test_model_change_and_save_keep_the_generation_profile() -> None:
    from PySide6.QtWidgets import QApplication

    import app_settings
    from vlm_settings_dialog import VlmSettingsDialog

    _app = QApplication.instance() or QApplication([])
    M.set_live_models("gemini", [M.LiveModel("gemini-a"), M.LiveModel("gemini-b")])
    s = app_settings.load_settings(app_settings.get_default_config())
    s.vlm.generation_profile_id = "default-tags-en"
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg._set_route_model("builtin-gemini", "gemini-b")
        dlg._on_save()
        reloaded = app_settings.load_settings(app_settings.load_config())
        assert reloaded.vlm.model_connection_id == "builtin-gemini"
        assert reloaded.vlm.selected_model_id == "gemini-b"
        assert reloaded.vlm.generation_profile_id == "default-tags-en"
    finally:
        dlg.close()


def test_worker_without_any_selectable_model_tells_the_user() -> None:
    from types import SimpleNamespace

    from vlm_worker import VlmCaptionWorker

    M.clear_live_models()
    worker = VlmCaptionWorker(
        SimpleNamespace(vlm=_settings()),
        get_string=lambda *a, **k: a[-1] if a else "")
    logs = []
    worker.log_message.connect(lambda message, color: logs.append((message, color)))
    assert worker._build_runtime() is None
    assert any("Error_No_Catalog_Profile" in message for message, _ in logs)


def test_restored_list_logs_its_fetch_time(monkeypatch) -> None:
    import utils
    logs: list[str] = []
    monkeypatch.setattr(utils, "write_debug_log",
                        lambda message, *a, **k: logs.append(str(message)))
    M.set_live_models("gemini", [M.LiveModel("gemini-a")])
    M.clear_live_models()
    assert M.load_saved_live_models() == 1
    assert any("fetched_at=" in message for message in logs)


def test_picker_groups_router_prefixes_and_searches() -> None:
    from PySide6.QtWidgets import QApplication

    from vlm_model_picker_dialog import VlmModelPickerDialog

    _app = QApplication.instance() or QApplication([])
    models = [
        M.LiveModel("google/model-b", "Model B"),
        M.LiveModel("anthropic/model-a", "Model A"),
        M.LiveModel("gemini-x", "Gemini X"),
    ]
    dlg = VlmModelPickerDialog(
        "openrouter", "openrouter", models, "gemini-x",
        lambda sec, key, **kw: key)
    try:
        assert dlg.tree.topLevelItem(0).data(0, dlg.MODEL_ROLE) == "gemini-x"
        headings = [dlg.tree.topLevelItem(i).text(0)
                    for i in range(dlg.tree.topLevelItemCount())
                    if dlg.tree.topLevelItem(i).childCount()]
        assert "google" in headings and "anthropic" in headings
        dlg.search.setText("model-b")
        visible_children = [
            dlg.tree.topLevelItem(i).child(j).text(0)
            for i in range(dlg.tree.topLevelItemCount())
            for j in range(dlg.tree.topLevelItem(i).childCount())
            if not dlg.tree.topLevelItem(i).isHidden()
            and not dlg.tree.topLevelItem(i).child(j).isHidden()
        ]
        assert any("model-b" in text.lower() for text in visible_children)
    finally:
        dlg.close()


def test_dialog_has_no_profile_picker_and_route_rows_own_models() -> None:
    from PySide6.QtWidgets import QApplication

    import app_settings
    from vlm_settings_dialog import VlmSettingsDialog

    _app = QApplication.instance() or QApplication([])
    M.set_live_models("gemini", [M.LiveModel("gemini-a")])
    M.set_live_models("openrouter", [M.LiveModel("google/model-b")])
    s = app_settings.load_settings(app_settings.get_default_config())
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        assert not hasattr(dlg, "profile_combo")
        dlg._set_route_model("builtin-openrouter", "google/model-b")
        dlg._route_rows["builtin-openrouter"]["enabled"].setChecked(True)
        assert dlg._draft_primary_cid == "builtin-openrouter"
        assert dlg._draft_primary_model == "google/model-b"
        dlg._on_save()
        reloaded = app_settings.load_settings(app_settings.load_config())
        assert reloaded.vlm.model_connection_id == "builtin-openrouter"
        assert reloaded.vlm.selected_model_id == "google/model-b"
        assert "builtin-openrouter" in reloaded.vlm.route_models
    finally:
        dlg.close()


def test_picker_accepts_single_selection_without_double_click() -> None:
    from PySide6.QtWidgets import QApplication

    from vlm_model_picker_dialog import VlmModelPickerDialog

    _app = QApplication.instance() or QApplication([])
    dlg = VlmModelPickerDialog(
        "gemini", "gemini", [M.LiveModel("gemini-a"), M.LiveModel("gemini-b")],
        "", lambda sec, key, **kw: key)
    try:
        item = next(dlg.tree.topLevelItem(i) for i in range(dlg.tree.topLevelItemCount())
                    if dlg.tree.topLevelItem(i).data(0, dlg.MODEL_ROLE) == "gemini-b")
        dlg.tree.setCurrentItem(item)
        dlg._accept_current()
        assert dlg.selected_model_id() == "gemini-b"
    finally:
        dlg.close()


def test_picker_top_row_uses_display_name_when_listed() -> None:
    from PySide6.QtWidgets import QApplication

    from vlm_model_picker_dialog import VlmModelPickerDialog

    _app = QApplication.instance() or QApplication([])
    dlg = VlmModelPickerDialog(
        "gemini", "gemini",
        [M.LiveModel("gemini-a", "Gemini A")], "gemini-a",
        lambda sec, key, **kw: key)
    try:
        assert "Gemini A" in dlg.tree.topLevelItem(0).text(0)
    finally:
        dlg.close()


def test_picker_search_filters_groups_and_display_names() -> None:
    from PySide6.QtWidgets import QApplication

    from vlm_model_picker_dialog import VlmModelPickerDialog

    _app = QApplication.instance() or QApplication([])
    models = [
        M.LiveModel("google/model-b", "Fancy Model B"),
        M.LiveModel("anthropic/model-a", "Model A"),
        M.LiveModel("gemini-x", "Gemini X"),
    ]
    dlg = VlmModelPickerDialog(
        "openrouter", "openrouter", models, "gemini-x",
        lambda sec, key, **kw: key)
    try:
        dlg.search.setText("fancy")
        visible = []
        for i in range(dlg.tree.topLevelItemCount()):
            top = dlg.tree.topLevelItem(i)
            if top.isHidden():
                continue
            for j in range(top.childCount()):
                child = top.child(j)
                if not child.isHidden():
                    visible.append((top.text(0), child.text(0)))
        assert visible == [("google", "Fancy Model B (google/model-b)")]
    finally:
        dlg.close()


def test_save_promotes_first_enabled_route_when_primary_is_empty() -> None:
    from PySide6.QtWidgets import QApplication

    import app_settings
    from vlm_settings_dialog import VlmSettingsDialog

    _app = QApplication.instance() or QApplication([])
    M.set_live_models("gemini", [M.LiveModel("gemini-a")])
    M.set_live_models("openrouter", [M.LiveModel("google/model-b")])
    s = app_settings.load_settings(app_settings.get_default_config())
    s.vlm.model_connection_id = "builtin-gemini"
    s.vlm.selected_model_id = "gemini-a"
    s.vlm.connection_order = "gemini,openrouter"
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg._set_route_model("builtin-gemini", "")
        dlg._set_route_model("builtin-openrouter", "google/model-b")
        dlg._vlm.model_connection_id = ""
        dlg._vlm.selected_model_id = ""
        dlg._on_save()
        reloaded = app_settings.load_settings(app_settings.load_config())
        assert reloaded.vlm.model_connection_id == "builtin-openrouter"
        assert reloaded.vlm.selected_model_id == "google/model-b"
    finally:
        dlg.close()


def test_cancel_restores_route_edits_on_disk_after_autosave() -> None:
    from PySide6.QtWidgets import QApplication

    import app_settings
    from vlm_settings_dialog import VlmSettingsDialog

    _app = QApplication.instance() or QApplication([])
    M.set_live_models("gemini", [M.LiveModel("gemini-a"), M.LiveModel("gemini-b")])
    s = app_settings.load_settings(app_settings.get_default_config())
    s.vlm.model_connection_id = "builtin-gemini"
    s.vlm.selected_model_id = "gemini-a"
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg._set_route_model("builtin-gemini", "gemini-b")
        app_settings.save_config(s)  # simulate a modal-dialog-period autosave
        dlg._restore_unsaved_vlm()
        reloaded = app_settings.load_settings(app_settings.load_config())
        assert reloaded.vlm.selected_model_id == "gemini-a"
    finally:
        dlg.close()


def test_all_routes_are_visible_even_when_none_are_enabled() -> None:
    from PySide6.QtWidgets import QApplication

    import app_settings
    from vlm_settings_dialog import VlmSettingsDialog

    _app = QApplication.instance() or QApplication([])
    s = app_settings.load_settings(app_settings.get_default_config())
    s.vlm.connection_order = ""
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        assert set(dlg._visible_route_cids()) == set(dlg._route_order)
        assert dlg._routes_empty_label.isHidden() is True
    finally:
        dlg.close()


def test_legacy_profile_model_override_migrates_to_route_model() -> None:
    s = _settings(order="xai")
    s.model_profile_id = "grok-4-6"
    s.model_id_overrides = "grok-4-6:xai=grok-4.6"
    assert vlm_config.migrate_legacy_model_overrides(s) is True
    assert vlm_config.route_model_map(s) == {"builtin-xai": "grok-4.6"}
    assert s.model_connection_id == "builtin-xai"
    assert s.selected_model_id == "grok-4.6"
    assert s.model_profile_id == ""
    assert s.model_id_overrides == ""


def test_saving_with_disabled_primary_promotes_the_first_enabled_route() -> None:
    from PySide6.QtWidgets import QApplication

    import app_settings
    from vlm_settings_dialog import VlmSettingsDialog

    _app = QApplication.instance() or QApplication([])
    M.set_live_models("gemini", [M.LiveModel("gemini-a")])
    M.set_live_models("openrouter", [M.LiveModel("google/model-b")])
    s = app_settings.load_settings(app_settings.get_default_config())
    s.vlm.model_connection_id = "builtin-gemini"
    s.vlm.selected_model_id = "gemini-a"
    s.vlm.connection_order = "gemini,openrouter"
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg._set_route_model("builtin-openrouter", "google/model-b")
        dlg._route_rows["builtin-gemini"]["enabled"].setChecked(False)
        dlg._on_save()
        reloaded = app_settings.load_settings(app_settings.load_config())
        assert reloaded.vlm.connection_order == "openrouter"
        assert reloaded.vlm.model_connection_id == "builtin-openrouter"
        assert reloaded.vlm.selected_model_id == "google/model-b"
    finally:
        dlg.close()


def test_saving_with_no_enabled_route_keeps_no_primary() -> None:
    from types import SimpleNamespace

    from PySide6.QtWidgets import QApplication

    import app_settings
    from vlm_settings_dialog import VlmSettingsDialog
    from vlm_worker import VlmCaptionWorker

    _app = QApplication.instance() or QApplication([])
    # A restored live list must not act as a fallback after every route was disabled.
    M.set_live_models("gemini", [M.LiveModel("gemini-a")])
    s = app_settings.load_settings(app_settings.get_default_config())
    s.vlm.model_connection_id = "builtin-gemini"
    s.vlm.selected_model_id = "gemini-a"
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        for row in dlg._route_rows.values():
            row["enabled"].setChecked(False)
        dlg._on_save()
        reloaded = app_settings.load_settings(app_settings.load_config())
        assert reloaded.vlm.connection_order == ""
        assert reloaded.vlm.model_connection_id == ""
        assert reloaded.vlm.selected_model_id == ""
        assert vlm_config.selection_for_settings(reloaded.vlm) is None
        worker = VlmCaptionWorker(
            SimpleNamespace(vlm=reloaded.vlm),
            get_string=lambda *a, **kw: a[-1] if a else "")
        assert worker._build_runtime() is None
    finally:
        dlg.close()


def test_unmapped_legacy_override_stays_and_legacy_selection_remains() -> None:
    s = _settings(order="xai")
    s.model_profile_id = "grok-4-6"
    s.model_id_overrides = "grok-4-6:ovhcloud=some-model"
    assert vlm_config.migrate_legacy_model_overrides(s) is False
    assert s.model_profile_id == "grok-4-6"
    assert "ovhcloud=some-model" in s.model_id_overrides
    assert vlm_config.selection_for_settings(s) == ("builtin-xai", "grok-4.6")


def test_text_only_legacy_override_is_not_promoted() -> None:
    s = _settings(order="xai")
    s.model_profile_id = "grok-4-6"
    s.model_id_overrides = "grok-4-6:xai=grok-3"
    assert vlm_config.migrate_legacy_model_overrides(s) is False
    assert vlm_config.route_model_map(s) == {}
    assert s.model_connection_id == ""


def test_legacy_override_does_not_promote_a_disabled_route() -> None:
    s = _settings(order="gemini")
    s.model_profile_id = "grok-4-6"
    s.model_id_overrides = "grok-4-6:xai=grok-4.6"
    assert vlm_config.migrate_legacy_model_overrides(s) is True
    assert s.model_connection_id == ""
    assert vlm_config.route_model_map(s) == {"builtin-xai": "grok-4.6"}


def test_picker_does_not_accept_a_row_hidden_by_search() -> None:
    from PySide6.QtWidgets import QApplication
    from vlm_model_picker_dialog import VlmModelPickerDialog

    _app = QApplication.instance() or QApplication([])
    dlg = VlmModelPickerDialog(
        "gemini", "gemini", [M.LiveModel("gemini-a"), M.LiveModel("gemini-b")],
        "gemini-a", lambda sec, key, **kw: key)
    try:
        hidden = next(dlg.tree.topLevelItem(i)
                      for i in range(dlg.tree.topLevelItemCount())
                      if dlg.tree.topLevelItem(i).data(0, dlg.MODEL_ROLE) == "gemini-b")
        dlg.tree.setCurrentItem(hidden)
        dlg.search.setText("gemini-a")
        dlg._accept_current()
        assert dlg.selected_model_id() == "gemini-a"
    finally:
        dlg.close()


def test_fallback_ignores_another_routes_explicit_model_when_a_table_row_exists() -> None:
    M.set_live_models("gemini", [M.LiveModel("gemma-4-26b-a4b-it")])
    M.set_live_models("openrouter", [
        M.LiveModel("google/gemma-4-26b-a4b-it:free"),
        M.LiveModel("google/other-model"),
    ])
    s = _settings("builtin-gemini", "gemma-4-26b-a4b-it", "gemini,openrouter")
    s.route_models = '{"builtin-openrouter": "google/other-model"}'
    profile = vlm_config.selected_route_profile(s)
    assert profile.binding_for("openrouter").model_id == (
        "google/gemma-4-26b-a4b-it:free")


def test_fallback_uses_exact_id_not_another_routes_model_without_a_table_row() -> None:
    model = "future/vendor-vision-1"
    M.set_live_models("gemini", [M.LiveModel(model)])
    M.set_live_models("openrouter", [
        M.LiveModel(model), M.LiveModel("future/vendor-other")])
    s = _settings("builtin-gemini", model, "gemini,openrouter")
    s.route_models = '{"builtin-openrouter": "future/vendor-other"}'
    profile = vlm_config.selected_route_profile(s)
    assert profile.binding_for("openrouter").model_id == model


def test_route_model_is_used_when_that_connection_is_selected() -> None:
    M.set_live_models("openrouter", [M.LiveModel("google/other-model")])
    s = _settings("builtin-openrouter", "google/other-model",
                  "gemini,openrouter")
    s.route_models = '{"builtin-openrouter": "google/other-model"}'
    assert vlm_config.selection_for_settings(s) == (
        "builtin-openrouter", "google/other-model")
    profile = vlm_config.selected_route_profile(s)
    assert profile.binding_for("openrouter").model_id == "google/other-model"


def test_legacy_primary_survives_when_migrated_override_is_on_a_disabled_route() -> None:
    M.set_live_models("gemini", [
        M.LiveModel("gemma-4-31b-it"), M.LiveModel("gemma-4-26b-a4b-it")])
    s = _settings(order="gemini")
    s.model_profile_id = "gemma-4-26b-a4b-it"
    s.model_id_overrides = (
        "gemma-4-26b-a4b-it:openrouter=google/gemma-4-31b-it:free")
    assert vlm_config.migrate_legacy_model_overrides(s) is True
    assert s.model_connection_id == "builtin-gemini"
    assert s.selected_model_id == "gemma-4-26b-a4b-it"
    assert vlm_config.selection_for_settings(s) == (
        "builtin-gemini", "gemma-4-26b-a4b-it")


def test_free_selected_matches_bare_but_paid_does_not_match_free():
    M.set_live_models("openrouter", [M.LiveModel("vendor/x:free")])
    assert M.is_live_model("openrouter", "vendor/x:free") is True
    assert M.is_live_model("openrouter", "vendor/x") is False
    M.set_live_models("openrouter", [M.LiveModel("vendor/x")])
    assert M.is_live_model("openrouter", "vendor/x:free") is True


def test_no_table_fallback_does_not_use_a_free_only_listing_for_paid_id():
    M.set_live_models("gemini", [M.LiveModel("future/model")])
    M.set_live_models("openrouter", [M.LiveModel("future/model:free")])
    s = _settings("builtin-gemini", "future/model", "gemini,openrouter")
    profile = vlm_config.selected_route_profile(s)
    assert profile.binding_for("openrouter") is None


def test_route_models_ignore_non_string_values():
    s = _settings()
    s.route_models = '{"builtin-gemini": null, "builtin-openrouter": 12}'
    assert vlm_config.route_model_map(s) == {}


def test_fallback_on_tries_the_selected_connection_first(monkeypatch):
    import vlm_secrets
    from types import SimpleNamespace
    from vlm_worker import VlmCaptionWorker

    monkeypatch.setattr(vlm_secrets, "get_secret", lambda ref: "key")
    M.set_live_models("gemini", [M.LiveModel("gemma-4-26b-a4b-it")])
    M.set_live_models("openrouter",
                      [M.LiveModel("google/gemma-4-26b-a4b-it:free")])
    s = _settings("builtin-gemini", "gemma-4-26b-a4b-it",
                  "openrouter,gemini")
    s.provider_fallback = True
    worker = VlmCaptionWorker(SimpleNamespace(vlm=s),
                              get_string=lambda *a, **k: a[-1] if a else "")
    runtime = worker._build_runtime()
    assert runtime is not None
    assert runtime["candidates"].connection_ids[0] == "builtin-gemini"


def test_legacy_primary_uses_its_migrated_override_model() -> None:
    s = _settings(order="gemini")
    s.model_profile_id = "gemma-4-31b-it"
    s.model_id_overrides = "gemma-4-31b-it:gemini=gemini-override"
    assert vlm_config.migrate_legacy_model_overrides(s) is True
    assert s.model_connection_id == "builtin-gemini"
    assert s.selected_model_id == "gemini-override"


def test_cache_save_failure_is_reported_by_return_value() -> None:
    assert M.save_live_models("gemini", [M.LiveModel("m", "\ud800")]) is False
