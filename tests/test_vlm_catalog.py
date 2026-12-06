"""Bundled VLM catalog, live model lists and profile resolution.

The bundled catalog is metadata only. Live provider lists are the source of truth
for which models can be selected; the catalog supplies display names, bundling and
status hints. Remote catalog updates and automatic catalog copies are intentionally
not part of this module anymore.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

import app_settings as A
import constants
import vlm_config as CFG
import vlm_models as M


def _catalog_dict(*profiles, version="2027.1.1", min_app="2.1.0", schema=2,
                  updated="2027-01-01"):
    return {
        "version": schema,
        "catalog_version": version,
        "updated_at": updated,
        "min_app_version": min_app,
        "profiles": list(profiles),
    }


def _profile(pid, *, model_id=None, capable=True, status="active",
             successor="", aliases=(), bindings=None):
    return {
        "profile_id": pid,
        "display_name": pid.upper(),
        "canonical_model_id": model_id or pid,
        "status": status,
        "successor_profile_id": successor,
        "aliases": list(aliases),
        "bindings": bindings if bindings is not None else {
            "gemini": {"model_id": model_id or pid, "vlm_capable": capable},
        },
    }


@pytest.fixture(autouse=True)
def _isolated_vlm_state(tmp_path, monkeypatch):
    M.clear_live_models()
    monkeypatch.setattr(CFG, "VLM_PROFILES_PATH", tmp_path / "vlm_profiles.json")
    yield
    M.clear_live_models()


# --- Bundled catalog / schema -------------------------------------------------

def test_bundled_catalog_has_the_19_shipped_profiles():
    catalog = M.bundled_catalog()
    ids = [p.profile_id for p in catalog.profiles]
    assert len(ids) == 19
    assert catalog.catalog_version == "2026.12.1"
    assert ids[0] == "gemma-4-26b-a4b-it"
    assert "grok-4-6" in ids
    assert all(b.vlm_capable for p in catalog.profiles for b in p.bindings.values())


def test_unknown_keys_are_ignored_and_type_mismatches_use_defaults():
    raw = _catalog_dict({
        "profile_id": "p1", "display_name": "P1", "canonical_model_id": "p1",
        "status": 123, "aliases": 5, "quantization": None,
        "future_key": {"x": 1},
        "bindings": {"gemini": {"model_id": "p1", "vlm_capable": "true",
                                 "identity_status": "verified"}},
    })
    catalog, reason = M.catalog_from_mapping(raw, app_version="2.1.0")
    assert reason == ""
    p = catalog.get("p1")
    assert p.status == "active"
    assert p.aliases == ()
    assert p.quantization == "unknown"
    assert p.bindings["gemini"].vlm_capable is False


def test_invalid_entries_are_dropped_individually():
    raw = _catalog_dict(
        {"profile_id": "", "bindings": {"gemini": {"model_id": "x"}}},
        {"profile_id": "no-bindings", "bindings": {}},
        {"profile_id": "all-empty", "bindings": {"gemini": {"model_id": "  "}}},
        {"profile_id": "mixed", "bindings": {
            "gemini": {"model_id": "  "},
            "openrouter": {"model_id": "ok/model", "vlm_capable": True}}},
        "not-an-object",
    )
    catalog, _ = M.catalog_from_mapping(raw, app_version="2.1.0")
    assert [p.profile_id for p in catalog.profiles] == ["mixed"]
    assert list(catalog.profiles[0].bindings) == ["openrouter"]


def test_duplicate_profile_id_in_one_file_is_last_wins():
    raw = _catalog_dict(_profile("dup", model_id="first"),
                        _profile("dup", model_id="second"))
    catalog, _ = M.catalog_from_mapping(raw, app_version="2.1.0")
    assert catalog.get("dup").canonical_model_id == "second"


def test_whole_file_is_rejected_for_bad_envelope():
    raw = _catalog_dict(_profile("p"))
    raw.update({"version": 3})
    assert M.catalog_from_mapping(raw, app_version="2.1.0")[0] is None

    raw = _catalog_dict(_profile("p"))
    raw.pop("profiles")
    assert M.catalog_from_mapping(raw, app_version="2.1.0")[0] is None

    raw = _catalog_dict(_profile("p"))
    raw["profiles"] = {}
    assert M.catalog_from_mapping(raw, app_version="2.1.0")[0] is None


def test_version_compare_is_numeric_not_lexicographic():
    newer = M.VlmCatalog(catalog_version="2026.12.1")
    older = M.VlmCatalog(catalog_version="2026.9.1")
    assert M.catalog_is_newer(newer, ["2026.9.1"])
    assert not M.catalog_is_newer(older, ["2026.12.1"])


# --- Live list overlay --------------------------------------------------------

def test_without_live_lists_the_bundled_catalog_bootstraps_the_picker():
    profiles = CFG.available_profiles(A.Vlm())
    assert [p.profile_id for p in profiles][:2] == [
        "gemma-4-26b-a4b-it", "gemma-4-31b-it"]
    assert CFG.resolve_model_profile(A.Vlm()).profile_id == "gemma-4-26b-a4b-it"


def test_live_list_selects_catalog_models_and_adds_unlisted_models():
    M.set_live_models("gemini", [
        M.LiveModel("gemma-4-31b-it"),
        M.LiveModel("gemini-9.9-vision"),
    ])
    settings = A.Vlm()
    ids = [p.profile_id for p in CFG.available_profiles(settings)]

    assert "gemma-4-31b-it" in ids
    # 26B has bindings on providers whose lists were not fetched, so it remains
    # available there; its Gemini route is disabled below.
    assert "gemma-4-26b-a4b-it" in ids
    unlisted = next(p for p in CFG.available_profiles(settings)
                    if p.canonical_model_id == "gemini-9.9-vision")
    assert unlisted.bindings["gemini"].model_id == "gemini-9.9-vision"
    assert unlisted.bindings["gemini"].vlm_capable is True
    # The first live-capable model becomes the default, not a hard-coded id.
    assert CFG.resolve_model_profile(settings).profile_id == "gemma-4-31b-it"


def test_selected_profile_missing_from_live_list_stays_visible_but_unusable(monkeypatch):
    only_gemini, _ = M.catalog_from_mapping(_catalog_dict(_profile(
        "only-gemini", bindings={"gemini": {"model_id": "only-gemini", "vlm_capable": True}})),
        app_version="2.1.0")
    old = M.bundled_catalog
    M.bundled_catalog = lambda: only_gemini
    try:
        M.set_live_models("gemini", [M.LiveModel("gemma-4-31b-it")])
        settings = A.Vlm(model_profile_id="only-gemini")
        profiles = CFG.available_profiles(settings)
        selected = next(p for p in profiles if p.profile_id == "only-gemini")
        assert M.profile_live_state(selected) is False
        assert CFG.resolve_model_profile(settings).profile_id == "only-gemini"
        conns = CFG.build_connection_map(settings, selected)
        assert conns["builtin-gemini"].enabled is False
    finally:
        M.bundled_catalog = old


def test_catalog_missing_still_allows_a_live_model(monkeypatch):
    monkeypatch.setattr(M, "bundled_catalog",
                        lambda: M.VlmCatalog(catalog_version="0.0.0"))
    M.set_live_models("gemini", [M.LiveModel("gemini-live-only")])

    profiles = CFG.available_profiles(A.Vlm())
    assert [p.canonical_model_id for p in profiles] == ["gemini-live-only"]
    assert CFG.resolve_model_profile(A.Vlm()).canonical_model_id == "gemini-live-only"


def test_catalog_model_absent_from_a_loaded_live_list_is_hidden(monkeypatch):
    only_gemini, _ = M.catalog_from_mapping(_catalog_dict(_profile(
        "only-gemini", bindings={"gemini": {"model_id": "only-gemini", "vlm_capable": True}})),
        app_version="2.1.0")
    old = M.bundled_catalog
    M.bundled_catalog = lambda: only_gemini
    try:
        M.set_live_models("gemini", [M.LiveModel("gemini-live-only")])
        profiles = CFG.available_profiles(A.Vlm())
        assert "only-gemini" not in [p.profile_id for p in profiles]
        assert any(p.canonical_model_id == "gemini-live-only" for p in profiles)
    finally:
        M.bundled_catalog = old


def test_live_list_filters_generation_routes_for_a_profile():
    M.set_live_models("gemini", [M.LiveModel("gemma-4-31b-it")])
    profile = M.bundled_catalog().get("gemma-4-26b-a4b-it")
    conns = CFG.build_connection_map(A.Vlm(), profile)
    assert conns["builtin-gemini"].enabled is False
    # Unfetched providers are unknown, not known-absent.
    assert conns["builtin-openrouter"].enabled is True


def test_archived_status_is_display_only_for_live_models():
    M.set_live_models("gemini", [M.LiveModel("archived-live")])
    remote, _ = M.catalog_from_mapping(_catalog_dict(
        _profile("archived-live", status="archived")), app_version="2.1.0")
    # Use the bundled catalog replaced for this check without touching disk.
    old = M.bundled_catalog
    M.bundled_catalog = lambda: remote
    try:
        profiles = CFG.available_profiles(A.Vlm())
        assert any(p.profile_id == "archived-live" for p in profiles)
        assert CFG.resolve_model_profile(A.Vlm()).profile_id == "archived-live"
    finally:
        M.bundled_catalog = old


# --- User profiles / drafts --------------------------------------------------

def test_user_profile_file_keeps_version_1_and_status_fields():
    profile = CFG.resolve_model_profile(A.Vlm(model_profile_id="gemma-4-31b-it"))
    users = [CFG.profile_to_user_dict(dataclasses.replace(
        profile, status="deprecated", successor_profile_id="next-model"))]
    assert CFG.save_user_profiles(users) is True
    raw = json.loads(CFG.VLM_PROFILES_PATH.read_text(encoding="utf-8"))
    assert raw["version"] == 1
    saved = raw["profiles"][0]
    assert "origin" not in saved
    assert saved["status"] == "deprecated"
    assert saved["successor_profile_id"] == "next-model"


def test_new_vlm_model_ids_ignores_catalog_listed_ids_even_if_unconfirmed():
    remote, _ = M.catalog_from_mapping(_catalog_dict(
        _profile("unconfirmed", model_id="gemini-unconfirmed-9.9", capable=False)),
        app_version=constants.APP_VERSION)
    old = M.bundled_catalog
    M.bundled_catalog = lambda: remote
    try:
        assert M.new_vlm_model_ids("gemini", ["gemini-unconfirmed-9.9"]) == []
        assert "gemini-unconfirmed-9.9" not in M._known_vision_model_ids("gemini")
    finally:
        M.bundled_catalog = old


def test_profiles_are_resolved_by_alias_and_binding():
    profile = CFG.resolve_model_profile(A.Vlm(model_profile_id="google/gemma-4-31b-it"))
    assert profile is not None and profile.profile_id == "gemma-4-31b-it"


# --- Settings dialog integration ---------------------------------------------

def test_settings_dialog_uses_the_live_profiles_and_marks_unlisted_selection(monkeypatch):
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from locale_manager import LocaleManager
    from vlm_settings_dialog import VlmSettingsDialog

    get_string = LocaleManager("en", Path(__file__).resolve().parents[1] / "lang").get_string
    only_gemini, _ = M.catalog_from_mapping(_catalog_dict(_profile(
        "only-gemini", bindings={"gemini": {"model_id": "only-gemini", "vlm_capable": True}})),
        app_version="2.1.0")
    old = M.bundled_catalog
    M.bundled_catalog = lambda: only_gemini
    try:
        M.set_live_models("gemini", [M.LiveModel("gemma-4-31b-it")])
        settings = A.load_settings(A.get_default_config())
        settings.vlm.model_profile_id = "only-gemini"
        dlg = VlmSettingsDialog(settings, get_string)
        try:
            ids = [dlg.profile_combo.itemData(i) for i in range(dlg.profile_combo.count())]
            assert "only-gemini" in ids
            idx = ids.index("only-gemini")
            assert "not in" in dlg.profile_combo.itemText(idx).lower()
            assert any(p.canonical_model_id == "gemma-4-31b-it"
                       for p in CFG.available_profiles(settings.vlm))
        finally:
            dlg.close()
    finally:
        M.bundled_catalog = old


def test_settings_dialog_save_does_not_pin_an_empty_selection():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from vlm_settings_dialog import VlmSettingsDialog

    settings = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(settings, lambda sec, key, **kw: key)
    try:
        dlg._on_save()
        assert dlg._dialog_saved is True
    finally:
        dlg.close()
    assert settings.vlm.model_profile_id == ""


# --- Provider fallback switch (kept behavior) --------------------------------

def test_worker_uses_only_the_first_candidate_unless_provider_fallback_is_on(monkeypatch):
    from PySide6.QtCore import QCoreApplication
    QCoreApplication.instance() or QCoreApplication([])
    import vlm_secrets
    from vlm_worker import VlmCaptionWorker

    monkeypatch.setattr(vlm_secrets, "get_secret", lambda ref: "FAKEKEY")
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    settings = A.load_settings(A.get_default_config())
    settings.vlm.model_profile_id = "gemma-4-26b-a4b-it"
    settings.vlm.connection_order = "gemini,openrouter,cloudflare"
    settings.vlm.provider_fallback = False

    worker = VlmCaptionWorker(settings, get_string=lambda *a, **k: a[-1] if a else "")
    rt = worker._build_runtime()
    assert rt is not None
    assert rt["candidates"].connection_ids == ["builtin-gemini"]

    settings.vlm.provider_fallback = True
    rt = VlmCaptionWorker(settings, get_string=lambda *a, **k: a[-1] if a else "")._build_runtime()
    assert rt["candidates"].connection_ids[:2] == [
        "builtin-gemini", "builtin-openrouter"]


def test_existing_settings_keep_execution_mode_and_ignore_removed_identity_keys(
        tmp_path, monkeypatch):
    config_path = tmp_path / "config.ini"
    monkeypatch.setattr(A, "CONFIG_PATH", config_path)
    config_path.write_text(
        "[Vlm]\n"
        "execution_mode = custom_single\n"
        "selected_connection_id = cust-1\n"
        "strict_identity = True\n"
        "verified_bindings = gemma-4-31b-it:gemini\n",
        encoding="utf-8")

    settings = A.load_settings(A.load_config())
    assert not hasattr(settings.vlm, "strict_identity")
    assert not hasattr(settings.vlm, "verified_bindings")
    assert settings.vlm.provider_fallback is False
    assert settings.vlm.execution_mode == "custom_single"
    assert settings.vlm.selected_connection_id == "cust-1"
    assert A.save_config(settings) is True
    saved = config_path.read_text(encoding="utf-8")
    assert "strict_identity" not in saved
    assert "verified_bindings" not in saved
    assert "execution_mode = custom_single" in saved


def test_catalog_missing_live_model_can_build_a_generation_runtime(monkeypatch):
    from PySide6.QtCore import QCoreApplication
    QCoreApplication.instance() or QCoreApplication([])
    import vlm_secrets
    from vlm_worker import VlmCaptionWorker

    monkeypatch.setattr(M, "bundled_catalog",
                        lambda: M.VlmCatalog(catalog_version="0.0.0"))
    monkeypatch.setattr(vlm_secrets, "get_secret", lambda ref: "FAKEKEY")
    M.set_live_models("gemini", [M.LiveModel("gemini-live-only")])
    settings = A.load_settings(A.get_default_config())
    settings.vlm.connection_order = "gemini"
    settings.vlm.provider_fallback = False

    runtime = VlmCaptionWorker(
        settings, get_string=lambda *a, **k: a[-1] if a else "")._build_runtime()

    assert runtime is not None
    assert runtime["candidates"].connection_ids == ["builtin-gemini"]
    assert runtime["model_profile_id"].startswith("live-gemini-")


def test_bundled_json_and_registry_agree_except_for_capability_bits():
    registry = M.default_registry().all_profiles()
    raw = M.bundled_catalog().profiles
    assert [p.profile_id for p in registry] == [p.profile_id for p in raw]
    for reg_profile, raw_profile in zip(registry, raw):
        assert reg_profile.display_name == raw_profile.display_name
        assert reg_profile.canonical_model_id == raw_profile.canonical_model_id
        assert reg_profile.family == raw_profile.family
        assert reg_profile.base_model == raw_profile.base_model
        assert reg_profile.status == raw_profile.status
        assert reg_profile.successor_profile_id == raw_profile.successor_profile_id
        assert reg_profile.aliases == raw_profile.aliases
        assert list(reg_profile.bindings) == list(raw_profile.bindings)
        for provider_id, binding in reg_profile.bindings.items():
            assert binding.model_id == raw_profile.bindings[provider_id].model_id
            assert binding.vlm_capable is True


def test_live_bindings_for_one_catalog_profile_are_merged():
    M.set_live_models("gemini", [M.LiveModel("gemma-4-26b-a4b-it")])
    M.set_live_models("openrouter", [M.LiveModel("google/gemma-4-26b-a4b-it:free")])
    profile = next(p for p in CFG.available_profiles(A.Vlm())
                   if p.profile_id == "gemma-4-26b-a4b-it")
    assert profile.bindings["gemini"].vlm_capable is True
    assert profile.bindings["openrouter"].vlm_capable is True
    assert profile.bindings["openrouter"].model_id == "google/gemma-4-26b-a4b-it:free"


def test_live_capability_overrides_a_stale_catalog_capability_bit(monkeypatch):
    raw, _ = M.catalog_from_mapping(_catalog_dict(
        _profile("gemma-4-26b-a4b-it", capable=False)), app_version="2.1.0")
    old = M.bundled_catalog
    M.bundled_catalog = lambda: raw
    try:
        M.set_live_models("gemini", [M.LiveModel("gemma-4-26b-a4b-it")])
        profile = next(p for p in CFG.available_profiles(A.Vlm())
                       if p.profile_id == "gemma-4-26b-a4b-it")
        assert profile.bindings["gemini"].vlm_capable is True
        conns = CFG.build_connection_map(A.Vlm(), profile)
        assert conns["builtin-gemini"].enabled is True
    finally:
        M.bundled_catalog = old


def test_default_model_follows_live_list_order_not_catalog_order():
    # Bundled catalog order is 26B then 31B; the live list returns 31B first.
    M.set_live_models("gemini", [
        M.LiveModel("gemma-4-31b-it"),
        M.LiveModel("gemma-4-26b-a4b-it"),
    ])
    assert CFG.resolve_model_profile(A.Vlm()).profile_id == "gemma-4-31b-it"


def test_saved_alias_is_kept_when_live_list_loads():
    M.set_live_models("gemini", [M.LiveModel("gemma-4-31b-it")])
    settings = A.Vlm(model_profile_id="google/gemma-4-31b-it")
    profiles = CFG.available_profiles(settings)
    assert any(p.profile_id == "gemma-4-31b-it" for p in profiles)
    assert CFG.resolve_model_profile(settings).profile_id == "gemma-4-31b-it"


def test_unresolvable_explicit_selection_is_not_replaced_by_the_default():
    M.set_live_models("gemini", [M.LiveModel("gemma-4-31b-it")])
    settings = A.Vlm(model_profile_id="missing-profile")
    assert CFG.resolve_model_profile(settings) is None


def test_empty_live_list_removes_that_providers_catalog_entries(monkeypatch):
    only_gemini, _ = M.catalog_from_mapping(_catalog_dict(_profile(
        "only-gemini", bindings={"gemini": {"model_id": "only-gemini", "vlm_capable": True}})),
        app_version="2.1.0")
    old = M.bundled_catalog
    M.bundled_catalog = lambda: only_gemini
    try:
        M.set_live_models("gemini", [])
        profiles = CFG.available_profiles(A.Vlm())
        assert not any(p.profile_id == "only-gemini" for p in profiles)
        assert M.is_live_model("gemini", "only-gemini") is False
    finally:
        M.bundled_catalog = old


def test_dialog_fetch_keeps_an_existing_free_route_spelling():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from vlm_model_list import ModelCatalogEntry
    from locale_manager import LocaleManager
    from vlm_settings_dialog import VlmSettingsDialog

    get_string = LocaleManager("en", Path(__file__).resolve().parents[1] / "lang").get_string
    settings = A.load_settings(A.get_default_config())
    settings.vlm.model_profile_id = "gemma-4-26b-a4b-it"
    dlg = VlmSettingsDialog(settings, get_string)
    try:
        row = dlg._route_rows["builtin-openrouter"]
        dlg._on_model_list("builtin-openrouter", [
            ModelCatalogEntry("google/gemma-4-26b-a4b-it", True, True, "live"),
        ])
        assert row["model_edit"].currentText() == "google/gemma-4-26b-a4b-it:free"
    finally:
        dlg.close()


def test_dialog_close_keeps_a_live_only_selected_profile():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from locale_manager import LocaleManager
    from vlm_settings_dialog import VlmSettingsDialog

    get_string = LocaleManager("en", Path(__file__).resolve().parents[1] / "lang").get_string
    M.set_live_models("gemini", [M.LiveModel("gemini-live-only")])
    settings = A.load_settings(A.get_default_config())
    settings.vlm.model_profile_id = next(
        p.profile_id for p in CFG.available_profiles(settings.vlm)
        if p.canonical_model_id == "gemini-live-only")
    dlg = VlmSettingsDialog(settings, get_string)
    try:
        dlg._restore_unsaved_vlm()
        assert settings.vlm.model_profile_id
        assert "live-" in settings.vlm.model_profile_id
    finally:
        dlg.close()


# --- H-1 / H-2: one provider's list does not disable unknown providers --------

def test_one_provider_fetch_keeps_unfetched_routes_enabled():
    M.set_live_models("gemini", [M.LiveModel("gemma-4-31b-it")])
    settings = A.Vlm(model_profile_id="claude-opus-4-5")
    profile = CFG.resolve_model_profile(settings)
    assert profile is not None and profile.profile_id == "claude-opus-4-5"
    conns = CFG.build_connection_map(settings, profile)
    assert conns["builtin-anthropic"].enabled is True
    assert conns["builtin-gemini"].enabled is False


def test_empty_live_response_keeps_the_previous_provider_list():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from locale_manager import LocaleManager
    from vlm_settings_dialog import VlmSettingsDialog

    get_string = LocaleManager("en", Path(__file__).resolve().parents[1] / "lang").get_string
    M.set_live_models("gemini", [M.LiveModel("gemma-4-31b-it")])
    settings = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(settings, get_string)
    try:
        dlg._on_model_list("builtin-gemini", [])
        assert [m.model_id for m in M.live_models("gemini")] == ["gemma-4-31b-it"]
    finally:
        dlg.close()


# --- H-3 / H-4 / H-5: saved live selection and modifiers ---------------------

def test_saved_live_only_selection_resolves_without_a_live_list():
    # Find the deterministic synthetic id once, then simulate a restart with no
    # live cache and no bundled profile for that model.
    M.set_live_models("gemini", [M.LiveModel("gemini-live-only")])
    live_id = CFG.resolve_model_profile(A.Vlm()).profile_id
    M.clear_live_models()
    settings = A.Vlm(model_profile_id=live_id,
                     selected_provider_id="gemini",
                     selected_model_id="gemini-live-only")
    profile = CFG.resolve_model_profile(settings)
    assert profile is not None
    assert profile.profile_id == live_id
    assert profile.bindings["gemini"].model_id == "gemini-live-only"


def test_free_modifier_matches_the_live_bare_id_without_replacing_the_route():
    M.set_live_models("openrouter", [M.LiveModel("google/gemma-4-26b-a4b-it")])
    profile = M.bundled_catalog().get("gemma-4-26b-a4b-it")
    assert M.is_live_model("openrouter", "google/gemma-4-26b-a4b-it:free")
    conns = CFG.build_connection_map(A.Vlm(), profile)
    assert conns["builtin-openrouter"].enabled is True
    assert conns["builtin-openrouter"].model_id == "google/gemma-4-26b-a4b-it:free"


def test_fetch_does_not_overwrite_a_saved_free_override():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from locale_manager import LocaleManager
    from vlm_settings_dialog import VlmSettingsDialog
    from vlm_model_list import ModelCatalogEntry

    get_string = LocaleManager("en", Path(__file__).resolve().parents[1] / "lang").get_string
    settings = A.load_settings(A.get_default_config())
    settings.vlm.model_profile_id = "gemma-4-26b-a4b-it"
    settings.vlm.model_id_overrides = (
        "gemma-4-26b-a4b-it:groq=google/gemma-4-26b-a4b-it:free")
    dlg = VlmSettingsDialog(settings, get_string)
    try:
        dlg._on_model_list("builtin-groq", [
            ModelCatalogEntry("google/gemma-4-26b-a4b-it", True, True, "live"),
            ModelCatalogEntry("google/gemma-4-26b-a4b-it:free", True, True, "live"),
        ])
        assert settings.vlm.model_id_override_map()[
            "gemma-4-26b-a4b-it:groq"] == "google/gemma-4-26b-a4b-it:free"
    finally:
        dlg.close()


def test_dialog_default_matches_runtime_resolution_for_a_live_only_model():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from locale_manager import LocaleManager
    from vlm_settings_dialog import VlmSettingsDialog

    get_string = LocaleManager("en", Path(__file__).resolve().parents[1] / "lang").get_string
    M.set_live_models("gemini", [M.LiveModel("gemini-live-only")])
    settings = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(settings, get_string)
    try:
        runtime = CFG.resolve_model_profile(settings.vlm)
        assert runtime is not None
        assert dlg.profile_combo.currentData() == runtime.profile_id
    finally:
        dlg.close()


# --- H-7 / H-12: worker capability filtering and no-profile rejection --------

def test_worker_skips_unconfirmed_bindings(monkeypatch):
    from PySide6.QtCore import QCoreApplication
    QCoreApplication.instance() or QCoreApplication([])
    import vlm_secrets
    from vlm_worker import VlmCaptionWorker

    monkeypatch.setattr(vlm_secrets, "get_secret", lambda ref: "FAKEKEY")
    profile = dataclasses.replace(
        M.GEMMA_4_26B_A4B_IT,
        bindings={pid: dataclasses.replace(b, vlm_capable=(pid == "openrouter"))
                  for pid, b in M.GEMMA_4_26B_A4B_IT.bindings.items()})
    monkeypatch.setattr(CFG, "resolve_model_profile", lambda v: profile)
    settings = A.load_settings(A.get_default_config())
    settings.vlm.connection_order = "gemini,openrouter,cloudflare"
    settings.vlm.provider_fallback = True
    runtime = VlmCaptionWorker(settings, get_string=lambda *a, **k: a[-1] if a else "")._build_runtime()
    assert runtime is not None
    assert runtime["candidates"].connection_ids == ["builtin-openrouter"]


def test_worker_without_any_selectable_profile_tells_the_user(monkeypatch):
    from PySide6.QtCore import QCoreApplication
    QCoreApplication.instance() or QCoreApplication([])
    from vlm_worker import VlmCaptionWorker

    monkeypatch.setattr(M, "bundled_catalog",
                        lambda: M.VlmCatalog(catalog_version="0.0.0"))
    M.clear_live_models()
    settings = A.load_settings(A.get_default_config())
    worker = VlmCaptionWorker(settings, get_string=lambda sec, key, **kw: key)
    messages = []
    worker.log_message.connect(lambda msg, color: messages.append(msg))
    assert worker._build_runtime() is None
    assert "Error_No_Catalog_Profile" in messages


# --- H-9 / H-10 / H-11: restored catalog and dialog regressions --------------

def test_catalog_envelope_rejects_all_six_bad_cases():
    base = _catalog_dict(_profile("p"))
    cases = [
        {"version": 3},
        {"min_app_version": "99.0.0"},
        {"catalog_version": "newest"},
        {"version": None},
        {"version": True},
        {"profiles": {}},
    ]
    for patch in cases:
        raw = dict(base)
        raw.update(patch)
        catalog, reason = M.catalog_from_mapping(raw, app_version="2.1.0")
        assert catalog is None, patch
        assert reason


def test_refetching_a_provider_replaces_its_draft_candidates():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from locale_manager import LocaleManager
    from vlm_settings_dialog import VlmSettingsDialog
    from vlm_model_list import ModelCatalogEntry

    get_string = LocaleManager("en", Path(__file__).resolve().parents[1] / "lang").get_string
    settings = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(settings, get_string)
    try:
        dlg._on_model_list("builtin-gemini", [
            ModelCatalogEntry("gemini-new-one", True, True, "live")])
        assert ("gemini", "gemini-new-one") in dlg._new_model_ids
        dlg._on_model_list("builtin-gemini", [
            ModelCatalogEntry("gemini-new-two", True, True, "live")])
        assert ("gemini", "gemini-new-one") not in dlg._new_model_ids
        assert ("gemini", "gemini-new-two") in dlg._new_model_ids
    finally:
        dlg.close()


def test_profile_production_path_uses_the_profile_transaction(monkeypatch):
    from contextlib import contextmanager

    entered = []
    @contextmanager
    def fake_transaction():
        entered.append(1)
        yield

    from PySide6.QtWidgets import QApplication, QMessageBox
    QApplication.instance() or QApplication([])
    from vlm_settings_dialog import VlmSettingsDialog

    CFG.save_user_profiles([{
        "profile_id": "user-delete", "display_name": "Delete",
        "canonical_model_id": "gemini-live-only",
        "bindings": {"gemini": {"model_id": "gemini-live-only", "vlm_capable": True}},
    }])
    settings = A.load_settings(A.get_default_config())
    settings.vlm.model_profile_id = "user-delete"
    dlg = VlmSettingsDialog(settings, lambda sec, key, **kw: key)
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: QMessageBox.StandardButton.Yes)
    try:
        monkeypatch.setattr(CFG, "user_profiles_transaction", fake_transaction)
        dlg._del_profile()
    finally:
        dlg.close()
    assert entered


def test_saving_settings_keeps_a_saved_live_only_selection(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from vlm_settings_dialog import VlmSettingsDialog

    monkeypatch.setattr(A, "CONFIG_PATH", tmp_path / "config.ini")
    M.set_live_models("gemini", [M.LiveModel("gemini-live-only")])
    live_id = CFG.resolve_model_profile(A.Vlm()).profile_id
    M.clear_live_models()
    settings = A.load_settings(A.get_default_config())
    settings.vlm.model_profile_id = live_id
    settings.vlm.selected_provider_id = "gemini"
    settings.vlm.selected_model_id = "gemini-live-only"
    dlg = VlmSettingsDialog(settings, lambda sec, key, **kw: key)
    try:
        dlg._on_save()
        assert dlg._dialog_saved is True
    finally:
        dlg.close()
    assert settings.vlm.model_profile_id == live_id
    assert settings.vlm.selected_provider_id == "gemini"
    assert settings.vlm.selected_model_id == "gemini-live-only"
