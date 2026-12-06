"""未登録モデルからのプロファイル下書き（REQ-19〜REQ-22）のテスト。"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import app_settings as A
import vlm_config as CFG
import vlm_models as M


@pytest.fixture(autouse=True)
def _isolated_profiles(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "VLM_PROFILES_PATH", tmp_path / "vlm_profiles.json")
    M.clear_live_models()
    yield
    M.clear_live_models()


# --- canonical 候補（REQ-20） -------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("google/gemma-4-31b-it", "gemma-4-31b-it"),
    ("@cf/google/gemma-4-26b-a4b-it", "gemma-4-26b-a4b-it"),
    ("openai/gpt-5.6-sol:free", "gpt-5.6-sol"),
    ("qwen/qwen3.8-27b", "qwen3.8-27b"),
    ("gemma-4-31b-it", "gemma-4-31b-it"),
    ("  x-ai/grok-4.6:batch  ", "grok-4.6"),
    ("", ""),
])
def test_canonical_candidate_strips_prefix_and_modifiers(raw, expected):
    assert CFG.strip_provider_prefix(raw) == expected


# --- 厳格な束ね（REQ-20） -----------------------------------------------------

def test_draft_bundles_only_a_unique_strict_match():
    catalogs = {
        "openrouter": ["qwen/qwen3.8-27b", "qwen/qwen3.6-27b",
                       "google/gemma-4-26b-a4b-it"],
        "cloudflare": ["@cf/google/gemma-4-26b-a4b-it"],
    }
    draft = CFG.draft_profile_from_model_id("qwen/qwen3.8-27b", "groq", catalogs)
    assert draft["canonical_model_id"] == "qwen3.8-27b"
    assert draft["bindings"]["groq"] == {
        "model_id": "qwen/qwen3.8-27b", "vlm_capable": True}
    # 27b 同士だけを束ね、26b（別サイズ）は束ねない。
    assert draft["bindings"]["openrouter"]["model_id"] == "qwen/qwen3.8-27b"
    assert "cloudflare" not in draft["bindings"]
    assert draft["profile_id"].startswith("user-")
    assert draft["quantization"] == "unknown"


def test_draft_does_not_bundle_ambiguous_or_size_mismatched_ids():
    catalogs = {
        # 同じサイズ・同じトークンの候補が2つ → 迷うので束ねない。
        "openrouter": ["vendor/vision-27b", "other/vision-27b"],
    }
    draft = CFG.draft_profile_from_model_id("vendor/vision-27b", "gemini", catalogs)
    assert "openrouter" not in draft["bindings"]
    # サイズが違う候補だけ → 束ねない。
    draft = CFG.draft_profile_from_model_id(
        "google/gemma-4-31b-it", "gemini",
        {"cloudflare": ["@cf/google/gemma-4-26b-a4b-it"]})
    assert "cloudflare" not in draft["bindings"]


def test_draft_is_not_registered_until_the_editor_saves_it():
    draft = CFG.draft_profile_from_model_id("google/gemma-4-31b-it", "gemini", {})
    assert CFG.load_user_profiles() == []
    # エディタの保存経路（save_user_profiles）を通って初めて利用者プロファイルになる。
    assert CFG.save_user_profiles([draft]) is True
    assert [d["profile_id"] for d in CFG.load_user_profiles()] == [draft["profile_id"]]


# --- エディタの確認表示（REQ-20） ---------------------------------------------

def test_editor_warns_when_a_draft_bundles_multiple_providers(monkeypatch):
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    import vlm_profile_editor as E

    shown: list[str] = []
    monkeypatch.setattr(E.QMessageBox, "warning",
                        lambda *a, **k: shown.append(a[2] if len(a) > 2 else ""))
    draft = CFG.draft_profile_from_model_id(
        "qwen/qwen3.8-27b", "groq",
        {"openrouter": ["qwen/qwen3.8-27b"]})
    assert len(draft["bindings"]) == 2
    dlg = E.ProfileEditorDialog(
        lambda sec, key, **kw: f"{key}:{kw.get('providers', '')}", draft, draft=True)
    try:
        dlg._on_save()
    finally:
        dlg.close()
    assert len(shown) == 1 and "groq, openrouter" in shown[0]

    # 束ねが1プロバイダーだけなら確認は出さない。
    shown.clear()
    single = CFG.draft_profile_from_model_id("qwen/qwen3.8-27b", "groq", {})
    dlg = E.ProfileEditorDialog(lambda sec, key, **kw: key, single, draft=True)
    try:
        dlg._on_save()
    finally:
        dlg.close()
    assert shown == []


# --- 設定画面の導線 ----------------------------------------------------------

def test_model_list_fetch_enables_the_draft_button_and_opens_the_editor(monkeypatch):
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    import vlm_settings_dialog as D
    from vlm_model_list import ModelCatalogEntry

    settings = A.load_settings(A.get_default_config())
    dlg = D.VlmSettingsDialog(settings, lambda sec, key, **kw: key)
    captured: list[dict] = []
    try:
        assert dlg.profile_draft_btn.isEnabled() is False
        dlg._on_model_list("builtin-gemini", [
            ModelCatalogEntry("gemini-9.9-astra", True, True, "test")])
        assert ("gemini", "gemini-9.9-astra") in dlg._new_model_ids
        assert dlg.profile_draft_btn.isEnabled() is True

        monkeypatch.setattr(D.QInputDialog, "getItem",
                            lambda *a, **k: ("gemini: gemini-9.9-astra", True))
        monkeypatch.setattr(dlg, "_open_profile_editor",
                            lambda src, **kw: captured.append(
                                {"src": src, **kw}))
        dlg._draft_profile()
        assert captured and captured[0]["is_draft"] is True
        draft = captured[0]["src"]
        assert draft["canonical_model_id"] == "gemini-9.9-astra"
        assert draft["bindings"]["gemini"]["model_id"] == "gemini-9.9-astra"
        assert draft["profile_id"].startswith("user-")
    finally:
        dlg.close()


# --- 作成ツール（REQ-27） -----------------------------------------------------

