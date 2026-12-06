"""未登録モデルからの下書き（REQ-19〜REQ-22）と作成ツール（REQ-27）のテスト。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import app_settings as A
import vlm_config as CFG
import vlm_models as M


@pytest.fixture(autouse=True)
def _isolated_profiles(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "VLM_PROFILES_PATH", tmp_path / "vlm_profiles.json")
    M.set_remote_catalog_layer(None)
    yield
    M.set_remote_catalog_layer(None)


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

def test_verify_bindings_reports_missing_ids_and_unchecked_providers():
    import build_vlm_catalog as T

    catalog = {
        "profiles": [
            {"profile_id": "p1", "bindings": {
                "gemini": {"model_id": "gemma-4-31b-it"},
                "openrouter": {"model_id": "google/gemma-4-31b-it"},
            }},
            {"profile_id": "p2", "bindings": {
                "groq": {"model_id": "qwen/qwen3.8-27b"},
            }},
        ]
    }
    lists = {
        "gemini": ["gemma-4-31b-it"],
        "openrouter": ["google/gemma-4-31b-it", "other/model"],
    }
    problems = T.verify_bindings(catalog, lists)
    # 一覧自体が無いプロバイダーは「確認できない」として失敗する（fail closed）。
    assert len(problems) == 1
    assert "no model list" in problems[0] and "groq" in problems[0]

    # 一覧はあるが ID が無い（タイプミス級）ケースも失敗する。
    problems = T.verify_bindings(catalog, {
        "gemini": ["gemma-4-31b-it"],
        "openrouter": ["google/gemma-4-31b-it"],
        "groq": ["qwen/qwen3.6-27b"],
    })
    assert any("qwen/qwen3.8-27b" in p and "groq" in p for p in problems)

    assert T.verify_bindings(catalog, {
        "gemini": ["gemma-4-31b-it"],
        "openrouter": ["google/gemma-4-31b-it"],
        "groq": ["qwen/qwen3.8-27b"],
    }) == []


def test_draft_catalog_adds_unlisted_models_without_removing_existing(tmp_path):
    import build_vlm_catalog as T

    base = json.loads((ROOT / "catalog" / "vlm_model_catalog.json")
                      .read_text(encoding="utf-8"))
    lists = {
        "gemini": ["gemma-4-31b-it", "gemini-9.9-astra"],
        "openrouter": ["google/gemma-4-31b-it", "google/gemini-9.9-astra"],
    }
    candidate = T.draft_catalog(base, lists, catalog_version="2026.12.2")
    assert candidate["catalog_version"] == "2026.12.2"
    assert len(candidate["profiles"]) == len(base["profiles"]) + 1
    added = [p for p in candidate["profiles"]
             if p["canonical_model_id"] == "gemini-9.9-astra"]
    assert len(added) == 1
    # 下書きは実在する他プロバイダー ID を束ねる（表記ゆれはツール側で吸収）。
    assert added[0]["bindings"]["openrouter"]["model_id"] == "google/gemini-9.9-astra"
    # 既存エントリは消さない。
    assert candidate["profiles"][0] == base["profiles"][0]
    # 生成した下書きの binding は実在確認を通る（既存エントリの経路は
    # このテストの一覧に無いため、追加分だけを確認する）。
    assert T.verify_bindings({"profiles": added}, lists) == []


def test_verify_bindings_rejects_a_non_array_model_list():
    import build_vlm_catalog as T

    catalog = {"profiles": [{"profile_id": "p", "bindings": {
        "openrouter": {"model_id": "acme/vision-28b"}}}]}
    problems = T.verify_bindings(catalog, {"openrouter": "acme/vision-28b-preview"})
    assert len(problems) == 1 and "array of strings" in problems[0]


def test_draft_catalog_uses_the_base_bindings_as_the_registered_set():
    import build_vlm_catalog as T

    base = {"version": 2, "profiles": [{
        "profile_id": "p", "canonical_model_id": "known-model",
        "bindings": {"gemini": {"model_id": "known-model"}},
    }]}
    candidate = T.draft_catalog(
        base, {"gemini": ["known-model", "gemini-9.9-astra"]},
        catalog_version="2027.1.1")
    added = [p["canonical_model_id"] for p in candidate["profiles"]]
    assert added == ["known-model", "gemini-9.9-astra"]


def test_draft_catalog_does_not_duplicate_the_same_model_from_two_spellings():
    import build_vlm_catalog as T

    base = {"version": 2, "profiles": []}
    lists = {
        "anthropic": ["claude-sonnet-4-99"],
        "openrouter": ["anthropic/claude-sonnet-4.99"],
    }
    candidate = T.draft_catalog(base, lists, catalog_version="2027.1.1")
    drafts = [p for p in candidate["profiles"]
              if p["canonical_model_id"] == "claude-sonnet-4-99"]
    assert len(drafts) == 1
    assert set(drafts[0]["bindings"]) == {"anthropic", "openrouter"}


def test_verify_without_lists_fetches_the_provider_lists(monkeypatch, tmp_path, capsys):
    import build_vlm_catalog as tool

    catalog = {
        "profiles": [{
            "profile_id": "p1",
            "bindings": {"gemini": {"model_id": "gemini-4-vlm"}},
        }],
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    called = []

    def fake_fetch(providers):
        called.append(tuple(providers))
        return {"gemini": ["gemini-4-vlm"]}, {}

    monkeypatch.setattr(tool, "fetch_provider_lists", fake_fetch)

    assert tool.main(["verify", "--catalog", str(catalog_path),
                      "--providers", "gemini"]) == 0
    assert called == [("gemini",)]
