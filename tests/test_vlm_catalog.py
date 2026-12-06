"""VLM モデルカタログ（JSON 化・リモート更新・自動複写）のテスト。

仕様: docs の VLM モデルプロファイル JSON 化仕様（REQ-1〜REQ-18, REQ-23, REQ-29）。
ネットワークは差し替え、実ファイルは tmp_path に隔離する（オフライン）。
"""
from __future__ import annotations

import dataclasses
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import app_settings as A
import constants
import vlm_catalog_update as U
import vlm_config as CFG
import vlm_models as M

# --- helpers -----------------------------------------------------------------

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


class _Response:
    def __init__(self, status=200, content=b"", headers=None):
        self.status_code = status
        self.content = content
        self.headers = headers or {}


@pytest.fixture(autouse=True)
def _isolated_catalog(tmp_path, monkeypatch):
    """カタログ層・キャッシュ・ユーザープロファイルをテストごとに隔離する。"""
    M.set_remote_catalog_layer(None)
    monkeypatch.setattr(U, "CACHE_PATH", tmp_path / "cache.json")
    monkeypatch.setattr(U, "PREVIOUS_PATH", tmp_path / "previous.json")
    monkeypatch.setattr(CFG, "VLM_PROFILES_PATH", tmp_path / "vlm_profiles.json")
    yield
    M.set_remote_catalog_layer(None)


def _write(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


# --- 同梱カタログ / スキーマ -------------------------------------------------

def test_bundled_catalog_has_the_19_shipped_profiles():
    catalog = M.bundled_catalog()
    ids = [p.profile_id for p in catalog.profiles]
    assert len(ids) == 19
    assert catalog.catalog_version == "2026.12.1"
    assert ids[0] == "gemma-4-26b-a4b-it"
    assert "grok-4-6" in ids
    # REQ-5: 書き出し後の全 binding に vlm_capable=true が付いている。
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
    assert p.status == "active"        # 型違い → 既定
    assert p.aliases == ()             # 型違い → 既定
    assert p.quantization == "unknown"  # 欠落/None → 既定
    # literal true のみ真。文字列 "true" は未確認。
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
    raw = _catalog_dict(
        _profile("dup", model_id="first"),
        _profile("dup", model_id="second"),
    )
    catalog, _ = M.catalog_from_mapping(raw, app_version="2.1.0")
    assert len(catalog.profiles) == 1
    assert catalog.get("dup").canonical_model_id == "second"


@pytest.mark.parametrize("mutate,expected", [
    (lambda d: d.update(version=3), "schema version"),
    (lambda d: d.update(min_app_version="99.0.0"), "min_app_version"),
    (lambda d: d.update(catalog_version="not-a-version"), "catalog_version"),
    (lambda d: d.pop("version"), "version"),
    (lambda d: d.update(version=True), "version"),
    (lambda d: d.update(profiles={}), "profiles"),
])
def test_whole_file_is_rejected_for_bad_envelope(mutate, expected):
    raw = _catalog_dict(_profile("p1"))
    mutate(raw)
    catalog, reason = M.catalog_from_mapping(raw, app_version=constants.APP_VERSION)
    assert catalog is None
    assert expected in reason


def test_version_compare_is_numeric_not_lexicographic():
    assert M.parse_catalog_version("2026.9.1") < M.parse_catalog_version("2026.12.1")
    newer = M.VlmCatalog(catalog_version="2026.9.10")
    assert M.catalog_is_newer(newer, ["2026.9.9"]) is True
    assert M.catalog_is_newer(newer, ["2026.12.1"]) is False


# --- 出荷カタログ層の合成（同梱 → リモート） ---------------------------------

def test_remote_layer_replaces_content_and_keeps_order():
    remote, _ = M.catalog_from_mapping(_catalog_dict(
        _profile("gemma-4-26b-a4b-it", model_id="gemma-4-26b-a4b-it-v2"),
        _profile("brand-new"),
    ), app_version=constants.APP_VERSION)
    M.set_remote_catalog_layer(remote)
    shipped = M.shipped_profiles()
    ids = [p.profile_id for p in shipped]
    assert ids[0] == "gemma-4-26b-a4b-it"          # 初出位置を維持
    assert ids[-1] == "brand-new"                  # 新規は末尾
    assert shipped[0].canonical_model_id == "gemma-4-26b-a4b-it-v2"
    assert len(ids) == 20


def test_known_profile_lookup_ignores_the_user_layer():
    """REQ-5: 能力判定の参照先は出荷カタログ層だけ（利用者層は含めない）。"""
    CFG.save_user_profiles([{
        "profile_id": "user-hidden", "display_name": "Hidden",
        "canonical_model_id": "user-only-model",
        "bindings": {"gemini": {"model_id": "user-only-model"}},
    }])
    assert M._known_profile_for_model("gemini", "user-only-model") is None
    assert any(p.profile_id == "user-hidden" for p in CFG.all_profiles())


# --- 既定解決（REQ-18） ------------------------------------------------------

def test_default_profile_is_the_first_active_with_a_capable_binding():
    remote, _ = M.catalog_from_mapping(_catalog_dict(
        _profile("unconfirmed", capable=False),
        _profile("archived-first", status="archived"),
        _profile("deprecated-first", status="deprecated"),
        _profile("usable"),
    ), app_version=constants.APP_VERSION)
    M.set_remote_catalog_layer(remote)
    # 同梱分が先に並ぶため、既定は出荷カタログ順で最初の選べるもの。
    assert CFG.default_model_profile().profile_id == "gemma-4-26b-a4b-it"
    only_remote = CFG.default_model_profile(remote.profiles)
    # deprecated は一覧には残るが、既定には選ばない（REQ-18 は active のみ）。
    assert only_remote.profile_id == "usable"


def test_no_capable_profile_means_unselected():
    remote, _ = M.catalog_from_mapping(_catalog_dict(
        _profile("x", capable=False),
    ), app_version=constants.APP_VERSION)
    M.set_remote_catalog_layer(remote)
    settings = A.Vlm(model_profile_id="missing")
    # 同梱分は残っているので、合成結果には選べるプロファイルがある。
    assert CFG.resolve_model_profile(settings) is not None
    assert CFG.default_model_profile(list(remote.profiles)) is None


# --- カタログ外複写（REQ-16） -------------------------------------------------

def test_catalog_copy_preserves_selection_and_origin_across_save():
    settings = A.Vlm(model_profile_id="claude-opus-4-5")
    profile = CFG.resolve_model_profile(settings)
    assert profile is not None
    settings.selected_profile_snapshot = CFG.snapshot_profile(profile)

    # そのプロファイルを消したリモートカタログを採用する。
    remote, _ = M.catalog_from_mapping(_catalog_dict(
        _profile("some-other-profile"),
    ), app_version=constants.APP_VERSION)
    M.set_remote_catalog_layer(remote)
    # 同梱分にはまだ残っているので「消えた」ことにならない（REQ-16）。
    assert CFG.ensure_catalog_copy(settings) is None

    # 同梱からも消えた状況を作る（bundled を空として差し替える）。
    import vlm_models
    original = vlm_models.bundled_catalog
    vlm_models.bundled_catalog = lambda: remote
    try:
        copied = CFG.ensure_catalog_copy(settings)
    finally:
        vlm_models.bundled_catalog = original
    assert copied == "claude-opus-4-5"
    reloaded = next(d for d in CFG.load_user_profiles()
                    if d["profile_id"] == "claude-opus-4-5")
    assert reloaded["origin"] == M.CATALOG_COPY_ORIGIN
    assert reloaded["bindings"]["anthropic"]["vlm_capable"] is True
    # 解決結果は複写（カタログ外）になり、選択が維持される。
    profile = CFG.resolve_model_profile(settings)
    assert profile.profile_id == "claude-opus-4-5"
    assert profile.origin == M.CATALOG_COPY_ORIGIN


def test_catalog_copy_is_expired_when_the_profile_is_relisted():
    CFG.save_user_profiles([{
        "profile_id": "gemma-4-31b-it", "display_name": "Copy",
        "canonical_model_id": "gemma-4-31b-it",
        "origin": M.CATALOG_COPY_ORIGIN,
        "bindings": {"gemini": {"model_id": "gemma-4-31b-it", "vlm_capable": True}},
    }])
    expired = CFG.expire_catalog_copies()
    assert expired == ["gemma-4-31b-it"]
    assert not any(d["profile_id"] == "gemma-4-31b-it"
                   for d in CFG.load_user_profiles())


def test_origin_survives_the_editor_save_path(tmp_path):
    """複写の由来印は編集保存（未知キーを落とす経路）を跨いで保持される（REQ-16）。"""
    from PySide6.QtWidgets import QApplication

    from vlm_profile_editor import ProfileEditorDialog
    QApplication.instance() or QApplication([])

    src = {"profile_id": "user-copy", "display_name": "Copy",
           "canonical_model_id": "gemma-4-26b-a4b-it",
           "origin": M.CATALOG_COPY_ORIGIN,
           "bindings": {"gemini": {"model_id": "gemma-4-26b-a4b-it",
                                    "vlm_capable": True}}}
    dlg = ProfileEditorDialog(lambda sec, key, **kw: key, src)
    try:
        dlg._on_save()
        result = dlg.result_profile()
    finally:
        dlg.close()
    assert result is not None and result["origin"] == M.CATALOG_COPY_ORIGIN


# --- リモート更新（REQ-6〜REQ-12） -------------------------------------------

def _settings(**kwargs):
    settings = A.Vlm(**kwargs)
    return settings


def _payload(**kwargs):
    return json.dumps(_catalog_dict(_profile("new-profile"), **kwargs)).encode("utf-8")


def test_fetch_adopts_a_newer_catalog_and_keeps_the_previous_generation():
    settings = _settings(catalog_url="https://mirror.example/catalog.json")
    seen = {}

    def fake_get(url, *, headers, timeout):
        seen["url"] = url
        seen["headers"] = headers
        return _Response(200, _payload(version="2027.2.1"),
                         {"ETag": '"abc"', "Last-Modified": "Wed, 01 Jan 2027 00:00:00 GMT"})

    U.CACHE_PATH.write_text(json.dumps(_catalog_dict(_profile("old"))),
                            encoding="utf-8")
    result = U.fetch_and_adopt(settings, http_get=fake_get)
    assert result.status == U.STATUS_ADOPTED and result.adopted
    assert seen["url"] == "https://mirror.example/catalog.json"   # REQ-12
    assert U.CACHE_PATH.is_file()
    assert U.PREVIOUS_PATH.is_file()
    assert M.remote_catalog_layer().catalog_version == "2027.2.1"
    assert settings.catalog_etag == '"abc"'
    assert settings.catalog_last_modified.startswith("Wed,")
    assert settings.catalog_last_success
    # 一時ファイルを残さない（原子的書き換え）。
    assert not list(U.CACHE_PATH.parent.glob("*.tmp"))


def test_304_updates_the_success_time_and_keeps_the_cache():
    # 起動時に採用済みキャッシュがある状況（304 はその維持）。
    M.set_remote_catalog_layer(M.VlmCatalog(catalog_version="2026.12.1"))
    _write(U.CACHE_PATH, _catalog_dict(_profile("cached"), version="2026.12.1"))
    settings = _settings(catalog_last_success="",
                         catalog_etag='"abc"',
                         catalog_etag_version="2026.12.1",
                         catalog_last_modified="Wed, 01 Jan 2027 00:00:00 GMT")
    sent = {}

    def fake_get(url, *, headers, timeout):
        sent.update(headers)
        return _Response(304)

    result = U.fetch_and_adopt(settings, http_get=fake_get)
    assert result.status == U.STATUS_UNCHANGED
    assert settings.catalog_last_success
    # 304 も「取得成功」: 次回起動時（TTL 内）は再取得しない。
    assert U.should_fetch(settings) is False
    # 検証子は再起動を跨いで使われる（設定側に保持し、次回の GET に載せる）。
    assert sent["If-None-Match"] == '"abc"'
    assert sent["If-Modified-Since"].startswith("Wed,")


@pytest.mark.parametrize("payload,expected", [
    (b"{not json", U.STATUS_INVALID),
    # version 超過
    (json.dumps(_catalog_dict(_profile("p"), schema=3)).encode(), U.STATUS_INVALID),
    # min_app_version 不達
    (json.dumps(_catalog_dict(_profile("p"), min_app="99.0.0")).encode(), U.STATUS_INVALID),
    # 数値タプルへ変換できない版
    (json.dumps(_catalog_dict(_profile("p"), version="newest")).encode(), U.STATUS_INVALID),
    # 同版・旧版（手動確認でも採用しない）
    (json.dumps(_catalog_dict(_profile("p"), version="2026.12.1")).encode(),
     U.STATUS_NOT_NEWER),
])
def test_bad_or_older_catalogs_are_not_adopted_and_keep_the_success_time(
        payload, expected):
    settings = _settings(catalog_last_success="2027-01-01T00:00:00+00:00")
    before = settings.catalog_last_success
    result = U.fetch_and_adopt(
        settings, http_get=lambda *a, **k: _Response(200, payload))
    assert result.status == expected
    assert settings.catalog_last_success == before
    assert M.remote_catalog_layer() is None


def test_network_failure_keeps_working_on_the_existing_catalog():
    settings = _settings()

    def boom(*a, **k):
        raise OSError("offline")

    result = U.fetch_and_adopt(settings, http_get=boom)
    assert result.status == U.STATUS_NETWORK_ERROR
    assert M.remote_catalog_layer() is None
    # 同梱カタログはそのまま使える（起動・生成は従来どおり）。
    assert M.default_registry().all_profiles()


# --- 起動時 TTL（REQ-7/REQ-11） ----------------------------------------------

def test_should_fetch_follows_ttl_and_auto_update_switch():
    settings = _settings(catalog_auto_update=True, catalog_last_success="")
    # 採用済みキャッシュが無ければ TTL 内でも取得対象。
    assert U.should_fetch(settings) is True

    remote, _ = M.catalog_from_mapping(_catalog_dict(_profile("p")),
                                       app_version=constants.APP_VERSION)
    M.set_remote_catalog_layer(remote)
    now = datetime(2027, 1, 2, tzinfo=timezone.utc)
    settings.catalog_last_success = (now - timedelta(hours=23)).isoformat()
    assert U.should_fetch(settings, now=now) is False
    settings.catalog_last_success = (now - timedelta(hours=25)).isoformat()
    assert U.should_fetch(settings, now=now) is True
    # 自動更新オフでは TTL を超えていても取得しない（手動確認のみ）。
    settings.catalog_auto_update = False
    assert U.should_fetch(settings, now=now) is False
    # 壊れた時刻・未来の時刻は未確認扱いで取得する。
    settings.catalog_auto_update = True
    settings.catalog_last_success = "not-a-timestamp"
    assert U.should_fetch(settings, now=now) is True
    settings.catalog_last_success = (now + timedelta(days=1)).isoformat()
    assert U.should_fetch(settings, now=now) is True


def test_startup_prefers_the_valid_cache_then_previous_then_bundled(tmp_path):
    # 壊れた現行キャッシュ + 正常な前回正常分 → 前回正常分で起動。
    U.CACHE_PATH.write_text("{broken", encoding="utf-8")
    _write(U.PREVIOUS_PATH, _catalog_dict(_profile("from-previous"), version="2027.3.1"))
    settings = _settings()
    U.load_startup_catalog(settings)
    assert M.remote_catalog_layer().catalog_version == "2027.3.1"

    # 現行が正常ならそちらを優先。
    _write(U.CACHE_PATH, _catalog_dict(_profile("from-cache"), version="2027.4.1"))
    M.set_remote_catalog_layer(None)
    U.load_startup_catalog(settings)
    assert M.remote_catalog_layer().catalog_version == "2027.4.1"

    # 両方壊れていれば同梱分で起動する。
    U.CACHE_PATH.write_text("{broken", encoding="utf-8")
    U.PREVIOUS_PATH.write_text("{broken", encoding="utf-8")
    M.set_remote_catalog_layer(None)
    U.load_startup_catalog(settings)
    assert M.remote_catalog_layer() is None
    assert M.default_registry().all_profiles()


def test_startup_ignores_a_cache_older_than_the_bundled_catalog():
    _write(U.CACHE_PATH, _catalog_dict(_profile("stale"), version="2020.1.1"))
    U.load_startup_catalog(_settings())
    assert M.remote_catalog_layer() is None
    assert M.shipped_profiles()[0].profile_id == "gemma-4-26b-a4b-it"


# --- 設定画面のカタログ情報（REQ-10/REQ-12） ---------------------------------

def test_catalog_info_reports_version_date_and_last_result():
    settings = _settings(catalog_url="")
    info = U.catalog_info(settings)
    assert info["version"] == "2026.12.1"
    assert info["source"] == "bundled"
    assert info["last_check"] == {}
    settings.catalog_last_check = U.CatalogUpdateResult(
        U.STATUS_ADOPTED, catalog_version="2027.2.1").as_check_record()
    info = U.catalog_info(settings)
    assert info["last_check"]["status"] == U.STATUS_ADOPTED
    assert info["last_check"]["version"] == "2027.2.1"


def test_settings_dialog_shows_catalog_information_and_filters_profiles(
        tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from locale_manager import LocaleManager
    from vlm_settings_dialog import VlmSettingsDialog

    get_string = LocaleManager("en", Path(__file__).resolve().parents[1] / "lang").get_string
    remote, _ = M.catalog_from_mapping(_catalog_dict(
        _profile("deprecated-profile", status="deprecated",
                 successor="usable-successor"),
        _profile("archived-profile", status="archived"),
        _profile("unconfirmed-profile", capable=False),
        _profile("usable-successor"),
    ), app_version=constants.APP_VERSION)
    M.set_remote_catalog_layer(remote)

    settings = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(settings, get_string)
    try:
        labels = [dlg.profile_combo.itemText(i) for i in range(dlg.profile_combo.count())]
        ids = [dlg.profile_combo.itemData(i) for i in range(dlg.profile_combo.count())]
        # deprecated は一覧に残る（ラベルに提供終了を付ける）。
        assert "deprecated-profile" in ids
        assert any("(discontinued)" in label for label in labels)
        # archived・未確認・カタログ外は新規の選択肢に出さない。
        assert "archived-profile" not in ids
        assert "unconfirmed-profile" not in ids
        # 情報欄には採用中の版・更新日・最終確認結果が出る。
        assert "2027.1.1" in dlg.catalog_info_label.text()
        assert "(downloaded)" in dlg.catalog_info_label.text()
        assert "2027-01-01" in dlg.catalog_info_label.text()
        assert "not checked yet" in dlg.catalog_status_label.text()
        # deprecated の理由ツールチップには、条件を満たす後継名だけを出す。
        idx = ids.index("deprecated-profile")
        tip = dlg.profile_combo.itemData(idx, Qt.ItemDataRole.ToolTipRole)
        assert "discontinued" in tip and "usable-successor" in tip.lower()
    finally:
        dlg.close()


def test_settings_dialog_keeps_the_selected_archived_or_catalog_copy():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from locale_manager import LocaleManager
    from vlm_settings_dialog import VlmSettingsDialog

    get_string = LocaleManager("en", Path(__file__).resolve().parents[1] / "lang").get_string
    remote, _ = M.catalog_from_mapping(_catalog_dict(
        _profile("archived-selected", status="archived"),
    ), app_version=constants.APP_VERSION)
    M.set_remote_catalog_layer(remote)
    settings = A.load_settings(A.get_default_config())
    settings.vlm.model_profile_id = "archived-selected"
    dlg = VlmSettingsDialog(settings, get_string)
    try:
        ids = [dlg.profile_combo.itemData(i) for i in range(dlg.profile_combo.count())]
        assert "archived-selected" in ids   # 選択中のときだけ表示する
        idx = ids.index("archived-selected")
        assert "(archived)" in dlg.profile_combo.itemText(idx)
    finally:
        dlg.close()


# --- REQ-23: プロバイダー切替（既定オフ） -------------------------------------

def test_worker_uses_only_the_first_candidate_unless_provider_fallback_is_on(
        monkeypatch):
    from PySide6.QtCore import QCoreApplication
    QCoreApplication.instance() or QCoreApplication([])
    import vlm_secrets
    from vlm_worker import VlmCaptionWorker

    monkeypatch.setattr(vlm_secrets, "get_secret", lambda ref: "FAKEKEY")
    # Cloudflare の有効可否がホスト環境の変数で揺れないようにする。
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
    rt = VlmCaptionWorker(settings, get_string=lambda *a, **k: a[-1] if a else "")._build_runtime()
    assert rt["candidates"].connection_ids == ["builtin-openrouter"]


def test_existing_settings_keep_execution_mode_and_ignore_removed_identity_keys(
        tmp_path, monkeypatch):
    config_path = tmp_path / "config.ini"
    monkeypatch.setattr(A, "CONFIG_PATH", config_path)
    cfg = A.get_default_config()
    cfg.set("Vlm", "execution_mode", "custom_single")
    cfg.set("Vlm", "selected_connection_id", "cust-1")
    cfg.set("Vlm", "strict_identity", "True")
    cfg.set("Vlm", "verified_bindings", "gemma-4-31b-it:gemini")
    config_path.write_text(
        "[Vlm]\n"
        "execution_mode = custom_single\n"
        "selected_connection_id = cust-1\n"
        "strict_identity = True\n"
        "verified_bindings = gemma-4-31b-it:gemini\n",
        encoding="utf-8")

    settings = A.load_settings(cfg)
    # REQ-23/REQ-25: 旧・同一性設定は無視され、切替は既定オフから始まる。
    assert not hasattr(settings.vlm, "strict_identity")
    assert not hasattr(settings.vlm, "verified_bindings")
    assert settings.vlm.provider_fallback is False
    assert settings.vlm.execution_mode == "custom_single"
    assert settings.vlm.selected_connection_id == "cust-1"
    # 保存経路でも廃止キーを書き戻さない。
    assert A.save_config(settings) is True
    saved = config_path.read_text(encoding="utf-8")
    assert "strict_identity" not in saved
    assert "verified_bindings" not in saved
    assert "execution_mode = custom_single" in saved


# --- REQ-8: 採用は「次の生成実行のスナップショット」から -----------------------

def test_adopted_catalog_is_visible_to_the_next_resolution():
    settings = A.load_settings(A.get_default_config())
    settings.vlm.model_profile_id = "gemma-4-26b-a4b-it"
    before = CFG.resolve_model_profile(settings)
    assert before.canonical_model_id == "gemma-4-26b-a4b-it"

    remote, _ = M.catalog_from_mapping(_catalog_dict(
        _profile("gemma-4-26b-a4b-it", model_id="gemma-4-26b-a4b-it-next"),
    ), app_version=constants.APP_VERSION)
    M.set_remote_catalog_layer(remote)

    after = CFG.resolve_model_profile(settings)
    assert after.canonical_model_id == "gemma-4-26b-a4b-it-next"
    # 実行中のスナップショット（先に解決したオブジェクト）は変わらない。
    assert before.canonical_model_id == "gemma-4-26b-a4b-it"


def test_failed_fetch_keeps_the_adopted_cache_or_the_bundled_catalog():
    # キャッシュがある場合: 不採用の取得結果で現行キャッシュを置き換えない。
    adopted, _ = M.catalog_from_mapping(_catalog_dict(_profile("kept"), version="2027.5.1"),
                                        app_version=constants.APP_VERSION)
    M.set_remote_catalog_layer(adopted)
    settings = A.load_settings(A.get_default_config())
    result = U.fetch_and_adopt(
        settings, http_get=lambda *a, **k: _Response(200, b"{broken"))
    assert result.status == U.STATUS_INVALID
    assert M.remote_catalog_layer().catalog_version == "2027.5.1"

    # キャッシュが無い場合: 同梱カタログで従来どおり動く。
    M.set_remote_catalog_layer(None)
    result = U.fetch_and_adopt(
        settings, http_get=lambda *a, **k: _Response(500))
    assert result.status == U.STATUS_NETWORK_ERROR
    assert M.default_registry().all_profiles()
    assert CFG.resolve_model_profile(settings).profile_id == "gemma-4-26b-a4b-it"


def test_worker_keeps_the_catalog_snapshot_it_started_with(monkeypatch):
    """REQ-8: 採用は次の生成実行のスナップショットから（実行中の rt は変わらない）。"""
    from PySide6.QtCore import QCoreApplication
    QCoreApplication.instance() or QCoreApplication([])
    import vlm_secrets
    from vlm_worker import VlmCaptionWorker

    monkeypatch.setattr(vlm_secrets, "get_secret", lambda ref: "FAKEKEY")
    settings = A.load_settings(A.get_default_config())
    settings.vlm.model_profile_id = "gemma-4-26b-a4b-it"
    rt = VlmCaptionWorker(settings, get_string=lambda *a, **k: a[-1] if a else "")._build_runtime()
    candidates_before = list(rt["candidates"].connection_ids)
    assert candidates_before == ["builtin-gemini"]

    remote, _ = M.catalog_from_mapping(_catalog_dict(
        _profile("gemma-4-26b-a4b-it", capable=False),
    ), app_version=constants.APP_VERSION)
    M.set_remote_catalog_layer(remote)
    # 実行開始済みのスナップショットは影響を受けない。
    assert rt["candidates"].connection_ids == candidates_before
    # 次の実行では新しいカタログ（全 binding 未確認）で候補が無くなる。
    rt2 = VlmCaptionWorker(settings, get_string=lambda *a, **k: a[-1] if a else "")._build_runtime()
    assert rt2["candidates"].connection_ids == []


def test_selected_profile_with_all_bindings_unconfirmed_shows_the_warning():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from locale_manager import LocaleManager
    from vlm_settings_dialog import VlmSettingsDialog

    remote, _ = M.catalog_from_mapping(_catalog_dict(
        _profile("gemma-4-26b-a4b-it", capable=False),
    ), app_version=constants.APP_VERSION)
    M.set_remote_catalog_layer(remote)
    settings = A.load_settings(A.get_default_config())
    settings.vlm.model_profile_id = "gemma-4-26b-a4b-it"
    get_string = LocaleManager("en", Path(__file__).resolve().parents[1] / "lang").get_string
    dlg = VlmSettingsDialog(settings, get_string)
    try:
        assert dlg.profile_route_warning.isVisibleTo(dlg) is True
        assert "No usable route" in dlg.profile_route_warning.text()
        # 経路の状態欄にも未確認が出る。
        assert "not confirmed" in dlg._route_rows["builtin-gemini"]["status"].toolTip()
    finally:
        dlg.close()


def test_worker_without_any_catalog_profile_tells_the_user_to_open_settings():
    from PySide6.QtCore import QCoreApplication
    QCoreApplication.instance() or QCoreApplication([])
    from vlm_worker import VlmCaptionWorker

    settings = A.load_settings(A.get_default_config())
    original = M.bundled_catalog
    M.set_remote_catalog_layer(None)
    M.bundled_catalog = lambda: M.VlmCatalog(catalog_version="0.0.0")
    try:
        worker = VlmCaptionWorker(settings, get_string=lambda *a, **k: a[-1] if a else "")
        messages = []
        worker.log_message.connect(lambda m, c: messages.append(m))
        assert worker._build_runtime() is None
        assert messages == ["Error_No_Catalog_Profile"]
    finally:
        M.bundled_catalog = original


def test_user_profile_file_keeps_version_1_and_the_copy_marker():
    """REQ-13/REQ-16: 利用者プロファイルの形式（version 1）は変えない。"""
    profile = CFG.resolve_model_profile(A.Vlm(model_profile_id="gemma-4-31b-it"))
    users = [CFG.profile_to_user_dict(profile, origin=M.CATALOG_COPY_ORIGIN)]
    assert CFG.save_user_profiles(users) is True
    raw = json.loads(CFG.VLM_PROFILES_PATH.read_text(encoding="utf-8"))
    assert raw["version"] == 1
    saved = raw["profiles"][0]
    assert saved["origin"] == M.CATALOG_COPY_ORIGIN
    assert saved["bindings"]["gemini"]["vlm_capable"] is True
    # 再読み込みしても由来印と能力ビットが保持される。
    loaded = CFG.user_profile_objects()[0]
    assert loaded.origin == M.CATALOG_COPY_ORIGIN
    assert loaded.bindings["gemini"].vlm_capable is True


def test_catalog_copy_is_hidden_from_new_choices_and_labelled_when_selected():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from locale_manager import LocaleManager
    from vlm_settings_dialog import VlmSettingsDialog

    copy = {
        "profile_id": "user-copy", "display_name": "My copy",
        "canonical_model_id": "gemma-4-31b-it",
        "origin": M.CATALOG_COPY_ORIGIN,
        "bindings": {"gemini": {"model_id": "gemma-4-31b-it", "vlm_capable": True}},
    }
    CFG.save_user_profiles([copy])
    get_string = LocaleManager("en", Path(__file__).resolve().parents[1] / "lang").get_string
    settings = A.load_settings(A.get_default_config())

    # 未選択なら新規の選択肢に出さない。
    settings.vlm.model_profile_id = "gemma-4-26b-a4b-it"
    dlg = VlmSettingsDialog(settings, get_string)
    try:
        ids = [dlg.profile_combo.itemData(i) for i in range(dlg.profile_combo.count())]
        assert "user-copy" not in ids
    finally:
        dlg.close()

    # 選択中なら表示し、「カタログ外」とグレーで示す。
    settings.vlm.model_profile_id = "user-copy"
    dlg = VlmSettingsDialog(settings, get_string)
    try:
        ids = [dlg.profile_combo.itemData(i) for i in range(dlg.profile_combo.count())]
        assert "user-copy" in ids
        idx = ids.index("user-copy")
        assert "(not in the current catalog)" in dlg.profile_combo.itemText(idx)
        assert dlg.profile_combo.model().item(idx).foreground().color().name() == "#808080"
    finally:
        dlg.close()


def test_deleting_a_catalog_copy_does_not_recreate_it_next_startup(monkeypatch):
    """REQ-16: 複写を利用者が削除したら、REQ-18 の既定解決に戻る（再複写しない）。"""
    from PySide6.QtWidgets import QApplication, QMessageBox
    QApplication.instance() or QApplication([])
    from vlm_settings_dialog import VlmSettingsDialog

    copy = {
        "profile_id": "user-copy", "display_name": "My copy",
        "canonical_model_id": "gemma-4-31b-it",
        "origin": M.CATALOG_COPY_ORIGIN,
        "bindings": {"gemini": {"model_id": "gemma-4-31b-it", "vlm_capable": True}},
    }
    CFG.save_user_profiles([copy])
    settings = A.load_settings(A.get_default_config())
    settings.vlm.model_profile_id = "user-copy"
    settings.vlm.selected_profile_snapshot = CFG.snapshot_profile(
        CFG._profile_from_dict(copy))
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: QMessageBox.StandardButton.Yes)
    dlg = VlmSettingsDialog(settings, lambda sec, key, **kw: key)
    try:
        idx = dlg.profile_combo.findData("user-copy")
        dlg.profile_combo.setCurrentIndex(idx)
        dlg._del_profile()
        assert settings.vlm.selected_profile_snapshot == ""
        assert settings.vlm.model_profile_id != "user-copy"
        assert dlg._profile_selection_changed is False
    finally:
        dlg.close()
    assert not any(d["profile_id"] == "user-copy" for d in CFG.load_user_profiles())
    # 次回起動相当: 保存済み設定を読み直し、その設定で整合処理しても複写し直さない。
    assert A.save_config(settings) is True
    reloaded = A.load_settings(A.load_config())
    assert reloaded.vlm.selected_profile_snapshot == ""
    CFG.reconcile_catalog_selection(reloaded.vlm)
    assert not any(d["profile_id"] == "user-copy" for d in CFG.load_user_profiles())


def test_adoption_does_not_overwrite_the_previous_good_copy_with_a_broken_cache():
    U.CACHE_PATH.write_text("{broken", encoding="utf-8")
    _write(U.PREVIOUS_PATH, _catalog_dict(_profile("good-previous"), version="2027.6.1"))
    settings = _settings()
    result = U.fetch_and_adopt(
        settings,
        http_get=lambda *a, **k: _Response(200, _payload(version="2027.7.1")))
    assert result.status == U.STATUS_ADOPTED
    # 壊れていた現行キャッシュは previous へ移さない（正常な前回分を守る）。
    previous, _ = M.read_catalog_file(U.PREVIOUS_PATH, app_version=constants.APP_VERSION)
    assert previous.catalog_version == "2027.6.1"


def test_saving_a_selection_updates_the_snapshot_for_a_later_adoption():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from vlm_settings_dialog import VlmSettingsDialog

    settings = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(settings, lambda sec, key, **kw: key)
    try:
        idx = dlg.profile_combo.findData("claude-opus-4-5")
        dlg.profile_combo.setCurrentIndex(idx)
        dlg._on_save()
        assert dlg._dialog_saved is True
    finally:
        dlg.close()
    assert settings.vlm.model_profile_id == "claude-opus-4-5"
    snapshot = CFG._parse_snapshot(settings.vlm.selected_profile_snapshot)
    assert snapshot is not None and snapshot.profile_id == "claude-opus-4-5"

    # その直後にカタログが消えても、保存済みの控えから複写できる。
    remote, _ = M.catalog_from_mapping(_catalog_dict(
        _profile("some-other-profile"),
    ), app_version=constants.APP_VERSION)
    original = M.bundled_catalog
    M.bundled_catalog = lambda: remote
    M.set_remote_catalog_layer(None)
    try:
        assert CFG.ensure_catalog_copy(settings.vlm) == "claude-opus-4-5"
    finally:
        M.bundled_catalog = original


def test_snapshot_preserves_binding_order_for_restore():
    profile = M.VlmModelProfile(
        profile_id="order-test", display_name="Order",
        canonical_model_id="order-test",
        bindings={
            "nvidia": M.ModelBinding("nvidia", "vendor/order", vlm_capable=True),
            "groq": M.ModelBinding("groq", "vendor/order", vlm_capable=True),
        })
    restored = CFG._parse_snapshot(CFG.snapshot_profile(profile))
    assert list(restored.bindings) == ["nvidia", "groq"]


def test_min_app_version_that_is_not_a_string_is_rejected():
    raw = _catalog_dict(_profile("p"))
    raw["min_app_version"] = 3
    catalog, reason = M.catalog_from_mapping(raw, app_version=constants.APP_VERSION)
    assert catalog is None and "min_app_version" in reason


@pytest.mark.parametrize("version", ["2026.1_0", "2026.1.0-beta", "２０２６.1.1"])
def test_catalog_version_components_must_be_digits(version):
    raw = _catalog_dict(_profile("p"), version=version)
    catalog, reason = M.catalog_from_mapping(raw, app_version=constants.APP_VERSION)
    assert catalog is None and "catalog_version" in reason


def test_oversized_response_is_rejected():
    settings = _settings()
    huge = b"x" * (U.MAX_CATALOG_BYTES + 1)
    result = U.fetch_and_adopt(settings, http_get=lambda *a, **k: _Response(200, huge))
    assert result.status == U.STATUS_INVALID
    assert M.remote_catalog_layer() is None


def test_https_redirected_to_http_is_rejected():
    class Redirected(_Response):
        url = "http://mirror.example/catalog.json"

    settings = _settings()
    result = U.fetch_and_adopt(
        settings,
        http_get=lambda *a, **k: Redirected(200, _payload(version="2027.8.1")))
    assert result.status == U.STATUS_NETWORK_ERROR
    assert M.remote_catalog_layer() is None


def test_manual_check_can_use_an_unsaved_url_override():
    settings = _settings(catalog_url="")
    seen = {}

    def fake_get(url, *, headers, timeout):
        seen["url"] = url
        return _Response(200, _payload(version="2027.9.1"))

    result = U.fetch_and_adopt(
        settings, http_get=fake_get,
        url="https://unsaved.example/catalog.json")
    assert result.status == U.STATUS_ADOPTED
    assert seen["url"] == "https://unsaved.example/catalog.json"
    # URL 自体は設定へ書き戻さない（永続化は保存操作のみ）。
    assert settings.catalog_url == ""


def test_known_vision_ids_ignore_unconfirmed_shipped_bindings():
    remote, _ = M.catalog_from_mapping(_catalog_dict(
        _profile("gemma-4-26b-a4b-it", capable=False,
                 bindings={"gemini": {"model_id": "unconfirmed-model-id",
                                       "vlm_capable": False}}),
    ), app_version=constants.APP_VERSION)
    M.set_remote_catalog_layer(remote)
    assert "unconfirmed-model-id" not in M._known_vision_model_ids("gemini")


def test_adoption_keeps_a_newer_previous_generation():
    U.CACHE_PATH.write_text(
        json.dumps(_catalog_dict(_profile("old-current"), version="2027.1.1")),
        encoding="utf-8")
    _write(U.PREVIOUS_PATH, _catalog_dict(_profile("newer-previous"), version="2027.5.1"))
    settings = _settings()
    result = U.fetch_and_adopt(
        settings,
        http_get=lambda *a, **k: _Response(200, _payload(version="2027.6.1")))
    assert result.status == U.STATUS_ADOPTED
    previous, _ = M.read_catalog_file(U.PREVIOUS_PATH, app_version=constants.APP_VERSION)
    assert previous.catalog_version == "2027.5.1"


def test_refetching_a_provider_replaces_its_draft_candidates():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    import vlm_settings_dialog as D
    from vlm_model_list import ModelCatalogEntry

    settings = A.load_settings(A.get_default_config())
    dlg = D.VlmSettingsDialog(settings, lambda sec, key, **kw: key)
    try:
        dlg._on_model_list("builtin-gemini", [
            ModelCatalogEntry("gemini-9.9-old", True, True, "test")])
        assert ("gemini", "gemini-9.9-old") in dlg._new_model_ids
        dlg._on_model_list("builtin-gemini", [
            ModelCatalogEntry("gemini-9.9-new", True, True, "test")])
        assert ("gemini", "gemini-9.9-old") not in dlg._new_model_ids
        assert ("gemini", "gemini-9.9-new") in dlg._new_model_ids
    finally:
        dlg.close()


def test_opening_settings_does_not_pin_the_default_profile():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from vlm_settings_dialog import VlmSettingsDialog

    settings = A.load_settings(A.get_default_config())
    assert settings.vlm.model_profile_id == ""
    dlg = VlmSettingsDialog(settings, lambda sec, key, **kw: key)
    try:
        # 表示は既定（カタログ順の先頭）だが、明示選択としては保存しない。
        assert dlg.profile_combo.currentData() == "gemma-4-26b-a4b-it"
        assert settings.vlm.model_profile_id == ""
    finally:
        dlg.close()
    assert settings.vlm.model_profile_id == ""


# --- REQ-7/REQ-9: validators belong to the adopted generation ----------------

def test_previous_catalog_restore_discards_stale_validators_and_refetches():
    U.CACHE_PATH.write_text("{broken", encoding="utf-8")
    _write(U.PREVIOUS_PATH, _catalog_dict(_profile("from-previous"), version="2027.3.1"))
    settings = _settings(
        catalog_etag='"v3"',
        catalog_etag_version="2027.3.1",
        catalog_last_modified="Wed, 01 Jan 2027 00:00:00 GMT",
        catalog_last_success="2027-01-01T00:00:00+00:00",
    )

    U.load_startup_catalog(settings)

    assert M.remote_catalog_layer().catalog_version == "2027.3.1"
    assert settings.catalog_etag == ""
    assert settings.catalog_last_modified == ""
    assert settings.catalog_etag_version == ""
    assert settings.catalog_last_success == ""

    sent = {}

    def fake_get(url, *, headers, timeout):
        sent.update(headers)
        return _Response(200, _payload(version="2027.4.1"),
                         {"ETag": '"v4"', "Last-Modified": "Thu, 02 Jan 2027 00:00:00 GMT"})

    result = U.fetch_and_adopt(settings, http_get=fake_get)
    assert result.status == U.STATUS_ADOPTED
    assert "If-None-Match" not in sent
    assert "If-Modified-Since" not in sent
    assert M.remote_catalog_layer().catalog_version == "2027.4.1"


# --- REQ-4: previous is part of the local baseline only while it is in use ----

def test_previous_generation_is_ignored_when_the_current_cache_is_valid():
    _write(U.CACHE_PATH, _catalog_dict(_profile("current"), version="2027.2.1"))
    _write(U.PREVIOUS_PATH, _catalog_dict(_profile("previous"), version="2027.3.1"))
    settings = _settings()

    result = U.fetch_and_adopt(
        settings, http_get=lambda *a, **k: _Response(200, _payload(version="2027.2.5")))

    # current v2.1 is valid, so previous v3.1 must not make remote v2.5 look old.
    assert result.status == U.STATUS_ADOPTED
    assert M.remote_catalog_layer().catalog_version == "2027.2.5"


# --- REQ-7: TTL applies even without a remote layer --------------------------

def test_should_fetch_uses_ttl_when_only_the_bundled_catalog_exists():
    now = datetime(2027, 1, 2, tzinfo=timezone.utc)
    settings = _settings(catalog_last_success=(now - timedelta(hours=23)).isoformat())
    M.set_remote_catalog_layer(None)
    assert U.should_fetch(settings, now=now) is False
    settings.catalog_last_success = (now - timedelta(hours=25)).isoformat()
    assert U.should_fetch(settings, now=now) is True

    # 起動処理がリモート層なしで last_success を消してしまうと、TTL 内でも
    # 毎回取得してしまう。キャッシュが無いだけなら保持する。
    settings.catalog_last_success = (now - timedelta(hours=23)).isoformat()
    U.load_startup_catalog(settings)
    assert settings.catalog_last_success
    assert U.should_fetch(settings, now=now) is False


# --- REQ-6/REQ-7: total deadline and streaming size limit --------------------

class _StreamingResponse:
    def __init__(self, chunks):
        self._chunks = chunks
        self.status_code = 200
        self.headers = {}

    def iter_content(self, chunk_size=65536):
        yield from self._chunks


def test_streaming_body_stops_at_the_deadline():
    deadline = time.monotonic() - 1
    with pytest.raises(U._FetchAborted) as exc:
        U._read_limited_body(_StreamingResponse([b"x"]), deadline=deadline)
    assert exc.value.status == U.STATUS_NETWORK_ERROR


def test_streaming_body_respects_the_size_limit():
    too_large = _StreamingResponse([b"x" * (U.MAX_CATALOG_BYTES // 2 + 1),
                                    b"y" * (U.MAX_CATALOG_BYTES // 2 + 1)])
    settings = _settings()
    result = U.fetch_and_adopt(settings, http_get=lambda *a, **k: too_large)
    assert result.status == U.STATUS_INVALID
    assert not U.CACHE_PATH.exists()


def test_fetch_stops_without_writing_when_cancelled():
    settings = _settings()
    calls = []

    def fake_get(url, *, headers, timeout):
        calls.append(1)
        return _Response(200, _payload(version="2027.9.1"))

    result = U.fetch_and_adopt(settings, http_get=fake_get,
                               should_stop=lambda: True)
    assert result.status == U.STATUS_SKIPPED
    assert calls == []
    assert not U.CACHE_PATH.exists()


# --- REQ-7: validators survive a settings round trip -------------------------

def test_304_validators_survive_a_config_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "CONFIG_PATH", tmp_path / "config.ini")
    settings = A.load_settings(A.get_default_config())
    settings.vlm.catalog_etag = '"abc"'
    settings.vlm.catalog_etag_version = "2026.12.1"
    settings.vlm.catalog_last_modified = "Wed, 01 Jan 2027 00:00:00 GMT"
    assert A.save_config(settings) is True

    reloaded = A.load_settings(A.load_config())
    assert reloaded.vlm.catalog_etag == '"abc"'
    assert reloaded.vlm.catalog_etag_version == "2026.12.1"
    assert reloaded.vlm.catalog_last_modified.startswith("Wed,")

    M.set_remote_catalog_layer(M.VlmCatalog(catalog_version="2026.12.1"))
    _write(U.CACHE_PATH, _catalog_dict(_profile("cached"), version="2026.12.1"))
    sent = {}

    def fake_get(url, *, headers, timeout):
        sent.update(headers)
        return _Response(304)

    result = U.fetch_and_adopt(reloaded.vlm, http_get=fake_get)
    assert result.status == U.STATUS_UNCHANGED
    assert sent["If-None-Match"] == '"abc"'
    assert sent["If-Modified-Since"].startswith("Wed,")


# --- REQ-16: profile write serialization and saved selection -----------------

def _snapshot_for(profile_id: str) -> str:
    profile = M.VlmModelProfile(
        profile_id=profile_id, display_name=profile_id,
        canonical_model_id=profile_id, base_model=profile_id,
        bindings={"gemini": M.ModelBinding("gemini", profile_id, True)},
    )
    return CFG.snapshot_profile(profile)


def test_snapshot_resolves_an_explicit_selection_when_the_copy_cannot_be_saved(
        monkeypatch):
    settings = _settings(model_profile_id="gone-profile")
    settings.selected_profile_snapshot = _snapshot_for("gone-profile")
    monkeypatch.setattr(CFG, "save_user_profiles", lambda profiles: False)

    assert CFG.ensure_catalog_copy(settings) is None
    resolved = CFG.resolve_model_profile(settings)
    assert resolved is not None and resolved.profile_id == "gone-profile"
    assert resolved.profile_id != "gemma-4-26b-a4b-it"


def test_adoption_reconciles_the_saved_selection_not_a_dialog_preview():
    settings = _settings(model_profile_id="saved-profile")
    settings.selected_profile_snapshot = _snapshot_for("saved-profile")
    settings.model_profile_id = "preview-profile"  # dialog preview

    # The catalog excludes saved-profile, so adoption must copy it from the snapshot.
    payload = _payload(version="2027.8.1")
    raw = json.loads(payload)
    raw["profiles"] = [_profile("preview-profile")]
    payload = json.dumps(raw).encode("utf-8")
    result = U.fetch_and_adopt(
        settings,
        http_get=lambda *a, **k: _Response(200, payload),
        selection_id="saved-profile",
    )
    assert result.status == U.STATUS_ADOPTED
    ids = [d.get("profile_id") for d in CFG.load_user_profiles()]
    assert "saved-profile" in ids
    snapshot = CFG._parse_snapshot(settings.selected_profile_snapshot)
    assert snapshot is not None and snapshot.profile_id == "saved-profile"


def test_profile_transaction_serializes_read_modify_write():
    import threading

    CFG.save_user_profiles([])
    entered = threading.Event()
    release = threading.Event()
    second_done = threading.Event()
    errors = []

    def writer_first():
        try:
            with CFG.user_profiles_transaction():
                users = CFG.load_user_profiles()
                users.append({"profile_id": "first", "bindings": {
                    "gemini": {"model_id": "first", "vlm_capable": True}}})
                entered.set()
                release.wait(2)
                assert CFG.save_user_profiles(users)
        except Exception as exc:  # pragma: no cover - surfaced via errors
            errors.append(exc)

    def writer_second():
        try:
            with CFG.user_profiles_transaction():
                users = CFG.load_user_profiles()
                users.append({"profile_id": "second", "bindings": {
                    "gemini": {"model_id": "second", "vlm_capable": True}}})
                assert CFG.save_user_profiles(users)
        except Exception as exc:  # pragma: no cover - surfaced via errors
            errors.append(exc)
        finally:
            second_done.set()

    first = threading.Thread(target=writer_first)
    first.start()
    assert entered.wait(2)
    second = threading.Thread(target=writer_second)
    second.start()
    # The second writer must wait for the first transaction, not overwrite its view.
    assert not second_done.wait(0.1)
    release.set()
    first.join(3)
    second.join(3)

    assert not errors
    assert {d["profile_id"] for d in CFG.load_user_profiles()} == {"first", "second"}


# --- REQ-16: dialog save semantics -------------------------------------------

def test_saving_with_an_empty_selection_does_not_pin_the_displayed_default():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from vlm_settings_dialog import VlmSettingsDialog

    settings = A.load_settings(A.get_default_config())
    assert settings.vlm.model_profile_id == ""
    dlg = VlmSettingsDialog(settings, lambda sec, key, **kw: key)
    try:
        dlg._on_save()
        assert dlg._dialog_saved is True
    finally:
        dlg.close()
    assert settings.vlm.model_profile_id == ""


def test_catalog_copy_keeps_a_changed_unconfirmed_binding_unconfirmed():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from vlm_profile_editor import ProfileEditorDialog

    src = {"profile_id": "user-copy", "display_name": "Copy",
           "canonical_model_id": "gemma-4-26b-a4b-it",
           "origin": M.CATALOG_COPY_ORIGIN,
           "bindings": {"gemini": {"model_id": "gemma-4-26b-a4b-it",
                                    "vlm_capable": False}}}
    dlg = ProfileEditorDialog(lambda sec, key, **kw: key, src)
    try:
        dlg._rows["gemini"]["mid"].setCurrentText("gemma-4-31b-it")
        dlg._on_save()
        result = dlg.result_profile()
    finally:
        dlg.close()
    assert result is not None
    assert result["bindings"]["gemini"]["model_id"] == "gemma-4-31b-it"
    assert result["bindings"]["gemini"]["vlm_capable"] is False


def test_catalog_copy_without_a_capability_key_stays_unconfirmed():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from vlm_profile_editor import ProfileEditorDialog

    src = {"profile_id": "user-copy", "display_name": "Copy",
           "canonical_model_id": "gemma-4-26b-a4b-it",
           "origin": M.CATALOG_COPY_ORIGIN,
           "bindings": {"gemini": {"model_id": "gemma-4-26b-a4b-it"}}}
    dlg = ProfileEditorDialog(lambda sec, key, **kw: key, src)
    try:
        dlg._on_save()
        result = dlg.result_profile()
    finally:
        dlg.close()
    assert result is not None
    assert result["bindings"]["gemini"]["vlm_capable"] is False


def test_catalog_copy_with_a_confirmed_binding_can_promote_a_changed_row():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from vlm_profile_editor import ProfileEditorDialog

    src = {"profile_id": "user-copy", "display_name": "Copy",
           "canonical_model_id": "gemma-4-26b-a4b-it",
           "origin": M.CATALOG_COPY_ORIGIN,
           "bindings": {"gemini": {"model_id": "gemma-4-26b-a4b-it",
                                    "vlm_capable": True}}}
    dlg = ProfileEditorDialog(lambda sec, key, **kw: key, src)
    try:
        dlg._rows["gemini"]["mid"].setCurrentText("gemma-4-31b-it")
        dlg._on_save()
        result = dlg.result_profile()
    finally:
        dlg.close()
    assert result is not None
    assert result["bindings"]["gemini"]["model_id"] == "gemma-4-31b-it"
    assert result["bindings"]["gemini"]["vlm_capable"] is True


# --- REQ-19: catalog-listed unconfirmed IDs are not "new" --------------------

def test_unconfirmed_catalog_binding_is_not_reported_as_a_new_model():
    remote, _ = M.catalog_from_mapping(_catalog_dict(
        _profile("unconfirmed", model_id="gemini-unconfirmed-9.9", capable=False)),
        app_version=constants.APP_VERSION)
    M.set_remote_catalog_layer(remote)
    assert M.new_vlm_model_ids("gemini", ["gemini-unconfirmed-9.9"]) == []
    # REQ-23's validation allowlist still deliberately excludes it.
    assert "gemini-unconfirmed-9.9" not in M._known_vision_model_ids("gemini")


def test_startup_auto_fetch_wiring_respects_the_auto_update_switch(monkeypatch):
    from types import SimpleNamespace
    import main_window

    settings = A.load_settings(A.get_default_config())
    settings.vlm.catalog_auto_update = False
    window = SimpleNamespace(_catalog_thread=None, settings=settings)
    checked = []
    monkeypatch.setattr(U, "auto_fetch_allowed", lambda: True)
    original_should_fetch = U.should_fetch
    monkeypatch.setattr(U, "should_fetch",
                        lambda s: checked.append(1) or original_should_fetch(s))

    main_window.MainWindow._maybe_fetch_vlm_catalog(window)

    assert checked == [1]
    assert window._catalog_thread is None


def test_older_catalog_is_not_adopted_over_the_current_remote_layer():
    current, _ = M.catalog_from_mapping(
        _catalog_dict(_profile("current"), version="2027.5.1"),
        app_version=constants.APP_VERSION)
    M.set_remote_catalog_layer(current)
    _write(U.CACHE_PATH, _catalog_dict(_profile("current"), version="2027.5.1"))

    result = U.fetch_and_adopt(
        _settings(), http_get=lambda *a, **k: _Response(
            200, _payload(version="2027.4.1")))

    assert result.status == U.STATUS_NOT_NEWER
    assert M.remote_catalog_layer().catalog_version == "2027.5.1"


def test_fetch_returns_skipped_when_cancelled_after_the_response():
    settings = _settings()
    stopped = {"value": False}

    def fake_get(url, *, headers, timeout):
        stopped["value"] = True
        return _Response(200, _payload(version="2027.9.1"))

    result = U.fetch_and_adopt(settings, http_get=fake_get,
                               should_stop=lambda: stopped["value"])
    assert result.status == U.STATUS_SKIPPED
    assert not U.CACHE_PATH.exists()


# --- REQ-7/REQ-9: validator generation, 304 guard and disk cache checks -------

def test_validators_are_not_sent_for_a_different_generation():
    M.set_remote_catalog_layer(M.VlmCatalog(catalog_version="2026.12.1"))
    _write(U.CACHE_PATH, _catalog_dict(_profile("cached"), version="2026.12.1"))
    settings = _settings(catalog_etag='"old"', catalog_etag_version="2027.1.1",
                         catalog_last_modified="Wed, 01 Jan 2027 00:00:00 GMT")
    sent = {}

    def fake_get(url, *, headers, timeout):
        sent.update(headers)
        return _Response(200, _payload(version="2027.2.1"))

    assert U.fetch_and_adopt(settings, http_get=fake_get).status == U.STATUS_ADOPTED
    assert "If-None-Match" not in sent
    assert "If-Modified-Since" not in sent


def test_304_without_validators_is_not_treated_as_success():
    settings = _settings(catalog_last_success="old")
    result = U.fetch_and_adopt(
        settings, http_get=lambda *a, **k: _Response(304))
    assert result.status == U.STATUS_NETWORK_ERROR
    assert settings.catalog_last_success == "old"


def test_corrupt_cache_after_startup_does_not_send_validators():
    M.set_remote_catalog_layer(M.VlmCatalog(catalog_version="2026.12.1"))
    _write(U.CACHE_PATH, _catalog_dict(_profile("cached"), version="2026.12.1"))
    settings = _settings(catalog_etag='"old"', catalog_etag_version="2026.12.1",
                         catalog_last_modified="Wed, 01 Jan 2027 00:00:00 GMT")
    U.CACHE_PATH.write_text("{broken", encoding="utf-8")
    sent = {}

    def fake_get(url, *, headers, timeout):
        sent.update(headers)
        return _Response(200, _payload(version="2027.2.1"))

    assert U.fetch_and_adopt(settings, http_get=fake_get).status == U.STATUS_ADOPTED
    assert "If-None-Match" not in sent


def test_not_newer_without_headers_keeps_the_existing_validators():
    M.set_remote_catalog_layer(M.VlmCatalog(catalog_version="2026.12.1"))
    _write(U.CACHE_PATH, _catalog_dict(_profile("cached"), version="2026.12.1"))
    settings = _settings(catalog_etag='"old"',
                         catalog_etag_version="2026.12.1",
                         catalog_last_modified="Wed, 01 Jan 2027 00:00:00 GMT")

    result = U.fetch_and_adopt(
        settings,
        http_get=lambda *a, **k: _Response(
            200, json.dumps(_catalog_dict(_profile("cached"),
                                          version="2026.12.1")).encode("utf-8")),
    )
    assert result.status == U.STATUS_NOT_NEWER
    assert settings.catalog_etag == '"old"'
    assert settings.catalog_last_modified.startswith("Wed,")


def test_same_version_with_headers_refreshes_the_validators():
    M.set_remote_catalog_layer(M.VlmCatalog(catalog_version="2026.12.1"))
    _write(U.CACHE_PATH, _catalog_dict(_profile("cached"), version="2026.12.1"))
    settings = _settings(catalog_etag='"old"',
                         catalog_etag_version="2026.12.1",
                         catalog_last_modified="Wed, 01 Jan 2027 00:00:00 GMT")

    result = U.fetch_and_adopt(
        settings,
        http_get=lambda *a, **k: _Response(
            200, json.dumps(_catalog_dict(_profile("cached"),
                                          version="2026.12.1")).encode("utf-8"),
            {"ETag": '"new"', "Last-Modified": "Thu, 02 Jan 2027 00:00:00 GMT"}),
    )
    assert result.status == U.STATUS_NOT_NEWER
    assert settings.catalog_etag == '"new"'
    assert settings.catalog_last_modified.startswith("Thu,")


# --- REQ-7/REQ-9: generation mismatch while restoring a cache ----------------

def test_cache_restore_with_a_different_validator_generation_clears_it():
    _write(U.CACHE_PATH, _catalog_dict(_profile("cache"), version="2027.2.1"))
    settings = _settings(catalog_etag='"v3"', catalog_etag_version="2027.3.1",
                         catalog_last_modified="Wed, 01 Jan 2027 00:00:00 GMT",
                         catalog_last_success="2027-01-01T00:00:00+00:00")

    changed = U.load_startup_catalog(settings)

    assert changed is True
    assert M.remote_catalog_layer().catalog_version == "2027.2.1"
    assert settings.catalog_etag == ""
    assert settings.catalog_etag_version == ""
    assert settings.catalog_last_success == ""


# --- REQ-6/REQ-7: total deadline through the real fetch path -----------------

class _SlowStream:
    def __init__(self):
        self.status_code = 200
        self.headers = {}

    def iter_content(self, chunk_size=65536):
        for _ in range(10):
            time.sleep(0.02)
            yield b"x"


def test_fetch_enforces_the_total_deadline_against_a_slow_stream(monkeypatch):
    monkeypatch.setattr(U, "CATALOG_TOTAL_DEADLINE_S", 0.01)
    result = U.fetch_and_adopt(
        _settings(), http_get=lambda *a, **k: _SlowStream())
    assert result.status == U.STATUS_NETWORK_ERROR
    assert "deadline" in result.detail


# --- REQ-16: snapshot fields and production transactions ---------------------

def test_snapshot_keeps_status_and_successor_fields():
    profile = M.VlmModelProfile(
        profile_id="old-model", display_name="Old", canonical_model_id="old-model",
        base_model="old-model", status="deprecated", successor_profile_id="new-model",
        bindings={"gemini": M.ModelBinding("gemini", "old-model", True)},
    )
    restored = CFG._parse_snapshot(CFG.snapshot_profile(profile))
    assert restored is not None
    assert restored.status == "deprecated"
    assert restored.successor_profile_id == "new-model"


def test_profile_production_paths_use_the_profile_transaction(monkeypatch):
    from contextlib import contextmanager

    entered = []
    @contextmanager
    def fake_transaction():
        entered.append(1)
        yield

    monkeypatch.setattr(CFG, "user_profiles_transaction", fake_transaction)
    CFG.expire_catalog_copies()
    settings = _settings(model_profile_id="gone")
    settings.selected_profile_snapshot = _snapshot_for("gone")
    CFG.ensure_catalog_copy(settings)
    assert entered


# --- REQ-16: dialog/display consistency and close-time cancellation ----------

def test_dialog_shows_a_snapshot_resolved_profile():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from vlm_settings_dialog import VlmSettingsDialog

    settings = A.load_settings(A.get_default_config())
    settings.vlm.model_profile_id = "gone-profile"
    settings.vlm.selected_profile_snapshot = _snapshot_for("gone-profile")
    dlg = VlmSettingsDialog(settings, lambda sec, key, **kw: key)
    try:
        ids = [dlg.profile_combo.itemData(i) for i in range(dlg.profile_combo.count())]
        assert "gone-profile" in ids
        assert dlg.profile_combo.currentData() == "gone-profile"
    finally:
        dlg.close()


def test_dialog_close_stops_and_detaches_the_catalog_worker(monkeypatch):
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    import worker_host
    from vlm_settings_dialog import VlmSettingsDialog

    class Signal:
        def disconnect(self):
            pass
    class Thread:
        def __init__(self):
            self.running = True
            self.quit_called = False
            self.parent = "dialog"
        def isRunning(self):
            return self.running
        def quit(self):
            self.quit_called = True
        def setParent(self, parent):
            self.parent = parent
    class Worker:
        def __init__(self):
            self.finished = Signal()
            self.stopped = False
        def stop(self):
            self.stopped = True

    settings = A.load_settings(A.get_default_config())
    dialog = VlmSettingsDialog(settings, lambda sec, key, **kw: key)
    thread, worker = Thread(), Worker()
    detached = []
    monkeypatch.setattr(worker_host, "detach_running_thread",
                        lambda t, w: detached.append((t, w)))
    dialog._catalog_thread = thread
    dialog._catalog_worker = worker
    try:
        dialog.reject()
        assert worker.stopped and thread.quit_called
        assert dialog._catalog_thread is None
        assert detached == [(thread, worker)]
    finally:
        dialog.setEnabled(True)
        dialog._catalog_thread = None
        dialog._catalog_worker = None
        dialog.close()


def test_startup_fetch_passes_the_saved_selection(monkeypatch):
    from types import SimpleNamespace
    import main_window

    class Signal:
        def connect(self, slot):
            pass
    class Thread:
        def __init__(self):
            self.started = Signal()
            self.finished = Signal()
            self.started_flag = False
        def start(self):
            self.started_flag = True
        def quit(self):
            pass
        def isRunning(self):
            return self.started_flag
        def deleteLater(self):
            pass
    class Worker:
        def __init__(self, settings, url="", selection_id=None):
            self.finished = Signal()
            self.selection_id = selection_id
        def moveToThread(self, thread):
            pass
        def run(self):
            pass
        def deleteLater(self):
            pass

    settings = A.load_settings(A.get_default_config())
    settings.vlm.model_profile_id = "saved-profile"
    monkeypatch.setattr(main_window, "QThread", Thread)
    monkeypatch.setattr(main_window, "VlmCatalogUpdateWorker", Worker)
    monkeypatch.setattr(U, "auto_fetch_allowed", lambda: True)
    monkeypatch.setattr(U, "should_fetch", lambda s: True)
    window = SimpleNamespace(
        _catalog_thread=None, settings=settings,
        _on_vlm_catalog_finished=lambda result: None,
        _on_vlm_catalog_cleanup=lambda: None,
    )

    main_window.MainWindow._maybe_fetch_vlm_catalog(window)

    assert isinstance(window._catalog_thread, Thread)
    assert window._catalog_thread.started_flag
    assert window._catalog_worker.selection_id == "saved-profile"


def test_content_length_above_limit_is_rejected_before_reading():
    class Huge:
        status_code = 200
        headers = {"Content-Length": str(U.MAX_CATALOG_BYTES + 1)}
        def iter_content(self, chunk_size=65536):
            raise AssertionError("body must not be read after a too-large Content-Length")
    result = U.fetch_and_adopt(_settings(), http_get=lambda *a, **k: Huge())
    assert result.status == U.STATUS_INVALID


def test_restoring_unsaved_settings_keeps_the_validator_generation():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from vlm_settings_dialog import VlmSettingsDialog

    settings = A.load_settings(A.get_default_config())
    settings.vlm.catalog_etag = "new"
    settings.vlm.catalog_etag_version = "2027.9.1"
    dlg = VlmSettingsDialog(settings, lambda sec, key, **kw: key)
    try:
        dlg._vlm_before_dialog.catalog_etag = "old"
        dlg._vlm_before_dialog.catalog_etag_version = "2026.12.1"
        dlg._immediate_settings_saved = True
        dlg._restore_unsaved_vlm()
        assert settings.vlm.catalog_etag == "new"
        assert settings.vlm.catalog_etag_version == "2027.9.1"
    finally:
        dlg._immediate_settings_saved = False
        dlg.close()


def test_catalog_worker_stop_closes_its_http_session():
    from PySide6.QtCore import QCoreApplication
    QCoreApplication.instance() or QCoreApplication([])
    from workers import VlmCatalogUpdateWorker

    class Session:
        def __init__(self):
            self.closed = False
        def close(self):
            self.closed = True

    worker = VlmCatalogUpdateWorker(_settings())
    session = Session()
    worker._http_session = session
    worker.stop()
    assert session.closed
