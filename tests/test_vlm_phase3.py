"""VLM Phase 3+ tests: worker existing-file handling, exhaustion break, dialogs.

Offline only. Run:  rtk pytest tests/test_vlm_phase3.py -q
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

# config.ini / vlm_connections.json / vlm_profiles.json の隔離は tests/conftest.py が
# 全テストに autouse fixture で与える（REQ-1.1）。ここで import 時にモジュール定数を
# 書き換えると、その値が pytest セッション全体へ漏れて順序依存の温床になる。

from PIL import Image
from PySide6.QtWidgets import QApplication

# QApplication (not QCoreApplication) so the settings-dialog test can build widgets
# in the same process as the worker tests.
_APP = QApplication.instance() or QApplication([])

import vlm_config
import vlm_models as M
import vlm_profiles
import vlm_secrets
import vlm_transport as T
from vlm_transport import RawHttpResponse


def _ok_body(text):
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2}}


def _setup(tmpdir, existing_mode, placement, monkeypatch, existing_txt=None):

    import app_settings as A
    s = A.load_settings(A.get_default_config())
    s.paths.input_dir = str(tmpdir)
    s.vlm.enabled = True
    # Several tests using this fixture rely on gemini failing to parse the
    # OpenAI-shaped mock body below (gemini's real protocol expects a different
    # JSON shape) and falling over to openrouter, which does parse it - so this
    # fixture needs multiple candidates regardless of the shipped
    # DEFAULT_VLM_CONNECTION_ORDER (now just "gemini").
    s.vlm.connection_order = "gemini,openrouter,cloudflare"
    # このフィクスチャは「gemini が失敗して openrouter へ切り替わる」経路を使う。
    # 切替は既定オフになったので、従来の意図を保つためここで有効化する（REQ-23）。
    s.vlm.provider_fallback = True
    s.behavior.existing_file_mode = existing_mode
    s.caption.placement = placement
    for i in range(2):
        Image.new("RGB", (8, 8)).save(tmpdir / f"i{i}.png")
    if existing_txt is not None:
        (tmpdir / "i0.txt").write_text(existing_txt, encoding="utf-8")

    test_profile = M.VlmModelProfile(
        "test-gemma", "Gemma test", "gemma-4-26b-a4b-it",
        bindings={
            "gemini": M.ModelBinding("gemini", "gemma-4-26b-a4b-it", True),
            "openrouter": M.ModelBinding("openrouter", "google/gemma-4-26b-a4b-it:free", True),
            "cloudflare": M.ModelBinding("cloudflare", "@cf/google/gemma-4-26b-a4b-it", True),
        })
    monkeypatch.setattr(
        vlm_config, "selected_route_profile", lambda v: test_profile)
    monkeypatch.setattr(vlm_secrets, "get_secret", lambda ref: "FAKEKEY")
    return s


def _run(worker):
    logs = []
    worker.log_message.connect(lambda m, c: logs.append((m, c)))
    worker.run_captioning()
    return logs


def test_append_mode_default_placement_coerced(monkeypatch):
    """existing_file_mode=APPEND but placement stays default OVERWRITE -> must append, not overwrite."""
    app = _APP
    d = Path(tempfile.mkdtemp())
    s = _setup(d, "APPEND", "OVERWRITE", monkeypatch, existing_txt="1girl, solo")
    old = T.execute_http
    T.execute_http = lambda req, **kw: RawHttpResponse(200, {}, _ok_body("a natural language description"), "")
    try:
        from vlm_worker import VlmCaptionWorker
        _run(VlmCaptionWorker(s, get_string=lambda *a, **k: (a[-1] if a else "")))
    finally:
        T.execute_http = old
    out = (d / "i0.txt").read_text(encoding="utf-8")
    assert out == "1girl, solo\na natural language description", repr(out)
    print("  APPEND mode + default OVERWRITE placement -> coerced to append: OK")


def test_single_test_saves_to_txt(monkeypatch):
    """The single-image test now writes the .txt (same save path as the batch) and
    reports one FileChange for undo."""
    app = _APP
    d = Path(tempfile.mkdtemp())
    s = _setup(d, "OVERWRITE", "OVERWRITE", monkeypatch, existing_txt="old caption")
    old = T.execute_http
    T.execute_http = lambda req, **kw: RawHttpResponse(200, {}, _ok_body("fresh vlm caption"), "")
    try:
        from vlm_worker import VlmCaptionWorker
        w = VlmCaptionWorker(s, get_string=lambda *a, **k: (a[-1] if a else ""),
                             selected_file_path=d / "i0.png", single_test=True)
        changes = []
        w.batch_completed.connect(lambda lst: changes.extend(lst))
        shown = []
        w.single_test_result.connect(lambda cap, c, m: shown.append(cap))
        w.run_captioning()
    finally:
        T.execute_http = old
    assert (d / "i0.txt").read_text(encoding="utf-8") == "fresh vlm caption"
    assert shown == ["fresh vlm caption"]
    assert len(changes) == 1 and changes[0].previous_content == "old caption"
    # gemini's builtin protocol is gemini_generate_content; the mock returns OpenAI-shaped
    # JSON, so gemini fails to parse and the run succeeds via openrouter.
    # the other image is untouched - single test only touches the selected one
    assert not (d / "i1.txt").exists()
    print("  single test writes the selected .txt + one undo FileChange: OK")


def test_single_test_skip_mode_does_not_write(monkeypatch):
    app = _APP
    d = Path(tempfile.mkdtemp())
    s = _setup(d, "SKIP", "OVERWRITE", monkeypatch, existing_txt="keep me")
    old = T.execute_http
    T.execute_http = lambda req, **kw: RawHttpResponse(200, {}, _ok_body("nope"), "")
    try:
        from vlm_worker import VlmCaptionWorker
        w = VlmCaptionWorker(s, get_string=lambda *a, **k: (a[-1] if a else ""),
                             selected_file_path=d / "i0.png", single_test=True)
        changes = []
        w.batch_completed.connect(lambda lst: changes.extend(lst))
        w.run_captioning()
    finally:
        T.execute_http = old
    assert (d / "i0.txt").read_text(encoding="utf-8") == "keep me"
    assert changes == []
    print("  single test respects SKIP mode (no write, no undo entry): OK")


def test_skip_mode_leaves_existing(monkeypatch):
    app = _APP
    d = Path(tempfile.mkdtemp())
    s = _setup(d, "SKIP", "OVERWRITE", monkeypatch, existing_txt="keep me")
    old = T.execute_http
    T.execute_http = lambda req, **kw: RawHttpResponse(200, {}, _ok_body("new"), "")
    try:
        from vlm_worker import VlmCaptionWorker
        logs = _run(VlmCaptionWorker(s, get_string=lambda *a, **k: (a[-1] if a else "")))
    finally:
        T.execute_http = old
    assert (d / "i0.txt").read_text(encoding="utf-8") == "keep me"
    assert (d / "i1.txt").read_text(encoding="utf-8") == "new"
    print("  SKIP mode leaves existing .txt untouched: OK")


def test_all_connections_excluded_logs_exhaustion_once(monkeypatch):
    """Every connection returns 401 -> excluded -> the batch keeps going (each
    remaining image gets a fresh live_candidates() check, in case a temporary
    rate-limit cooldown elsewhere clears later - 2026-09 VLM debugging), but
    the exhaustion message is logged only once, not once per remaining image."""
    app = _APP
    d = Path(tempfile.mkdtemp())
    for i in range(2, 30):
        Image.new("RGB", (8, 8)).save(d / f"i{i}.png")
    s = _setup(d, "OVERWRITE", "OVERWRITE", monkeypatch)
    old = T.execute_http
    T.execute_http = lambda req, **kw: RawHttpResponse(401, {}, {"error": {"message": "bad"}}, "unauthorized")
    try:
        from vlm_worker import VlmCaptionWorker
        worker = VlmCaptionWorker(s, get_string=lambda *a, **k: (a[-1] if a else ""))
        failed_paths = []
        worker.batch_failed.connect(failed_paths.extend)
        logs = _run(worker)
    finally:
        T.execute_http = old
    exhausted = [m for m, c in logs if "All_Connections_Exhausted" in m]
    image_failed = [m for m, c in logs if "Image_Failed" in m]
    assert len(exhausted) == 1, f"exhaustion message must be logged exactly once, got {len(exhausted)}"
    # every image must still end up recorded as failed (not silently dropped) even though
    # the batch keeps looping past the first exhaustion instead of stopping outright.
    # _setup() seeds i0/i1 itself, plus this test's own i2..i29 = 30 images total.
    assert len(failed_paths) == 30, f"all 30 images must be marked failed, got {len(failed_paths)}"
    # first image triggers 3x 401 -> all excluded; subsequent images short-circuit (no per-image error spam)
    assert len(image_failed) <= 1, f"too many per-image error lines: {len(image_failed)}"
    print(f"  all-excluded -> single exhaustion message (image_failed lines: {len(image_failed)}): OK")


def test_external_http_requires_confirmation_before_fetch_or_save(monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    import custom_connection_dialog as CCD
    import vlm_secrets
    from custom_connection_dialog import CustomConnectionDialog
    from vlm_connections import ConnectionKind

    answers = [
        QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.Yes,
        QMessageBox.StandardButton.No,
    ]
    monkeypatch.setattr(CCD.QMessageBox, "warning", lambda *a, **k: answers.pop(0))
    stored = []
    monkeypatch.setattr(
        vlm_secrets, "set_secret",
        lambda ref, value, **kwargs: (stored.append((ref, value)) or True))

    dialog = CustomConnectionDialog(lambda sec, key, **kw: key)
    dialog.name_edit.setText("Explicit external proxy")
    dialog.locality_combo.setCurrentIndex(dialog.locality_combo.findData("external"))
    dialog.base_url_edit.setText("http://example.com/v1")
    dialog.model_edit.setCurrentText("vision-model")
    dialog.auth_type_combo.setCurrentIndex(dialog.auth_type_combo.findData("bearer"))
    dialog.api_key_edit.setText("SECRET")

    # editingFinished invokes model discovery before Save. Declining must happen
    # before even resolving the entered/stored key or creating a worker thread.
    key_lookups = []
    monkeypatch.setattr(
        dialog, "_model_list_key",
        lambda: (key_lookups.append(True) or "SECRET"))
    dialog._fetch_model_list()
    assert dialog._model_thread is None
    assert key_lookups == []
    assert stored == []

    # Save asks through the same gate. Once accepted, the exact URL is remembered.
    dialog._on_save()
    assert dialog.result_connection() is not None
    assert stored and stored[0][1] == "SECRET"
    assert dialog._confirm_external_http(
        "http://example.com/v1", ConnectionKind.CUSTOM_EXTERNAL) is True

    # Images are sensitive even when the endpoint requires no API key.
    no_auth = CustomConnectionDialog(lambda sec, key, **kw: key)
    no_auth.name_edit.setText("Unauthenticated external proxy")
    no_auth.locality_combo.setCurrentIndex(no_auth.locality_combo.findData("external"))
    no_auth.base_url_edit.setText("http://images.example.com/v1")
    no_auth.model_edit.setCurrentText("vision-model")
    assert no_auth.auth_type_combo.currentData() == "none"
    no_auth._on_save()
    assert no_auth.result_connection() is None
    assert answers == []


def test_settings_close_is_deferred_without_waiting_for_diagnostics():
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    class Signal:
        def __init__(self):
            self.disconnected = False

        def disconnect(self):
            self.disconnected = True

    class Worker:
        def __init__(self):
            self.report_ready = Signal()

        def deleteLater(self):
            pass

    class Thread:
        def __init__(self):
            self.running = True
            self.quit_called = False

        def isRunning(self):
            return self.running

        def quit(self):
            self.quit_called = True

        def deleteLater(self):
            pass

    dialog = VlmSettingsDialog(
        A.load_settings(A.get_default_config()), lambda sec, key, **kw: key)
    worker = Worker()
    thread = Thread()
    dialog._diag_worker = worker
    dialog._diag_thread = thread

    dialog.reject()
    assert dialog._pending_done == dialog.DialogCode.Rejected
    assert thread.quit_called and worker.report_ready.disconnected

    thread.running = False
    dialog._diag_cleanup()
    assert dialog._pending_done is None
    assert dialog._diag_thread is None


def test_lightweight_confirmation_does_not_mark_binding_verified():
    """A lightweight API-key check only does a models-list GET - it never sends a
    request to the profile's actual bound model_id, so it cannot prove that model
    works. Registering a key must not silently promote the currently-selected
    profile's binding to VERIFIED on that basis alone (this is exactly the shape
    of bug that hid a broken gemma-4-31b-it -> cloudflare binding: the account's
    key was valid, so the unrelated model binding got marked verified even
    though the model itself did not exist for this account). Only a full
    connection diagnostic that reaches the actual model, or a real successful
    generation, may promote a binding to verified."""
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    settings = A.load_settings(A.get_default_config())
    dialog = VlmSettingsDialog(settings, lambda sec, key, **kw: key)
    try:
        assert not hasattr(dialog, "_on_api_key_binding_confirmed")
        dialog._on_cloudflare_verified("acct123")
        # REQ-24: VERIFIED の永続化導線は撤去された（診断結果からの昇格は無い）。
        assert not hasattr(settings.vlm, "verified_set")
        assert settings.vlm.cloudflare_account_id == "acct123"
    finally:
        dialog.close()
    print("  lightweight/account-id confirmation alone does not mark a binding verified: OK")


def test_routes_show_every_route():
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    s = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        assert set(dlg._visible_route_cids()) == set(dlg._route_order)
        for cid, r in dlg._route_rows.items():
            assert r["name"].isHidden() is False, cid
            assert r["updown"].isHidden() is False, cid
        assert dlg._routes_empty_label.isHidden()
    finally:
        dlg.close()
    print("  every builtin route is shown: OK")


def test_routes_show_all_rows_without_inner_scroll(monkeypatch):
    """A tall viewport shows every row; a short viewport keeps about four rows."""
    from PySide6.QtCore import QRect
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    class _Screen:
        def __init__(self, height):
            self._rect = QRect(0, 0, 1920, height)
        def availableGeometry(self):
            return self._rect

    for height in (4000, 700):
        s = A.load_settings(A.get_default_config())
        dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
        try:
            monkeypatch.setattr(dlg, "screen", lambda h=height: _Screen(h))
            dlg.show()
            QApplication.instance().processEvents()
            dlg._relayout_routes()
            QApplication.instance().processEvents()
            full = dlg._routes_grid.sizeHint().height()
            rows = len(dlg._route_order)
            per_row = full / rows
            if height == 4000:
                from PySide6.QtCore import Qt
                assert dlg._routes_scroll.height() >= full - 20
                assert (dlg._routes_scroll.verticalScrollBarPolicy()
                        == Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            else:
                assert dlg._routes_scroll.height() < full
                assert dlg._routes_scroll.height() >= per_row * 4
                assert dlg._routes_scroll.verticalScrollBar().maximum() > 0
            viewport = dlg._routes_scroll.viewport().height()
            assert viewport > 0
            last = dlg._route_rows[dlg._route_order[-1]]["name"]
            assert last.isHidden() is False
        finally:
            dlg.close()


def test_routes_width_stays_within_the_screen_and_scrolls_horizontally():
    """経路欄の自然幅がダイアログの縮小下限になって画面を超えないこと。

    260922 PR#27 レビュー指摘: _sync_min_width_to_content() が
    setMinimumWidth(minimumSizeHint().width()) としていたため、経路欄が必要とする
    幅（実測で「すべて表示」時 1700px超）がそのまま縮小下限になっていた。__init__ の
    初期クランプは resize() にしか効かず最小幅には勝てないので、狭い画面では
    「画面幅を超えたまま縮小もできず、右端の『診断』列に手が届かない」状態になる。
    画面に収まる分で打ち切り、切り詰めた時だけ横スクロールで到達させる。
    """
    from PySide6.QtCore import Qt

    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    app = QApplication.instance()
    s = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg.show()
        app.processEvents()
        app.processEvents()
        width_cap = dlg._width_cap()
        assert width_cap is not None, "テスト環境に画面が無い"
        natural = dlg._routes_grid.sizeHint().width()
        # 経路欄は画面に収まる幅を超えない。
        assert dlg._routes_scroll.minimumWidth() <= width_cap
        # ダイアログの縮小下限も画面に収まる。
        assert dlg.minimumWidth() <= width_cap
        # 切り詰めたぶんは横スクロールで到達できる（切り詰めていなければ出さない）。
        capped = dlg._routes_scroll.minimumWidth() < natural
        assert dlg._routes_scroll.horizontalScrollBarPolicy() is (
            Qt.ScrollBarPolicy.ScrollBarAlwaysOn if capped
            else Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # 画面より狭い幅を要求したら、少なくとも上限までは縮む
        # （最小幅が自然幅に張り付いて一切縮まない、という退行の再発防止）。
        dlg.resize(dlg.minimumWidth() // 2, dlg.height())
        app.processEvents()
        assert dlg.width() <= width_cap
    finally:
        dlg.close()
    print("  routes area is capped to the screen and scrolls horizontally instead"
          " of pinning the dialog wider than the display: OK")


def test_unchecking_a_route_keeps_it_visible():
    """Rows are never hidden by the enabled checkbox; the checkbox only decides
    whether the route takes part in generation."""
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    s = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        assert "builtin-gemini" in dlg._visible_route_cids()
        dlg._route_rows["builtin-gemini"]["enabled"].setChecked(False)
        assert "builtin-gemini" in dlg._visible_route_cids()
        assert dlg._routes_empty_label.isHidden() is True
    finally:
        dlg.close()
    print("  unchecking a route keeps its row visible: OK")


def test_settings_transaction_rolls_back_both_files(tmp_path, monkeypatch):
    connections_path = tmp_path / "vlm_connections.json"
    config_path = tmp_path / "config.ini"
    connections_path.write_text("old-connections", encoding="utf-8")
    config_path.write_text("old-config", encoding="utf-8")
    monkeypatch.setattr(vlm_config, "VLM_CONNECTIONS_PATH", connections_path)

    def fail_after_partial_config_write():
        config_path.write_text("partial-new-config", encoding="utf-8")
        return False

    assert not vlm_config.save_settings_transaction(
        [{"connection_id": "new"}], config_path=config_path,
        save_config_callback=fail_after_partial_config_write)
    assert connections_path.read_text(encoding="utf-8") == "old-connections"
    assert config_path.read_text(encoding="utf-8") == "old-config"


def test_cancel_repersists_regular_fields_after_immediate_confirmation(tmp_path, monkeypatch):
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    config_path = tmp_path / "config.ini"
    monkeypatch.setattr(A, "CONFIG_PATH", config_path)
    settings = A.load_settings(A.get_default_config())
    dialog = VlmSettingsDialog(settings, lambda sec, key, **kw: key)
    try:
        assert settings.vlm.provider_fallback is False
        settings.vlm.provider_fallback = True  # representative unsaved regular edit
        # _on_cloudflare_verified persists immediately (account id) - a convenient
        # trigger for "an immediate write already happened" independent of the edit above.
        dialog._on_cloudflare_verified("acct123")
        assert A.load_settings(A.load_config()).vlm.provider_fallback is True
        assert A.load_settings(A.load_config()).vlm.cloudflare_account_id == "acct123"

        dialog._restore_unsaved_vlm()
        reloaded = A.load_settings(A.load_config()).vlm
        assert settings.vlm.provider_fallback is False
        assert reloaded.provider_fallback is False
        assert reloaded.cloudflare_account_id == "acct123"
    finally:
        dialog.close()




def test_custom_connection_list_is_bounded_and_scrolls_with_many_items():
    """カスタム接続が増えてもダイアログを横に広げず、リスト内をスクロールできる。"""
    from PySide6.QtWidgets import QAbstractItemView

    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    s = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        assert not hasattr(dlg, "routes_mode_recommended")
        assert not hasattr(dlg, "routes_mode_all")
        assert dlg.custom_select.maximumWidth() <= 420
        for i in range(20):
            dlg.custom_list.addItem(f"custom-{i}")
        dlg.show()
        QApplication.instance().processEvents()
        assert dlg.custom_list.maximumWidth() <= 520
        assert dlg.custom_list.height() <= dlg.custom_list.maximumHeight()
        # マウスホイールで動かせる（1ピクセル単位のスクロール＋縦スクロールバー）。
        assert (dlg.custom_list.verticalScrollMode()
                == QAbstractItemView.ScrollMode.ScrollPerPixel)
        assert dlg.custom_list.verticalScrollBar().maximum() > 0
    finally:
        dlg.close()
    print("  custom connection list stays bounded and scrolls: OK")


def _dialog_provider_order(dlg) -> list[str]:
    return [dlg._route_rows[cid]["conn"].provider_id for cid in dlg._route_order]


def test_route_display_order_uses_category_order_for_new_settings():
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    s = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        assert _dialog_provider_order(dlg) == [
            "gemini", "openai", "anthropic", "xai",
            "openrouter", "vercel",
            "cloudflare", "groq", "nvidia", "huggingface",
        ]
    finally:
        dlg.close()


def test_route_display_order_keeps_enabled_providers_first_for_old_settings():
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    s = A.load_settings(A.get_default_config())
    s.vlm.connection_order = "openrouter,anthropic"
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        order = _dialog_provider_order(dlg)
        assert order[:2] == ["openrouter", "anthropic"]
        assert set(order) == set(dlg._route_rows[cid]["conn"].provider_id
                                for cid in dlg._route_rows)
    finally:
        dlg.close()


def test_route_display_order_persists_reordering_of_disabled_rows(tmp_path, monkeypatch):
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    config_path = tmp_path / "config.ini"
    monkeypatch.setattr(A, "CONFIG_PATH", config_path)
    s = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        # xAI is disabled by default; move it to the top and save.
        dlg._route_order.remove("builtin-xai")
        dlg._route_order.insert(0, "builtin-xai")
        dlg._relayout_routes()
        dlg._on_save()
    finally:
        dlg.close()

    reloaded = A.load_settings(A.load_config())
    saved_order = reloaded.vlm.route_display_order.split(",")
    assert saved_order[0] == "xai"
    assert saved_order[-1] == "huggingface"
    assert len(saved_order) == len(set(saved_order))
    # The enabled set is unchanged; display order is separate.
    assert reloaded.vlm.connection_order == "gemini"
    dlg2 = VlmSettingsDialog(reloaded, lambda sec, key, **kw: key)
    try:
        assert _dialog_provider_order(dlg2) == saved_order
    finally:
        dlg2.close()


def test_custom_prompt_mode_editor_saves_and_survives_cancel(tmp_path, monkeypatch):
    import app_settings as A
    from vlm_config import build_generation_profile
    from vlm_profiles import build_system_prompt, build_user_prompt
    from vlm_settings_dialog import VlmSettingsDialog

    config_path = tmp_path / "config.ini"
    monkeypatch.setattr(A, "CONFIG_PATH", config_path)
    s = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        # Fresh settings only show the three built-in modes; custom presets are
        # added explicitly (no duplicate generic "custom" entry).
        assert dlg.prompt_mode_combo.findData("custom") < 0
        pid = dlg._save_custom_prompt_preset(None, "My prompt", "SYS", "USR")
        assert pid
        assert s.vlm.prompt_mode == "custom"
        assert s.vlm.custom_prompt_id == pid
        assert s.vlm.custom_system_prompt == "SYS"
        assert s.vlm.custom_user_prompt == "USR"
        prompts = __import__("vlm_profiles").parse_custom_prompts(s.vlm.custom_prompts)
        assert len(prompts) == 1 and prompts[0]["id"] == pid
        assert dlg.prompt_mode_combo.findData(f"custom:{pid}") >= 0
        profile = build_generation_profile(s.vlm)
        assert build_system_prompt(profile) == "SYS"
        assert build_user_prompt(profile) == "USR"
        reloaded = A.load_settings(A.load_config())
        assert reloaded.vlm.prompt_mode == "custom"
        assert reloaded.vlm.custom_user_prompt == "USR"
        # The preview dialog saves immediately; Cancel must keep it.
        dlg._restore_unsaved_vlm()
        assert s.vlm.prompt_mode == "custom"
        assert s.vlm.custom_prompt_id == pid
        assert dlg.prompt_mode_combo.currentData() == f"custom:{pid}"
        assert s.vlm.custom_user_prompt == "USR"
    finally:
        dlg.close()


def test_multiple_custom_prompts_can_be_added_selected_and_deleted(tmp_path, monkeypatch):
    import app_settings as A
    import vlm_profiles
    from vlm_settings_dialog import VlmSettingsDialog

    config_path = tmp_path / "config.ini"
    monkeypatch.setattr(A, "CONFIG_PATH", config_path)
    s = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        first = dlg._save_custom_prompt_preset(None, "First", "SYS1", "USER1")
        second = dlg._save_custom_prompt_preset(None, "Second", "SYS2", "USER2")
        assert first and second and first != second
        prompts = vlm_profiles.parse_custom_prompts(s.vlm.custom_prompts)
        assert [p["name"] for p in prompts] == ["First", "Second"]
        # Both presets are selectable in the mode combo.
        assert dlg.prompt_mode_combo.findData(f"custom:{first}") >= 0
        assert dlg.prompt_mode_combo.findData(f"custom:{second}") >= 0
        # Selecting the second preset uses its prompts.
        dlg.prompt_mode_combo.setCurrentIndex(
            dlg.prompt_mode_combo.findData(f"custom:{second}"))
        profile = dlg._current_generation_profile()
        assert profile.custom_system_prompt == "SYS2"
        assert profile.custom_user_prompt == "USER2"
        # Deleting one keeps the other.
        assert dlg._delete_custom_prompt(second) is True
        prompts = vlm_profiles.parse_custom_prompts(s.vlm.custom_prompts)
        assert [p["name"] for p in prompts] == ["First"]
        assert s.vlm.custom_prompt_id == first
        assert s.vlm.custom_system_prompt == "SYS1"
        assert s.vlm.custom_user_prompt == "USER1"
        assert dlg.prompt_mode_combo.currentData() == f"custom:{first}"
        reloaded = A.load_settings(A.load_config())
        assert [p["name"] for p in vlm_profiles.parse_custom_prompts(
            reloaded.vlm.custom_prompts)] == ["First"]
    finally:
        dlg.close()


def test_custom_mode_disables_detail_settings_with_a_hint():
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    s = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        pid = dlg._save_custom_prompt_preset(None, "Mine", "SYS", "USR")
        custom_index = dlg.prompt_mode_combo.findData(f"custom:{pid}")
        assert custom_index >= 0
        dlg.prompt_mode_combo.setCurrentIndex(custom_index)
        assert not dlg.detail_combo.isEnabled()
        assert not dlg.detail_mode_hint.isHidden()
        standard_index = dlg.prompt_mode_combo.findData("standard")
        dlg.prompt_mode_combo.setCurrentIndex(standard_index)
        assert dlg.detail_combo.isEnabled()
        assert dlg.detail_mode_hint.isHidden()
    finally:
        dlg.close()


def test_no_duplicate_custom_prompt_entry_and_legacy_prompt_migration():
    import app_settings as A
    import vlm_profiles
    from vlm_settings_dialog import VlmSettingsDialog

    s = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        # Built-ins only; no generic "custom" entry that duplicated the first preset.
        assert dlg.prompt_mode_combo.count() == len(__import__(
            "vlm_settings_dialog")._PROMPT_MODE_KEYS)
        assert all(not str(dlg.prompt_mode_combo.itemData(i)).startswith("custom")
                   for i in range(dlg.prompt_mode_combo.count()))
        first = dlg._save_custom_prompt_preset(None, "First", "S1", "U1")
        second = dlg._save_custom_prompt_preset(None, "Second", "S2", "U2")
        assert first and second
        custom_entries = [
            dlg.prompt_mode_combo.itemData(i)
            for i in range(dlg.prompt_mode_combo.count())
            if str(dlg.prompt_mode_combo.itemData(i)).startswith("custom")]
        assert custom_entries == [f"custom:{first}", f"custom:{second}"]
    finally:
        dlg.close()

    # Legacy single custom prompt is migrated to one named preset on open.
    legacy = A.load_settings(A.get_default_config())
    legacy.vlm.prompt_mode = "custom"
    legacy.vlm.custom_system_prompt = "LEGACY SYS"
    legacy.vlm.custom_user_prompt = "LEGACY USER"
    legacy.vlm.custom_prompts = ""
    legacy.vlm.custom_prompt_id = ""
    dlg2 = VlmSettingsDialog(legacy, lambda sec, key, **kw: key)
    try:
        prompts = vlm_profiles.parse_custom_prompts(legacy.vlm.custom_prompts)
        assert len(prompts) == 1
        assert prompts[0]["system_prompt"] == "LEGACY SYS"
        assert legacy.vlm.custom_prompt_id == prompts[0]["id"]
        assert dlg2.prompt_mode_combo.findData(
            f"custom:{prompts[0]['id']}") >= 0
    finally:
        dlg2.close()


def test_legacy_migration_survives_save_and_cancel():
    import app_settings as A
    import vlm_profiles
    from vlm_settings_dialog import VlmSettingsDialog

    legacy = A.load_settings(A.get_default_config())
    legacy.vlm.prompt_mode = "custom"
    legacy.vlm.custom_system_prompt = "LEGACY SYS"
    legacy.vlm.custom_user_prompt = "LEGACY USER"
    legacy.vlm.custom_prompts = ""
    legacy.vlm.custom_prompt_id = ""
    dlg = VlmSettingsDialog(legacy, lambda sec, key, **kw: key)
    try:
        prompts = vlm_profiles.parse_custom_prompts(legacy.vlm.custom_prompts)
        assert len(prompts) == 1
        assert prompts[0]["system_prompt"] == "LEGACY SYS"
        saved = dlg._vlm.custom_prompt_id
        dlg._restore_unsaved_vlm()
        assert legacy.vlm.custom_system_prompt == "LEGACY SYS"
        assert legacy.vlm.custom_user_prompt == "LEGACY USER"
        assert saved
    finally:
        dlg.close()


def test_last_custom_prompt_deletion_clears_mode_and_fields(tmp_path, monkeypatch):
    import app_settings as A
    import vlm_profiles
    from vlm_settings_dialog import VlmSettingsDialog

    config_path = tmp_path / "config.ini"
    monkeypatch.setattr(A, "CONFIG_PATH", config_path)
    s = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        pid = dlg._save_custom_prompt_preset(None, "Only", "S", "U")
        assert pid and s.vlm.prompt_mode == "custom"
        assert dlg._delete_custom_prompt(pid) is True
        assert s.vlm.prompt_mode == "standard"
        assert s.vlm.custom_prompt_id == ""
        assert s.vlm.custom_system_prompt == ""
        assert s.vlm.custom_user_prompt == ""
        assert dlg._vlm_before_dialog.prompt_mode == "standard"
        reloaded = A.load_settings(A.load_config())
        assert reloaded.vlm.prompt_mode == "standard"
        assert reloaded.vlm.custom_prompt_id == ""
    finally:
        dlg.close()


def test_deleting_unselected_preset_keeps_standard_mode_and_legacy_text(
        tmp_path, monkeypatch):
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    monkeypatch.setattr(A, "CONFIG_PATH", tmp_path / "config.ini")
    s = A.load_settings(A.get_default_config())
    s.vlm.prompt_mode = "standard"
    s.vlm.custom_prompt_id = ""
    s.vlm.custom_system_prompt = "KEEP SYS"
    s.vlm.custom_user_prompt = "KEEP USER"
    s.vlm.custom_prompts = vlm_profiles.custom_prompts_to_json([
        {"id": "a", "name": "A", "system_prompt": "A SYS", "user_prompt": "A USER"},
        {"id": "b", "name": "B", "system_prompt": "B SYS", "user_prompt": "B USER"},
    ])
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        assert dlg._delete_custom_prompt("b") is True
        assert s.vlm.prompt_mode == "standard"
        assert s.vlm.custom_system_prompt == "KEEP SYS"
        assert s.vlm.custom_user_prompt == "KEEP USER"
        assert s.vlm.custom_prompt_id == ""
    finally:
        dlg.close()


def test_stale_custom_prompt_id_is_not_replaced_by_first_preset(tmp_path, monkeypatch):
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    monkeypatch.setattr(A, "CONFIG_PATH", tmp_path / "config.ini")
    s = A.load_settings(A.get_default_config())
    s.vlm.prompt_mode = "custom"
    s.vlm.custom_prompt_id = "stale"
    s.vlm.custom_system_prompt = ""
    s.vlm.custom_user_prompt = ""
    s.vlm.custom_prompts = vlm_profiles.custom_prompts_to_json([
        {"id": "first", "name": "First", "system_prompt": "S", "user_prompt": "U"},
    ])
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg._on_save()
        reloaded = A.load_settings(A.load_config())
        assert reloaded.vlm.custom_prompt_id != "first"
        assert reloaded.vlm.prompt_mode == "standard"
    finally:
        dlg.close()


def test_legacy_migration_persists_after_save(tmp_path, monkeypatch):
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    monkeypatch.setattr(A, "CONFIG_PATH", tmp_path / "config.ini")
    legacy = A.load_settings(A.get_default_config())
    legacy.vlm.prompt_mode = "custom"
    legacy.vlm.custom_system_prompt = "LEGACY SYS"
    legacy.vlm.custom_user_prompt = "LEGACY USER"
    legacy.vlm.custom_prompts = ""
    legacy.vlm.custom_prompt_id = ""
    dlg = VlmSettingsDialog(legacy, lambda sec, key, **kw: key)
    try:
        dlg._on_save()
    finally:
        dlg.close()
    reloaded = A.load_settings(A.load_config())
    prompts = vlm_profiles.parse_custom_prompts(reloaded.vlm.custom_prompts)
    assert len(prompts) == 1
    assert prompts[0]["system_prompt"] == "LEGACY SYS"
    assert reloaded.vlm.custom_prompt_id == prompts[0]["id"]


def test_legacy_migration_reuses_an_identical_existing_preset():
    import app_settings as A
    import vlm_profiles
    from vlm_settings_dialog import VlmSettingsDialog

    s = A.load_settings(A.get_default_config())
    s.vlm.prompt_mode = "custom"
    s.vlm.custom_prompt_id = ""
    s.vlm.custom_system_prompt = "SAME SYS"
    s.vlm.custom_user_prompt = "SAME USER"
    s.vlm.custom_prompts = vlm_profiles.custom_prompts_to_json([
        {"id": "existing", "name": "Existing",
         "system_prompt": "SAME SYS", "user_prompt": "SAME USER"},
    ])
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        prompts = vlm_profiles.parse_custom_prompts(s.vlm.custom_prompts)
        assert len(prompts) == 1
        assert s.vlm.custom_prompt_id == "existing"
    finally:
        dlg.close()


def test_stale_prompt_id_preview_matches_generation_prompt():
    import app_settings as A
    from vlm_config import build_generation_profile
    from vlm_profiles import build_system_prompt
    from vlm_settings_dialog import VlmSettingsDialog

    s = A.load_settings(A.get_default_config())
    s.vlm.prompt_mode = "custom"
    s.vlm.custom_prompt_id = "stale"
    s.vlm.custom_system_prompt = "STALE SYS"
    s.vlm.custom_user_prompt = "STALE USER"
    s.vlm.custom_prompts = ""
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        preview = dlg._current_generation_profile()
        generated = build_generation_profile(s.vlm)
        assert preview.custom_system_prompt == generated.custom_system_prompt
        assert build_system_prompt(preview) == build_system_prompt(generated)
        assert s.vlm.custom_prompt_id != "stale"
    finally:
        dlg.close()


def test_custom_prompt_save_renames_a_duplicate_name(tmp_path, monkeypatch):
    import app_settings as A
    import vlm_profiles
    from vlm_settings_dialog import VlmSettingsDialog

    monkeypatch.setattr(A, "CONFIG_PATH", tmp_path / "config.ini")
    s = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        first = dlg._save_custom_prompt_preset(None, "Same", "S1", "U1")
        second = dlg._save_custom_prompt_preset(None, "Same", "S2", "U2")
        assert first and second
        names = [p["name"] for p in vlm_profiles.parse_custom_prompts(
            s.vlm.custom_prompts)]
        assert len(names) == len(set(names))
    finally:
        dlg.close()


def test_empty_custom_mode_without_text_falls_back_to_standard():
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    s = A.load_settings(A.get_default_config())
    s.vlm.prompt_mode = "custom"
    s.vlm.custom_prompt_id = ""
    s.vlm.custom_system_prompt = ""
    s.vlm.custom_user_prompt = ""
    s.vlm.custom_prompts = ""
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        assert s.vlm.prompt_mode == "standard"
        assert dlg.prompt_mode_combo.currentData() == "standard"
    finally:
        dlg.close()


def test_old_profile_selection_survives_token_only_save(tmp_path, monkeypatch):
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    monkeypatch.setattr(A, "CONFIG_PATH", tmp_path / "config.ini")
    s = A.load_settings(A.get_default_config())
    s.vlm.model_profile_id = "gemma-4-31b-it"
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg.max_tokens.setValue(2048)
        dlg._on_save()
    finally:
        dlg.close()
    reloaded = A.load_settings(A.load_config())
    assert reloaded.vlm.selected_model_id == "gemma-4-31b-it"
    assert reloaded.vlm.model_profile_id == ""


def test_unresolved_old_profile_selection_is_not_erased(tmp_path, monkeypatch):
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    monkeypatch.setattr(A, "CONFIG_PATH", tmp_path / "config.ini")
    s = A.load_settings(A.get_default_config())
    s.vlm.model_profile_id = "removed-profile"
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg.max_tokens.setValue(2048)
        dlg._on_save()
    finally:
        dlg.close()
    reloaded = A.load_settings(A.load_config())
    assert reloaded.vlm.model_profile_id == "removed-profile"


def test_builtin_prompt_mode_is_restored_on_open(tmp_path, monkeypatch):
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    monkeypatch.setattr(A, "CONFIG_PATH", tmp_path / "config.ini")
    s = A.load_settings(A.get_default_config())
    s.vlm.prompt_mode = "short_tags"
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        assert dlg.prompt_mode_combo.currentData() == "short_tags"
        dlg.max_tokens.setValue(2048)
        dlg._on_save()
    finally:
        dlg.close()
    assert A.load_settings(A.load_config()).vlm.prompt_mode == "short_tags"


def test_preview_preset_does_not_override_builtin_prompt_mode():
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    s = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg._save_custom_prompt_preset(None, "Preset", "SYS", "USR")
        dlg.prompt_mode_combo.setCurrentIndex(
            dlg.prompt_mode_combo.findData("short_tags"))
        profile = dlg._current_generation_profile()
        assert profile.custom_system_prompt == ""
        assert dlg._custom_system_for_save() == ""
    finally:
        dlg.close()


def test_prompt_save_does_not_persist_an_uncommitted_model(tmp_path, monkeypatch):
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    monkeypatch.setattr(A, "CONFIG_PATH", tmp_path / "config.ini")
    s = A.load_settings(A.get_default_config())
    s.vlm.model_connection_id = "builtin-gemini"
    s.vlm.selected_model_id = "gemini-a"
    A.save_config(s)
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg._set_route_model("builtin-gemini", "gemini-b")
        assert dlg._save_custom_prompt_preset(None, "P", "S", "U")
        reloaded = A.load_settings(A.load_config())
        assert reloaded.vlm.selected_model_id == "gemini-a"
    finally:
        dlg.close()


def test_cloudflare_account_change_keeps_route_draft(monkeypatch):
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    s = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        order = list(dlg._route_order)
        order.reverse()
        dlg._route_order = order
        dlg._route_rows["builtin-gemini"]["enabled"].setChecked(False)
        monkeypatch.setattr(dlg, "_persist_immediate_settings", lambda: True)
        dlg._on_cloudflare_verified("new-account")
        assert dlg._route_order == order
        assert not dlg._route_rows["builtin-gemini"]["enabled"].isChecked()
    finally:
        dlg.close()


def test_fetch_status_marks_missing_current_model_unlisted(monkeypatch):
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    s = A.load_settings(A.get_default_config())
    s.vlm.model_connection_id = "builtin-gemini"
    s.vlm.selected_model_id = "gemini-a"
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg._on_model_list("builtin-gemini", ["gemini-b"])
        status = dlg._route_rows["builtin-gemini"]["status"].toolTip()
        assert "Settings_Model_Unlisted" in status
        assert "Settings_Route_FetchModels_Exact" not in status
    finally:
        dlg.close()


def test_preview_save_after_last_preset_delete_does_not_recreate(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    import app_settings as A
    import vlm_profiles
    from vlm_prompt_preview import build_prompt_preview
    from vlm_prompt_preview_dialog import VlmPromptPreviewDialog
    from vlm_settings_dialog import VlmSettingsDialog

    monkeypatch.setattr(A, "CONFIG_PATH", tmp_path / "config.ini")
    s = A.load_settings(A.get_default_config())
    parent = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    preview_dlg = None
    try:
        pid = parent._save_custom_prompt_preset(None, "Only", "S", "U")
        preview_dlg = VlmPromptPreviewDialog(
            build_prompt_preview(parent._current_generation_profile()),
            lambda sec, key, **kw: key, parent,
            on_save=parent._save_custom_prompt_preset,
            on_delete=parent._delete_custom_prompt,
            custom_prompts=parent._custom_prompt_list(),
            selected_prompt_id=pid)
        monkeypatch.setattr(QMessageBox, "question",
                            lambda *a, **k: QMessageBox.StandardButton.Yes)
        preview_dlg._delete_preset()
        assert s.vlm.prompt_mode == "standard"
        assert vlm_profiles.parse_custom_prompts(s.vlm.custom_prompts) == []
        preview_dlg._save_custom_prompts()
        assert s.vlm.prompt_mode == "standard"
        assert vlm_profiles.parse_custom_prompts(s.vlm.custom_prompts) == []
    finally:
        if preview_dlg is not None:
            preview_dlg.close()
        parent.close()


def test_old_profile_id_survives_when_its_route_is_disabled(tmp_path, monkeypatch):
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    monkeypatch.setattr(A, "CONFIG_PATH", tmp_path / "config.ini")
    s = A.load_settings(A.get_default_config())
    s.vlm.model_profile_id = "gemma-4-31b-it"
    s.vlm.connection_order = "xai"
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg.max_tokens.setValue(2048)
        dlg._on_save()
    finally:
        dlg.close()
    reloaded = A.load_settings(A.load_config())
    assert reloaded.vlm.model_profile_id == "gemma-4-31b-it"
    assert reloaded.vlm.model_connection_id == ""
    # Enabling the old route again restores the frozen binding selection.
    reloaded.vlm.connection_order = "gemini,openrouter"
    assert vlm_config.selection_for_settings(reloaded.vlm) == (
        "builtin-gemini", "gemma-4-31b-it")


def test_disabling_the_legacy_route_in_dialog_does_not_make_it_primary(
        tmp_path, monkeypatch):
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    monkeypatch.setattr(A, "CONFIG_PATH", tmp_path / "config.ini")
    s = A.load_settings(A.get_default_config())
    s.vlm.model_profile_id = "gemma-4-31b-it"
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg._route_rows["builtin-gemini"]["enabled"].setChecked(False)
        dlg._on_save()
    finally:
        dlg.close()
    reloaded = A.load_settings(A.load_config())
    assert reloaded.vlm.model_profile_id == "gemma-4-31b-it"
    assert reloaded.vlm.model_connection_id == ""
    assert reloaded.vlm.selected_model_id == ""
    reloaded.vlm.connection_order = "gemini"
    assert vlm_config.selection_for_settings(reloaded.vlm) == (
        "builtin-gemini", "gemma-4-31b-it")


def test_clearing_the_legacy_route_model_does_not_restore_it_as_primary(
        tmp_path, monkeypatch):
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    monkeypatch.setattr(A, "CONFIG_PATH", tmp_path / "config.ini")
    s = A.load_settings(A.get_default_config())
    s.vlm.model_profile_id = "gemma-4-31b-it"
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg._set_route_model("builtin-gemini", "")
        dlg._on_save()
    finally:
        dlg.close()
    reloaded = A.load_settings(A.load_config())
    assert reloaded.vlm.model_profile_id == "gemma-4-31b-it"
    assert reloaded.vlm.model_connection_id == ""
    assert reloaded.vlm.selected_model_id == ""
    assert "builtin-gemini" not in vlm_config.route_model_map(reloaded.vlm)


def test_deleting_unselected_last_preset_keeps_custom_text(tmp_path, monkeypatch):
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    monkeypatch.setattr(A, "CONFIG_PATH", tmp_path / "config.ini")
    s = A.load_settings(A.get_default_config())
    s.vlm.prompt_mode = "standard"
    s.vlm.custom_prompt_id = ""
    s.vlm.custom_system_prompt = "KEEP"
    s.vlm.custom_user_prompt = "KEEP U"
    s.vlm.custom_prompts = vlm_profiles.custom_prompts_to_json([
        {"id": "a", "name": "A", "system_prompt": "A", "user_prompt": "U"},
    ])
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        assert len(dlg._custom_prompt_list()) == 1
        assert dlg._delete_custom_prompt("a") is True
        assert dlg._custom_prompt_list() == []
        assert s.vlm.prompt_mode == "standard"
        assert s.vlm.custom_system_prompt == "KEEP"
        assert s.vlm.custom_user_prompt == "KEEP U"
    finally:
        dlg.close()


def test_uncommitted_model_draft_is_not_visible_to_generation(tmp_path, monkeypatch):
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    monkeypatch.setattr(A, "CONFIG_PATH", tmp_path / "config.ini")
    s = A.load_settings(A.get_default_config())
    s.vlm.model_connection_id = "builtin-gemini"
    s.vlm.selected_model_id = "gemini-a"
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg._set_route_model("builtin-gemini", "gemini-b")
        assert s.vlm.selected_model_id == "gemini-a"
        dlg._on_save()
    finally:
        dlg.close()
    reloaded = A.load_settings(A.load_config())
    assert reloaded.vlm.selected_model_id == "gemini-b"


def test_primary_route_is_bold_and_switches_with_model_selection(tmp_path, monkeypatch):
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    monkeypatch.setattr(A, "CONFIG_PATH", tmp_path / "config.ini")
    s = A.load_settings(A.get_default_config())
    s.vlm.model_connection_id = "builtin-gemini"
    s.vlm.selected_model_id = "gemini-a"
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg._set_route_model("builtin-openrouter", "openrouter-b")
        assert dlg._draft_primary_cid == "builtin-openrouter"
        assert dlg._route_rows["builtin-openrouter"]["name"].font().bold()
        assert not dlg._route_rows["builtin-gemini"]["name"].font().bold()
        dlg._on_save()
    finally:
        dlg.close()
    reloaded = A.load_settings(A.load_config())
    assert reloaded.vlm.model_connection_id == "builtin-openrouter"
    assert reloaded.vlm.selected_model_id == "openrouter-b"


def test_selecting_a_model_on_another_route_switches_primary_in_dialog():
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    s = A.load_settings(A.get_default_config())
    s.vlm.model_connection_id = "builtin-gemini"
    s.vlm.selected_model_id = "gemini-a"
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg._set_route_model("builtin-openrouter", "openrouter-b")
        assert dlg._draft_primary_cid == "builtin-openrouter"
        dlg._set_route_model("builtin-gemini", "gemini-c")
        assert dlg._draft_primary_cid == "builtin-gemini"
        assert dlg._route_rows["builtin-gemini"]["name"].font().bold()
    finally:
        dlg.close()


def test_partial_legacy_migration_keeps_migrated_route_model():
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    s = A.load_settings(A.get_default_config())
    s.vlm.model_profile_id = "gemma-4-31b-it"
    s.vlm.model_id_overrides = (
        "gemma-4-31b-it:gemini=gemini-override,"
        "gemma-4-31b-it:ovhcloud=unknown")
    assert vlm_config.migrate_legacy_model_overrides(s.vlm) is True
    # This must remain a partial migration: the unmapped provider keeps the
    # legacy profile fallback alive and leaves the override entry in place.
    assert s.vlm.model_profile_id == "gemma-4-31b-it"
    assert "gemma-4-31b-it:ovhcloud=unknown" in s.vlm.model_id_overrides
    assert vlm_config.route_model_map(s.vlm)["builtin-gemini"] == "gemini-override"
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        assert dlg._route_model("builtin-gemini") == "gemini-override"
        dlg._on_save()
    finally:
        dlg.close()
    assert vlm_config.route_model_map(s.vlm)["builtin-gemini"] == "gemini-override"


def test_explicit_save_clears_broken_config_state(tmp_path, monkeypatch):
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    monkeypatch.setattr(A, "CONFIG_PATH", tmp_path / "config.ini")
    A._CONFIG_LOAD_BROKEN = True
    s = A.load_settings(A.get_default_config())
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg._on_save()
        assert dlg._config_load_broken is False
        assert A.config_load_was_broken() is False
    finally:
        dlg.close()


def test_explicit_primary_is_not_overwritten_by_legacy_profile(tmp_path, monkeypatch):
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    monkeypatch.setattr(A, "CONFIG_PATH", tmp_path / "config.ini")
    s = A.load_settings(A.get_default_config())
    s.vlm.model_profile_id = "gemma-4-31b-it"
    s.vlm.model_connection_id = "builtin-openrouter"
    s.vlm.selected_model_id = "openrouter-x"
    s.vlm.connection_order = "openrouter,gemini"
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        assert dlg._draft_primary_cid == "builtin-openrouter"
        assert dlg._draft_primary_model == "openrouter-x"
        dlg._on_save()
    finally:
        dlg.close()
    reloaded = A.load_settings(A.load_config())
    assert reloaded.vlm.model_connection_id == "builtin-openrouter"
    assert reloaded.vlm.selected_model_id == "openrouter-x"


def test_primary_bold_follows_effective_enabled_route():
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    s = A.load_settings(A.get_default_config())
    s.vlm.model_connection_id = "builtin-gemini"
    s.vlm.selected_model_id = "gemini-a"
    s.vlm.connection_order = "gemini,openrouter"
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg._set_route_model("builtin-openrouter", "openrouter-b")
        # Selecting another route switches primary; now disable it and check
        # that the first remaining enabled route is shown as primary.
        dlg._set_route_model("builtin-gemini", "gemini-c")
        dlg._set_route_model("builtin-openrouter", "openrouter-b")
        dlg._route_rows["builtin-openrouter"]["enabled"].setChecked(False)
        dlg._relayout_routes()
        assert dlg._effective_primary_cid() == "builtin-gemini"
        assert dlg._route_rows["builtin-gemini"]["name"].font().bold()
        assert not dlg._route_rows["builtin-openrouter"]["name"].font().bold()
    finally:
        dlg.close()


def test_confirming_same_model_does_not_enable_or_switch_primary():
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    s = A.load_settings(A.get_default_config())
    s.vlm.model_connection_id = "builtin-gemini"
    s.vlm.selected_model_id = "gemini-a"
    s.vlm.route_models = '{"builtin-openrouter": "openrouter-b"}'
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg._route_rows["builtin-openrouter"]["enabled"].setChecked(False)
        dlg._set_route_model("builtin-openrouter", "openrouter-b")
        assert not dlg._route_rows["builtin-openrouter"]["enabled"].isChecked()
        assert dlg._draft_primary_cid == "builtin-gemini"
    finally:
        dlg.close()


def test_primary_is_bold_on_initial_open_and_moves_when_disabled():
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    s = A.load_settings(A.get_default_config())
    s.vlm.model_connection_id = "builtin-gemini"
    s.vlm.selected_model_id = "gemini-a"
    s.vlm.connection_order = "gemini,openrouter"
    s.vlm.route_models = '{"builtin-openrouter": "openrouter-b"}'
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        assert dlg._route_rows["builtin-gemini"]["name"].font().bold()
        dlg._route_rows["builtin-gemini"]["enabled"].setChecked(False)
        dlg._relayout_routes()
        assert dlg._effective_primary_cid() == "builtin-openrouter"
        assert dlg._route_rows["builtin-openrouter"]["name"].font().bold()
        assert not dlg._route_rows["builtin-gemini"]["name"].font().bold()
    finally:
        dlg.close()


def test_primary_bold_moves_after_route_reordering():
    import app_settings as A
    from vlm_settings_dialog import VlmSettingsDialog

    s = A.load_settings(A.get_default_config())
    s.vlm.model_connection_id = "builtin-openrouter"
    s.vlm.selected_model_id = "openrouter-b"
    s.vlm.connection_order = "gemini,openrouter"
    s.vlm.route_models = '{"builtin-gemini": "gemini-a"}'
    dlg = VlmSettingsDialog(s, lambda sec, key, **kw: key)
    try:
        dlg._route_rows["builtin-openrouter"]["enabled"].setChecked(False)
        dlg._relayout_routes()
        assert dlg._effective_primary_cid() == "builtin-gemini"
        assert dlg._route_rows["builtin-gemini"]["name"].font().bold()
    finally:
        dlg.close()
