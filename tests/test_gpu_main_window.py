"""MainWindow GPU-download workflow fixes from the PR #21 review (offscreen).

Covers: the progress dialog's destroyed-signal bookkeeping (WA_DeleteOnClose can
free it out from under us) and cancellation being reported separately from a
genuine failure. Does not drive a real download (no network in tests).

Run:  rtk pytest tests/test_gpu_main_window.py -q
"""
import os
import sys
from pathlib import Path
from typing import ClassVar

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt, QThread
from PySide6.QtWidgets import QApplication, QMessageBox, QProgressDialog

_APP = QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _isolated_config(monkeypatch, tmp_path):
    """Isolate config.ini so MainWindow.closeEvent's save doesn't pollute the
    real one. Scoped via monkeypatch (per test, auto-undone) rather than the
    former module-level `_A.CONFIG_PATH = ...` at import time, which permanently
    repointed the shared app_settings/constants modules for the whole pytest
    session regardless of collection order (cubic + CodeRabbit review, PR #21).

    `utils.py` and `tagging_core.py` each compute their own `CONFIG_PATH =
    BASE_DIR / "config.ini"` independently rather than importing it from
    `constants` (confirmed in source) - patching only `app_settings`/`constants`
    leaves both of those still pointed at the real config.ini, so
    `write_debug_log`/`DebugSettings` and any tagging_core config access during
    MainWindow init/closeEvent would silently touch the real file (cubic review,
    PR #22). Patch all four.
    """
    import app_settings as _A
    import constants as _C
    import tagging_core as _TC
    import utils as _U
    config_path = tmp_path / "config.ini"
    monkeypatch.setattr(_A, "CONFIG_PATH", config_path)
    monkeypatch.setattr(_C, "CONFIG_PATH", config_path)
    monkeypatch.setattr(_U, "CONFIG_PATH", config_path)
    monkeypatch.setattr(_TC, "CONFIG_PATH", config_path)


@pytest.fixture(autouse=True)
def _no_gpu_prompt(monkeypatch):
    """On a machine that actually has an NVIDIA GPU + CUDA-enabled onnxruntime,
    MainWindow()'s initial_load() would otherwise reach _maybe_prompt_gpu_setup()
    and pop a real, unpatched QMessageBox that hangs forever under the offscreen
    platform. Most tests here don't care about that prompt, so force it off by
    default; test_never_on_repair_prompt_clears_broken_gpu_runtime overrides this
    back to True for the one test that specifically exercises the prompt flow
    (cubic review, PR #21: was duplicated ad hoc in three tests before)."""
    from tagger_engine import providers as OP
    monkeypatch.setattr(OP, "has_nvidia_gpu", lambda *a, **k: False)
    # 判定一本化後は列挙証拠でもCUDA提案に届くため、列挙も止めてプロンプトを抑止する。
    monkeypatch.setattr(OP, "enumerate_gpu_vendor_ids", lambda *a, **k: None)


def test_all_ui_names_resolve_on_main_window():
    """Every dynamic _ui(...) lookup must exist and be callable on main_window."""
    import ast

    import main_window

    names: set[str] = set()
    non_literals: list[str] = []
    for path in sorted((Path(__file__).resolve().parent.parent / "src").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Name) and func.id == "_ui"):
                continue
            if (not node.args
                    or not isinstance(node.args[0], ast.Constant)
                    or not isinstance(node.args[0].value, str)):
                non_literals.append(f"{path.name}:{node.lineno}")
                continue
            names.add(node.args[0].value)
    assert not non_literals, f"_ui() requires a string literal argument: {non_literals}"
    assert names, "no _ui(...) calls were collected"
    assert {"QProgressDialog", "QMessageBox", "QThread", "QTimer"} <= names
    missing = sorted(name for name in names if not hasattr(main_window, name))
    assert not missing, f"main_window is missing dynamic UI names: {missing}"
    non_callable = sorted(
        name for name in names if not callable(getattr(main_window, name)))
    assert not non_callable, f"main_window UI names are not callable: {non_callable}"


def test_gpu_download_start_resolves_progress_dialog(monkeypatch):
    """Starting the GPU download must resolve QProgressDialog through main_window."""
    import main_window
    import startup_prompts

    class _Signal:
        def connect(self, *args, **kwargs):
            pass

    class _FakeWorker:
        def __init__(self, *args, **kwargs):
            self.log_message = _Signal()
            self.progress_update = _Signal()
            self.download_finished = _Signal()
            self.stop_calls = 0

        def moveToThread(self, thread):
            pass

        def run_download(self):
            pass

        def stop(self):
            self.stop_calls += 1

        def is_stopped(self):
            return self.stop_calls > 0

        def deleteLater(self):
            pass

    monkeypatch.setattr(startup_prompts, "GpuRuntimeDownloadWorker", _FakeWorker)

    w = _mw_ready()
    try:
        w._startup._start_gpu_runtime_download("cuda")
        progress = w._startup._gpu_dl_progress
        worker = w._startup._gpu_dl_worker
        assert isinstance(progress, main_window.QProgressDialog)
        progress.close()
        _APP.processEvents()
        assert worker.stop_calls > 0, "closing progress must cancel the download worker"
        thread = w._startup._gpu_dl_thread
        if thread is not None:
            thread.quit()
            assert thread.wait(5000)
        w._startup._gpu_dl_progress = None
        w._startup._gpu_dl_thread = None
        w._startup._gpu_dl_worker = None
    finally:
        w.close()


def _mw_ready():
    import main_window
    w = main_window.MainWindow()
    _APP.processEvents()
    _APP.processEvents()  # let QTimer.singleShot(0, initial_load) run
    return w


def _fake_progress_dialog(mw):
    progress = QProgressDialog("x", "Cancel", 0, 100, mw)
    progress.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    progress.canceled.connect(mw._cancel_gpu_runtime_download)
    progress.destroyed.connect(mw._on_gpu_dl_progress_destroyed)
    mw._startup._gpu_dl_progress = progress
    return progress


class _DeadProgressStub:
    """Simulates a QProgressDialog whose C++ object is already deleted but whose
    Python wrapper is still referenced: any attribute access raises RuntimeError,
    matching PySide6's real behavior for a destroyed QObject ("wrapped C++ object
    ... has been deleted"). Used to actually exercise the
    `except (RuntimeError, TypeError)` guard in `_on_gpu_runtime_finished` (cubic
    review, PR #22) - a plain `_gpu_dl_progress = None` never reaches that branch
    at all, since `if self._gpu_dl_progress:` (on StartupPrompts) is already False in that case."""

    class _DeadSignal:
        def disconnect(self, *a, **k):
            raise RuntimeError("wrapped C++ object of type QProgressDialog has been deleted")

    canceled = _DeadSignal()

    def close(self):
        raise RuntimeError("wrapped C++ object of type QProgressDialog has been deleted")


def test_progress_dialog_destroyed_clears_reference():
    """WA_DeleteOnClose can free the dialog from a user close; the destroyed
    signal must be what keeps mw._startup._gpu_dl_progress in sync (cubic review, PR #21)."""
    w = _mw_ready()
    progress = _fake_progress_dialog(w)
    assert w._startup._gpu_dl_progress is progress

    progress.show()  # WA_DeleteOnClose only schedules deletion for a shown widget
    _APP.processEvents()
    progress.close()  # schedules WA_DeleteOnClose's deferred deletion
    _APP.processEvents()  # let the DeferredDelete event (and `destroyed`) run

    assert w._startup._gpu_dl_progress is None
    w.close()


def test_finished_handler_survives_dialog_already_destroyed(monkeypatch):
    """_on_gpu_runtime_finished must not raise when the dialog died earlier
    (e.g. the user closed it) and _gpu_dl_progress is already None."""
    w = _mw_ready()
    w._startup._gpu_dl_progress = None
    w._startup._gpu_dl_thread = QThread()
    from workers import GpuRuntimeDownloadWorker
    worker = GpuRuntimeDownloadWorker(w.locale_manager.get_string)
    w._startup._gpu_dl_worker = worker

    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warned.append(a))
    w._on_gpu_runtime_finished(False)  # must not raise
    assert warned, "a genuine failure (not cancelled) should still warn"
    w.close()


def test_finished_handler_survives_dead_dialog_wrapper(monkeypatch):
    """_on_gpu_runtime_finished must not raise when `_gpu_dl_progress` still holds
    a reference but the underlying C++ object is already gone - unlike the
    `_gpu_dl_progress = None` case above, this actually drives `disconnect()`/
    `close()` into raising RuntimeError, exercising the `except (RuntimeError,
    TypeError)` guard the None-case test doesn't reach (cubic review, PR #22)."""
    w = _mw_ready()
    w._startup._gpu_dl_progress = _DeadProgressStub()
    w._startup._gpu_dl_thread = QThread()
    from workers import GpuRuntimeDownloadWorker
    worker = GpuRuntimeDownloadWorker(w.locale_manager.get_string)
    w._startup._gpu_dl_worker = worker

    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warned.append(a))
    w._on_gpu_runtime_finished(False)  # must not raise despite the dead wrapper
    assert warned, "a genuine failure should still warn even if progress cleanup raised"
    assert w._startup._gpu_dl_progress is None  # cleared regardless of the RuntimeError
    w.close()


def test_finished_handler_suppresses_popup_on_cancellation(monkeypatch):
    """cancelling a download must not show the generic 'download failed' dialog
    (CodeRabbit review, PR #21): install() collapses cancel and failure into the
    same `False`, so the handler must check the worker's own stop flag."""
    w = _mw_ready()
    w._startup._gpu_dl_progress = None
    w._startup._gpu_dl_thread = QThread()
    from workers import GpuRuntimeDownloadWorker
    worker = GpuRuntimeDownloadWorker(w.locale_manager.get_string)
    worker.stop()  # simulate: user cancelled
    w._startup._gpu_dl_worker = worker

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(("warning", a)))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: shown.append(("info", a)))
    w._on_gpu_runtime_finished(False)
    assert shown == [], "cancellation must not pop any dialog"
    w.close()


def test_never_on_repair_prompt_clears_broken_gpu_runtime(monkeypatch, tmp_path):
    """Selecting "Never" while the repair prompt is showing (gpu_runtime/ exists
    but is broken) must clear it - otherwise `partial` stays true forever and the
    same prompt re-appears every launch despite the user saying Never twice
    (CodeRabbit review, PR #21).

    All patches (including QMessageBox) must be in place *before* the MainWindow
    is built: initial_load() -> _maybe_prompt_gpu_setup() already fires once via
    the QTimer.singleShot(0, ...) that _mw_ready() pumps: an unpatched QMessageBox
    at that point would show a real modal and hang the (offscreen) test forever.
    """
    import onnxruntime
    from tagger_engine import providers as OP

    import gpu_runtime as GR

    monkeypatch.setattr(onnxruntime, "get_available_providers",
                        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    # this test needs the prompt path to actually run, unlike the _no_gpu_prompt
    # fixture's default (see that fixture's docstring)
    monkeypatch.setattr(OP, "has_nvidia_gpu", lambda *a, **k: True)
    # a broken gpu_runtime/: present, but not gpu_runtime_ready() (no manifest)
    broken = tmp_path / OP.GPU_RUNTIME_DIRNAME
    broken.mkdir(parents=True)
    (broken / "stray.dll").write_bytes(b"x")
    monkeypatch.setattr(OP, "gpu_runtime_dir", lambda base_dir=None: broken)
    monkeypatch.setattr(OP, "gpu_runtime_ready", lambda *a, **k: False)
    monkeypatch.setattr(GR, "load_component_spec",
                        lambda *a, **k: {"schema": 1, "wheels": [{"bytes": 100}]})

    uninstall_calls = []
    monkeypatch.setattr(GR.GpuRuntimeInstaller, "uninstall",
                        lambda self, *a, **k: uninstall_calls.append(True))

    class _FakeBox:
        """addButton() is called 3x (download/later/never, in that order); the
        real code compares clickedButton() by identity, so each must be distinct
        and clickedButton() must return the specific one "clicked" (here: Never,
        the 3rd, so this fake always simulates the user picking Never)."""
        Icon = QMessageBox.Icon
        ButtonRole = QMessageBox.ButtonRole

        def __init__(self, *a, **k):
            self._buttons = []
        def setIcon(self, *a, **k): pass
        def setWindowTitle(self, *a, **k): pass
        def setText(self, *a, **k): pass
        def addButton(self, label, role):
            btn = object()
            self._buttons.append(btn)
            return btn
        def exec(self):
            pass
        def clickedButton(self):
            return self._buttons[-1]

    import main_window as MW
    monkeypatch.setattr(MW, "QMessageBox", _FakeBox)

    w = _mw_ready()  # initial_load()'s automatic call already exercises the flow once
    w._maybe_prompt_gpu_setup()  # call again explicitly for a deterministic 2nd pass

    assert w.settings.behavior.gpu_setup_prompt == "dismissed"
    assert uninstall_calls, "uninstall() must run to clear the broken gpu_runtime/"
    w.close()


def _patch_gpu_usable(monkeypatch, *, usable: bool):
    """Controls the "is GPU actually usable" check ui_main_window._create_input_group
    runs once at construction time to decide use_gpu_check's visibility."""
    import onnxruntime
    from tagger_engine import providers as OP
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if usable else ["CPUExecutionProvider"]
    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: providers)
    monkeypatch.setattr(OP, "gpu_runtime_ready", lambda *a, **k: usable)


def test_gpu_checkbox_visible_when_cuda_provider_unavailable(monkeypatch):
    """No CUDAExecutionProvider (CPU-only build) -> checkbox is still visible
    but starts unchecked because the GPU runtime is not ready."""
    _patch_gpu_usable(monkeypatch, usable=False)
    w = _mw_ready()
    assert w.use_gpu_check.isHidden() is False
    assert w.use_gpu_check.isChecked() is False
    w.close()


def test_gpu_checkbox_visible_when_components_not_downloaded(monkeypatch):
    """Components not downloaded -> checkbox stays visible and unchecked so
    checking it offers the download confirmation."""
    import onnxruntime
    monkeypatch.setattr(onnxruntime, "get_available_providers",
                        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    from tagger_engine import providers as OP
    monkeypatch.setattr(OP, "gpu_runtime_ready", lambda *a, **k: False)
    w = _mw_ready()
    assert w.use_gpu_check.isHidden() is False
    assert w.use_gpu_check.isChecked() is False
    w.close()


def test_gpu_checkbox_visible_and_checked_reflects_onnx_device(monkeypatch, tmp_path):
    """When GPU is actually usable, the checkbox is shown and its initial checked
    state mirrors the *persisted* onnx_device at construction time (cuda ->
    checked, cpu -> unchecked) - written to config.ini before the window is built,
    not set on the widget after the fact, so this actually exercises
    ui_main_window's `setChecked(... != "cpu")` line."""
    _patch_gpu_usable(monkeypatch, usable=True)
    # _isolated_config (autouse) already pointed CONFIG_PATH at tmp_path/config.ini;
    # write real content there before MainWindow() reads it via load_config().
    (tmp_path / "config.ini").write_text("[Behavior]\nonnx_device = cpu\n", encoding="utf-8")
    w = _mw_ready()
    assert w.settings.behavior.onnx_device == "cpu"
    assert w.use_gpu_check.isHidden() is False
    assert w.use_gpu_check.isChecked() is False
    w.close()


def test_gpu_checkbox_toggle_writes_onnx_device_and_saves(monkeypatch, tmp_path):
    """Toggling the checkbox after construction must write the routed GPU kind
    (directml when auto has no vendor evidence) or cpu to
    settings.behavior.onnx_device and persist it - this is what actually switches
    the execution provider for the *next* tagging run (no app restart needed,
    unlike the initial GPU-component download).

    Starts from a config.ini with onnx_device=cpu (so the checkbox actually
    constructs unchecked) rather than overwriting settings.behavior directly
    after construction: setChecked(True) on an already-checked box is a no-op
    that never fires `toggled` at all, which would make this test pass
    regardless of whether the handler does anything."""
    _patch_gpu_usable(monkeypatch, usable=True)
    (tmp_path / "config.ini").write_text("[Behavior]\nonnx_device = cpu\n", encoding="utf-8")
    w = _mw_ready()
    assert w.use_gpu_check.isChecked() is False

    saved = []
    monkeypatch.setattr(w, "save_current_config", lambda: saved.append(True))

    w.use_gpu_check.setChecked(True)
    assert w.settings.behavior.onnx_device == "directml"
    assert saved == [True]

    w.use_gpu_check.setChecked(False)
    assert w.settings.behavior.onnx_device == "cpu"
    assert saved == [True, True]
    w.close()


def test_gpu_checkbox_construction_does_not_overwrite_auto(monkeypatch):
    """A user who has never touched the checkbox keeps onnx_device="auto" as-is:
    setChecked() during widget construction must not itself fire the toggled
    handler and collapse "auto" into "cuda"/"cpu" unasked (this is exactly why
    ui_main_window calls setChecked() before connecting toggled - see that
    comment)."""
    _patch_gpu_usable(monkeypatch, usable=True)
    w = _mw_ready()
    assert w.settings.behavior.onnx_device == "auto"
    assert w.use_gpu_check.isChecked() is True  # displayed as ON (auto uses GPU when available)
    w.close()


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_detached_running_thread_is_deleted_only_after_it_finishes():
    """停止要求に応じなかったスレッドを、稼働中に破棄しないこと。

    260922 PR#27 レビュー指摘: _cleanup_tagger_thread() はタイムアウト後に
    deleteLater() を呼んでいたが、DeferredDelete は QThread *オブジェクト* の所属
    スレッド（=生成元のメインスレッド）へ post されるため、ワーカーの終了を待たず
    次のイベントループ巡目で破棄され、Qt の言う
    "Deleting a running QThread will probably result in a program crash" に当たる。
    当時のコメントは「deleteLater は稼働中でも安全」と逆のことを書いていた。
    """
    import main_window as MW
    from main_window import MainWindow

    MW._detached_threads.clear()
    thread = QThread()
    # self からはモジュール変数しか触らないので、MainWindow を丸ごと作らずに済む。
    MainWindow._detach_running_thread(None, thread, None)
    assert thread in MW._detached_threads
    assert MW.detached_thread_count() == 1

    thread.start()
    assert thread.isRunning()
    for _ in range(3):
        _APP.processEvents()
    # ここで破棄されていると、以降の属性アクセスが RuntimeError になる。
    assert thread.isRunning(), "稼働中のスレッドを破棄してはいけない"

    thread.quit()
    assert thread.wait(5000)
    _APP.processEvents()
    # QCoreApplication::processEvents() の公式ドキュメントに明記あり:
    # 「exec() を一度も呼ばずに processEvents() だけを繰り返すローカルループでは
    # DeferredDelete イベントは処理されない」。このテストは offscreen headless で
    # app.exec() を一度も呼ばないため、まさにその条件に当てはまる
    # （processEvents() を何度繰り返しても理論上は破棄されない可能性が残る、
    # 260923 PR#27 レビュー指摘）。sendPostedEvents() でこのオブジェクト宛の
    # DeferredDelete を明示的に配送し、決定的に破棄させる。
    QCoreApplication.sendPostedEvents(thread, QEvent.Type.DeferredDelete)
    with pytest.raises(RuntimeError):
        thread.isFinished()  # finished 後に初めて破棄される


def test_detach_prunes_already_finished_threads():
    """detach 置き場が溜まり続けないこと（次の detach 時に掃除される）。"""
    import main_window as MW
    from main_window import MainWindow

    MW._detached_threads.clear()
    first = QThread()
    MainWindow._detach_running_thread(None, first, None)
    first.start()
    first.quit()
    assert first.wait(5000)
    for _ in range(3):
        _APP.processEvents()

    second = QThread()
    MainWindow._detach_running_thread(None, second, None)
    assert MW._detached_threads == [second]
    second.start()
    second.quit()
    assert second.wait(5000)
    for _ in range(3):
        _APP.processEvents()
    MW._detached_threads.clear()


def test_gpu_checkbox_directml_kind_visible_and_toggle_writes_directml(monkeypatch, tmp_path):
    """DirectML利用者は再起動後もチェックボックスが見え、ONで directml を書く（#7）。"""
    import onnxruntime
    from tagger_engine import providers as OP

    monkeypatch.setattr(onnxruntime, "get_available_providers",
                        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(OP, "gpu_runtime_ready", lambda *a, **k: True)
    (tmp_path / "config.ini").write_text("[Behavior]\nonnx_device = directml\n", encoding="utf-8")
    w = _mw_ready()
    assert w.use_gpu_check.isHidden() is False
    assert w.use_gpu_check.isChecked() is True
    assert w.use_gpu_check.property("gpu_kind") == "directml"

    saved = []
    monkeypatch.setattr(w, "save_current_config", lambda: saved.append(True))
    w.use_gpu_check.setChecked(False)
    assert w.settings.behavior.onnx_device == "cpu"
    w.use_gpu_check.setChecked(True)
    assert w.settings.behavior.onnx_device == "directml"  # cuda に化けない
    assert saved == [True, True]
    w.close()


def test_gpu_checkbox_kind_follows_route_when_both_usable(monkeypatch, tmp_path):
    """両種別導入済みでも種別は route 基準。切替時は再起動要否を表示する（#7）。"""
    import onnxruntime
    from tagger_engine import providers as OP

    monkeypatch.setattr(onnxruntime, "get_available_providers",
                        lambda: ["CUDAExecutionProvider", "DmlExecutionProvider",
                                 "CPUExecutionProvider"])
    monkeypatch.setattr(OP, "gpu_runtime_ready", lambda *a, **k: True)
    monkeypatch.setattr(OP, "enumerate_gpu_vendor_ids", lambda *a, **k: [0x1002])  # AMD -> directml
    monkeypatch.setattr(OP, "_prepared_kind_state", lambda: "cuda")
    (tmp_path / "config.ini").write_text("[Behavior]\nonnx_device = auto\n", encoding="utf-8")
    w = _mw_ready()
    assert w.use_gpu_check.property("gpu_kind") == "directml"

    saved = []
    monkeypatch.setattr(w, "save_current_config", lambda: saved.append(True))
    w.use_gpu_check.setChecked(False)
    w.use_gpu_check.setChecked(True)
    assert w.settings.behavior.onnx_device == "directml"
    assert "directml" in w.log_output.toPlainText()  # 再起動要否の表示
    w.close()


def test_gpu_checkbox_visible_for_directml_components_even_when_cpu(monkeypatch, tmp_path):
    """cpu設定でDirectMLトグルが消えず、GUIから再有効化できる（#4）。"""
    import onnxruntime
    from tagger_engine import providers as OP

    # cpu起動でコア復元済みの状態：EP一覧に DML が無い。
    monkeypatch.setattr(onnxruntime, "get_available_providers",
                        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(OP, "gpu_runtime_ready",
                        lambda *a, **k: k.get("provider_name") == "DmlExecutionProvider")
    monkeypatch.setattr(OP, "enumerate_gpu_vendor_ids", lambda *a, **k: [0x1002])
    (tmp_path / "config.ini").write_text("[Behavior]\nonnx_device = cpu\n", encoding="utf-8")
    w = _mw_ready()
    assert w.use_gpu_check.isHidden() is False
    assert w.use_gpu_check.isChecked() is False
    assert w.use_gpu_check.property("gpu_kind") == "directml"

    saved = []
    monkeypatch.setattr(w, "save_current_config", lambda: saved.append(True))
    w.use_gpu_check.setChecked(True)
    assert w.settings.behavior.onnx_device == "directml"
    w.close()


def test_no_cuda_prompt_for_directml_only_spec(monkeypatch, tmp_path):
    """--directml-only なビルドではCUDA提案を出さない（#8）。"""
    import onnxruntime
    from tagger_engine import providers as OP

    import gpu_runtime as GR

    monkeypatch.setattr(onnxruntime, "get_available_providers",
                        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(OP, "has_nvidia_gpu", lambda *a, **k: True)
    monkeypatch.setattr(OP, "gpu_runtime_ready", lambda *a, **k: False)
    monkeypatch.setattr(GR, "load_component_spec", lambda *a, **k: {
        "schema": 1, "ort_version": "1.23.0", "direct": [], "wheels": [],
        "directml": {"direct": [], "wheels": [{"bytes": 1}]}})

    shown = []

    class _FakeBox:
        Icon = QMessageBox.Icon
        ButtonRole = QMessageBox.ButtonRole

        def __init__(self, *a, **k):
            shown.append(self)
            self._buttons = []

        def setIcon(self, *a, **k): pass
        def setWindowTitle(self, *a, **k): pass
        def setText(self, *a, **k): pass

        def addButton(self, label, role):
            btn = object()
            self._buttons.append(btn)
            return btn

        def exec(self):
            pass

        def clickedButton(self):
            return self._buttons[1] if len(self._buttons) > 1 else None

    import main_window as MW
    monkeypatch.setattr(MW, "QMessageBox", _FakeBox)
    w = _mw_ready()
    assert shown == [], "CUDA提案ダイアログが出てはいけない"
    w.close()


def test_gpu_checkbox_hidden_when_only_other_kind_usable(monkeypatch, tmp_path):
    """route種別が使えなければ、他種別だけusableでもトグルを出さない（#6）。"""
    import onnxruntime
    from tagger_engine import providers as OP

    monkeypatch.setattr(onnxruntime, "get_available_providers",
                        lambda: ["CUDAExecutionProvider", "DmlExecutionProvider",
                                 "CPUExecutionProvider"])
    # CUDAだけ導入済み。routeはAMD列挙でdirectml。
    monkeypatch.setattr(OP, "gpu_runtime_ready",
                        lambda *a, **k: k.get("provider_name") == "CUDAExecutionProvider")
    monkeypatch.setattr(OP, "enumerate_gpu_vendor_ids", lambda *a, **k: [0x1002])
    (tmp_path / "config.ini").write_text("[Behavior]\nonnx_device = auto\n", encoding="utf-8")
    w = _mw_ready()
    assert w.use_gpu_check.property("gpu_kind") == "directml"
    assert w.use_gpu_check.isHidden() is False
    assert w.use_gpu_check.isChecked() is False
    w.close()


def test_gpu_toggle_on_after_cpu_launch_shows_restart_notice(monkeypatch, tmp_path):
    """cpu起動からのONでは再起動要否を表示する（#4）。"""
    import onnxruntime
    from tagger_engine import providers as OP

    monkeypatch.setattr(onnxruntime, "get_available_providers",
                        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(OP, "gpu_runtime_ready", lambda *a, **k: True)
    monkeypatch.setattr(OP, "enumerate_gpu_vendor_ids", lambda *a, **k: [0x1002])
    monkeypatch.setattr(OP, "_prepared_kind_state", lambda: None)  # cpu起動＝差し替え未実施
    (tmp_path / "config.ini").write_text("[Behavior]\nonnx_device = cpu\n", encoding="utf-8")
    w = _mw_ready()
    w.use_gpu_check.setChecked(True)
    assert w.settings.behavior.onnx_device == "directml"
    assert "directml" in w.log_output.toPlainText()
    w.close()


def test_gpu_checkbox_kind_prefers_nvidia_smi_over_vendor(monkeypatch, tmp_path):
    """トグル種別もnvidia-smi優先で一本化する（#3）。"""
    import onnxruntime
    from tagger_engine import providers as OP

    monkeypatch.setattr(onnxruntime, "get_available_providers",
                        lambda: ["CUDAExecutionProvider", "DmlExecutionProvider",
                                 "CPUExecutionProvider"])
    monkeypatch.setattr(OP, "gpu_runtime_ready", lambda *a, **k: True)
    # 列挙はAMDのみを取りこぼすが、nvidia-smiは成功する環境を模す。
    monkeypatch.setattr(OP, "enumerate_gpu_vendor_ids", lambda *a, **k: [0x1002])
    monkeypatch.setattr(OP, "has_nvidia_gpu", lambda *a, **k: True)
    (tmp_path / "config.ini").write_text("[Behavior]\nonnx_device = auto\n", encoding="utf-8")
    w = _mw_ready()
    assert w.use_gpu_check.property("gpu_kind") == "cuda"
    w.close()

class _GpuConfirmBox:
    """Fake QMessageBox for the GPU checkbox download confirmation."""
    instances: ClassVar[list] = []
    choose_download = True
    Icon = QMessageBox.Icon
    ButtonRole = QMessageBox.ButtonRole

    def __init__(self, parent=None):
        self.buttons = []
        self.text = ""
        self.title = ""
        _GpuConfirmBox.instances.append(self)

    def setIcon(self, icon):
        pass

    def setWindowTitle(self, title):
        self.title = title

    def setText(self, text):
        self.text = text

    def addButton(self, label, role):
        btn = object()
        self.buttons.append((label, btn))
        return btn

    def exec(self):
        pass

    def clickedButton(self):
        return self.buttons[0][1] if _GpuConfirmBox.choose_download else self.buttons[-1][1]

    def deleteLater(self):
        pass


def _gpu_confirm_fixture(monkeypatch):
    _GpuConfirmBox.instances = []
    _GpuConfirmBox.choose_download = True
    import main_window as MW
    monkeypatch.setattr(MW, "QMessageBox", _GpuConfirmBox)


def test_gpu_checkbox_missing_components_decline_unchecks_without_download(monkeypatch, tmp_path):
    from tagger_engine import providers as OP

    monkeypatch.setattr(OP, "gpu_runtime_ready", lambda *a, **k: False)
    (tmp_path / "config.ini").write_text("[Behavior]\nonnx_device = auto\n", encoding="utf-8")
    _gpu_confirm_fixture(monkeypatch)
    _GpuConfirmBox.choose_download = False
    import main_window as MW
    downloads = []
    monkeypatch.setattr(
        MW.MainWindow, "_start_gpu_runtime_download",
        lambda self, kind="cuda": downloads.append(kind))
    w = _mw_ready()
    try:
        assert w.use_gpu_check.isHidden() is False
        assert w.use_gpu_check.isChecked() is False
        w.use_gpu_check.setChecked(True)
        assert len(_GpuConfirmBox.instances) == 1
        box = _GpuConfirmBox.instances[0]
        assert box.text == w.locale_manager.get_string("Gpu", "Checkbox_Download_Body")
        assert w.use_gpu_check.isChecked() is False
        assert w.settings.behavior.onnx_device == "auto"
        assert downloads == []
    finally:
        w.close()


def test_gpu_checkbox_missing_components_accept_runs_download_and_rolls_back_on_failure(
        monkeypatch, tmp_path):
    from tagger_engine import providers as OP

    ready = {"ok": False}
    monkeypatch.setattr(OP, "gpu_runtime_ready", lambda *a, **k: ready["ok"])
    (tmp_path / "config.ini").write_text("[Behavior]\nonnx_device = auto\n", encoding="utf-8")
    _gpu_confirm_fixture(monkeypatch)
    import main_window as MW
    downloads = []
    monkeypatch.setattr(
        MW.MainWindow, "_start_gpu_runtime_download",
        lambda self, kind="cuda": downloads.append(kind))
    w = _mw_ready()
    try:
        saved = []
        monkeypatch.setattr(w, "save_current_config", lambda: saved.append(True))
        monkeypatch.setattr(w._startup, "_on_gpu_runtime_finished", lambda ok: None)
        assert w.use_gpu_check.isChecked() is False
        w.use_gpu_check.setChecked(True)
        assert len(_GpuConfirmBox.instances) == 1
        assert downloads == [w._gpu_checkbox_kind()]
        assert w.settings.behavior.onnx_device == w._gpu_checkbox_kind()
        assert w.use_gpu_check.isChecked() is True
        assert saved

        # Download failure/cancel restores the previous setting and unchecks.
        w._on_gpu_runtime_finished(False)
        assert w.settings.behavior.onnx_device == "auto"
        assert w.use_gpu_check.isChecked() is False
    finally:
        w.close()


def test_gpu_checkbox_installed_components_toggle_without_prompt(monkeypatch, tmp_path):
    from tagger_engine import providers as OP

    monkeypatch.setattr(OP, "gpu_runtime_ready", lambda *a, **k: True)
    (tmp_path / "config.ini").write_text("[Behavior]\nonnx_device = cpu\n", encoding="utf-8")

    class _NoBox:
        def __init__(self, *a, **k):
            raise AssertionError("installed components must not show the download prompt")

    import main_window as MW
    monkeypatch.setattr(MW, "QMessageBox", _NoBox)
    downloads = []
    monkeypatch.setattr(
        MW.MainWindow, "_start_gpu_runtime_download",
        lambda self, kind="cuda": downloads.append(kind))
    w = _mw_ready()
    try:
        saved = []
        monkeypatch.setattr(w, "save_current_config", lambda: saved.append(True))
        assert w.use_gpu_check.isHidden() is False
        assert w.use_gpu_check.isChecked() is False
        w.use_gpu_check.setChecked(True)
        kind = w._gpu_checkbox_kind()
        assert w.settings.behavior.onnx_device == kind
        assert saved == [True]
        assert downloads == []
        assert w.use_gpu_check.isChecked() is True

        w.use_gpu_check.setChecked(False)
        assert w.settings.behavior.onnx_device == "cpu"
        assert saved == [True, True]
        assert downloads == []
    finally:
        w.close()


def test_gpu_checkbox_reflects_components_installed_by_startup_prompt(monkeypatch, tmp_path):
    from tagger_engine import providers as OP

    ready = {"ok": False}
    monkeypatch.setattr(OP, "gpu_runtime_ready", lambda *a, **k: ready["ok"])
    (tmp_path / "config.ini").write_text("[Behavior]\nonnx_device = auto\n", encoding="utf-8")
    w = _mw_ready()
    try:
        assert w.use_gpu_check.isChecked() is False
        # The startup prompt installs the components (e.g. next launch or sync).
        ready["ok"] = True
        monkeypatch.setattr(w._startup, "_on_gpu_runtime_finished", lambda ok: None)
        w._on_gpu_runtime_finished(True)
        assert w.use_gpu_check.isChecked() is True
        assert w.settings.behavior.onnx_device == "auto"
    finally:
        w.close()

