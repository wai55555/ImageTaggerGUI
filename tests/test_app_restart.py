"""Tests for the one-shot GPU download restart command construction."""
from __future__ import annotations

import os

import app_restart


def test_parse_restart_args_strips_flags_and_pid():
    requested, old_pid, remaining = app_restart.parse_restart_args(
        [app_restart.RESTART_FLAG, app_restart.WAIT_PID_FLAG, "1234", "--foo", "bar"])
    assert requested is True
    assert old_pid == 1234
    assert remaining == ["--foo", "bar"]


def test_build_restart_command_frozen_uses_own_exe_and_preserves_args(tmp_path):
    exe = tmp_path / "ImageTaggerGUI.exe"
    command = app_restart.build_restart_command(
        str(exe), [str(exe), "--foo", "bar"], frozen=True, old_pid=4321,
        cwd=str(tmp_path))
    assert command.program == os.path.abspath(str(exe))
    assert command.args == [
        app_restart.RESTART_FLAG, app_restart.WAIT_PID_FLAG, "4321", "--foo", "bar"]
    assert command.cwd == str(tmp_path)


def test_build_restart_command_source_uses_python_and_absolute_script(tmp_path):
    python = tmp_path / "python.exe"
    script = tmp_path / "src" / "image_tagger_gui.py"
    command = app_restart.build_restart_command(
        str(python), [str(script), "--foo", "a b"], frozen=False, old_pid=99,
        cwd=str(tmp_path))
    assert command.program == os.path.abspath(str(python))
    assert command.args == [
        os.path.abspath(str(script)), app_restart.RESTART_FLAG,
        app_restart.WAIT_PID_FLAG, "99", "--foo", "a b"]
    assert command.cwd == str(tmp_path)


def test_build_restart_command_removes_existing_restart_arguments(tmp_path):
    exe = tmp_path / "ImageTaggerGUI.exe"
    original = [str(exe), "--old", app_restart.RESTART_FLAG,
                app_restart.WAIT_PID_FLAG, "1", "--keep"]
    command = app_restart.build_restart_command(
        str(exe), original, frozen=True, old_pid=22, cwd=str(tmp_path))
    assert command.args == [
        app_restart.RESTART_FLAG, app_restart.WAIT_PID_FLAG, "22", "--old", "--keep"]


def test_launch_restart_uses_direct_argument_list_without_shell(monkeypatch, tmp_path):
    calls = {}

    class _Popen:
        pid = 9876

    def fake_popen(args, **kwargs):
        calls["args"] = args
        calls["kwargs"] = kwargs
        return _Popen()

    monkeypatch.setattr(app_restart.subprocess, "Popen", fake_popen)
    exe = tmp_path / "ImageTaggerGUI.exe"
    child_pid, result = app_restart.launch_restart(
        executable=str(exe), argv=[str(exe), "--x"], frozen=True,
        old_pid=55, cwd=str(tmp_path))
    assert child_pid == 9876
    assert "started pid=9876" in result
    assert calls["args"] == [os.path.abspath(str(exe)), app_restart.RESTART_FLAG,
                             app_restart.WAIT_PID_FLAG, "55", "--x"]
    assert calls["kwargs"]["cwd"] == str(tmp_path)
    assert calls["kwargs"]["shell"] is False
    assert "creationflags" not in calls["kwargs"]
    assert "startupinfo" not in calls["kwargs"]


def test_wait_for_pid_exit_returns_false_on_timeout(monkeypatch):
    monkeypatch.setattr(app_restart, "_pid_alive", lambda pid: True)
    assert app_restart.wait_for_pid_exit(1234, timeout_s=0.02, poll_s=0.005) is False


def test_wait_for_pid_exit_returns_true_after_exit(monkeypatch):
    monkeypatch.setattr(app_restart, "_pid_alive", lambda pid: False)
    assert app_restart.wait_for_pid_exit(1234, timeout_s=1.0, poll_s=0.005) is True


def test_restart_startup_timeout_shows_manual_guide(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import image_tagger_gui as gui
    import utils

    class _Locale:
        def get_string(self, section, key, **kwargs):
            return key.format(**kwargs) if kwargs else key

    class _Window:
        locale_manager = _Locale()

    warnings = []

    class _MessageBox:
        @staticmethod
        def warning(parent, title, text):
            warnings.append((title, text))

    monkeypatch.setattr(utils, "write_debug_log", lambda *a, **k: None)
    monkeypatch.setattr("PySide6.QtWidgets.QMessageBox", _MessageBox)
    monkeypatch.setattr(gui, "_RESTART_LAUNCH", True)
    monkeypatch.setattr(gui, "_RESTART_OLD_PID", 123)
    monkeypatch.setattr(gui, "_RESTART_WAIT_FAILED", "pid timeout")
    monkeypatch.setattr(gui, "_PREPARE_RUNTIME_OK", False)
    monkeypatch.setattr(gui, "_PREPARE_FAILURE_REASON", None)
    gui._report_restart_startup(_Window())
    assert warnings == [("Prompt_Title", "Restart_Timeout_Manual")]


def test_restart_startup_failure_shows_reason_and_manual_guide(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import image_tagger_gui as gui
    import utils

    class _Locale:
        def get_string(self, section, key, **kwargs):
            return key.format(**kwargs) if kwargs else key

    class _Window:
        locale_manager = _Locale()

    warnings = []

    class _MessageBox:
        @staticmethod
        def warning(parent, title, text):
            warnings.append((title, text))

    monkeypatch.setattr(utils, "write_debug_log", lambda *a, **k: None)
    monkeypatch.setattr("PySide6.QtWidgets.QMessageBox", _MessageBox)
    monkeypatch.setattr(gui, "_RESTART_LAUNCH", True)
    monkeypatch.setattr(gui, "_RESTART_OLD_PID", 123)
    monkeypatch.setattr(gui, "_RESTART_WAIT_FAILED", None)
    monkeypatch.setattr(gui, "_PREPARE_RUNTIME_OK", False)
    monkeypatch.setattr(gui, "_PREPARE_FAILURE_REASON", "runtime missing")
    gui._report_restart_startup(_Window())
    assert warnings == [("Prompt_Title", "Restart_Still_Unavailable")]
