"""Tests for the optional restart prompt after GPU component installation."""
from __future__ import annotations

import os
from types import SimpleNamespace
from typing import ClassVar

import pytest


class _FakeButton:
    def __init__(self, text, role):
        self.text = text
        self.role = role


class _FakeMessageBox:
    instances: ClassVar[list[_FakeMessageBox]] = []
    messages: ClassVar[list[tuple[str, str, str]]] = []
    choose_restart: ClassVar[bool] = False
    Icon = SimpleNamespace(Information=object(), Question=object())
    ButtonRole = SimpleNamespace(AcceptRole="accept", RejectRole="reject")

    def __init__(self, parent):
        self.parent = parent
        self.buttons: list[tuple[str, _FakeButton]] = []
        self.text = ""
        self.default = None
        self.clicked = None
        _FakeMessageBox.instances.append(self)

    def setIcon(self, icon):
        pass

    def setWindowTitle(self, title):
        self.title = title

    def setText(self, text):
        self.text = text

    def addButton(self, text, role):
        button = _FakeButton(text, role)
        self.buttons.append((text, button))
        return button

    def setDefaultButton(self, button):
        self.default = button

    def exec(self):
        self.clicked = self.buttons[0][1] if _FakeMessageBox.choose_restart else self.buttons[1][1]

    def clickedButton(self):
        return self.clicked

    @classmethod
    def information(cls, parent, title, text):
        cls.messages.append(("information", title, text))

    @classmethod
    def warning(cls, parent, title, text):
        cls.messages.append(("warning", title, text))


class _Locale:
    def get_string(self, section, key, **kwargs):
        return key.format(**kwargs) if kwargs else key


class _FakeMW:
    def __init__(self):
        self._is_shutting_down = False
        self.locale_manager = _Locale()
        self.closed = False

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def _reset_messages():
    _FakeMessageBox.instances = []
    _FakeMessageBox.messages = []
    _FakeMessageBox.choose_restart = False


def _setup(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    import main_window
    import startup_prompts

    monkeypatch.setattr(main_window, "QMessageBox", _FakeMessageBox)
    monkeypatch.setattr(startup_prompts, "write_debug_log", lambda *a, **k: None)
    return startup_prompts


def test_restart_now_launches_and_closes_main_window(monkeypatch):
    startup_prompts = _setup(monkeypatch)
    launched = []
    monkeypatch.setattr(startup_prompts.app_restart, "is_restart_launch", lambda: False)
    monkeypatch.setattr(
        startup_prompts.app_restart, "launch_restart",
        lambda **kwargs: launched.append(kwargs) or (4321, "started pid=4321"))
    _FakeMessageBox.choose_restart = True
    mw = _FakeMW()
    prompts = startup_prompts.StartupPrompts(mw)

    prompts._on_gpu_runtime_finished(True)

    assert launched == [{"old_pid": os.getpid()}]
    assert mw.closed is True
    box = _FakeMessageBox.instances[-1]
    assert [text for text, _ in box.buttons] == ["Restart_Now", "Restart_Later"]
    assert box.text == "Download_Done_Restart_Choice"


def test_restart_later_does_not_launch_or_close(monkeypatch):
    startup_prompts = _setup(monkeypatch)
    launched = []
    monkeypatch.setattr(startup_prompts.app_restart, "is_restart_launch", lambda: False)
    monkeypatch.setattr(
        startup_prompts.app_restart, "launch_restart",
        lambda **kwargs: launched.append(kwargs) or (1, "started"))
    mw = _FakeMW()
    prompts = startup_prompts.StartupPrompts(mw)

    prompts._on_gpu_runtime_finished(True)

    assert launched == []
    assert mw.closed is False


def test_restart_launch_failure_warns_without_closing(monkeypatch):
    startup_prompts = _setup(monkeypatch)
    monkeypatch.setattr(startup_prompts.app_restart, "is_restart_launch", lambda: False)
    monkeypatch.setattr(
        startup_prompts.app_restart, "launch_restart",
        lambda **kwargs: (None, "failed: OSError"))
    _FakeMessageBox.choose_restart = True
    mw = _FakeMW()
    prompts = startup_prompts.StartupPrompts(mw)

    prompts._on_gpu_runtime_finished(True)

    assert mw.closed is False
    assert _FakeMessageBox.messages == [("warning", "Prompt_Title", "Restart_Failed_Manual")]


def test_restarted_process_does_not_offer_restart_again(monkeypatch):
    startup_prompts = _setup(monkeypatch)
    launched = []
    monkeypatch.setattr(startup_prompts.app_restart, "is_restart_launch", lambda: True)
    monkeypatch.setattr(
        startup_prompts.app_restart, "launch_restart",
        lambda **kwargs: launched.append(kwargs) or (1, "started"))
    mw = _FakeMW()
    prompts = startup_prompts.StartupPrompts(mw)

    prompts._on_gpu_runtime_finished(True)

    assert launched == []
    assert mw.closed is False
    assert _FakeMessageBox.messages == [("information", "Prompt_Title", "Restart_Manual_Guide")]
