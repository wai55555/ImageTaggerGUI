"""Startup GPU prompt routing for DirectML fallback after tagger_engine 0.4.2."""
from __future__ import annotations

import os
from types import SimpleNamespace
from typing import ClassVar

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

_APP = QApplication.instance() or QApplication([])


class _FakeButton:
    def __init__(self, text, role):
        self.text = text
        self.role = role


class _FakeMessageBox:
    instances: ClassVar[list] = []
    Icon = SimpleNamespace(Question=object())
    ButtonRole = SimpleNamespace(
        AcceptRole="accept", RejectRole="reject", DestructiveRole="destroy")

    def __init__(self, parent):
        self.buttons = []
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

    def exec(self):
        self.clicked = self.buttons[0][1]

    def clickedButton(self):
        return self.clicked


class _Locale:
    def get_string(self, section, key, **kwargs):
        if kwargs:
            return key.format(**kwargs)
        return key


class _FakeMW:
    def __init__(self, *, onnx_device: str, gpu_setup_prompt: str = "ask"):
        self.settings = SimpleNamespace(behavior=SimpleNamespace(
            onnx_device=onnx_device, gpu_setup_prompt=gpu_setup_prompt))
        self.locale_manager = _Locale()
        self.started = []
        self.saved = 0

    def _start_gpu_runtime_download(self, kind):
        self.started.append(kind)

    def save_current_config(self):
        self.saved += 1


@pytest.fixture(autouse=True)
def _reset_boxes():
    _FakeMessageBox.instances = []


def _setup(monkeypatch, *, vendor_ids, has_nvidia=False, partial=False):
    from tagger_engine import providers as OP

    import gpu_runtime as GR
    import main_window
    import startup_prompts

    monkeypatch.setattr(main_window, "QMessageBox", _FakeMessageBox)
    monkeypatch.setattr(OP, "enumerate_gpu_vendor_ids", lambda *a, **k: vendor_ids)
    monkeypatch.setattr(OP, "has_nvidia_gpu", lambda *a, **k: has_nvidia)
    monkeypatch.setattr(OP, "gpu_runtime_ready", lambda *a, **k: False)
    monkeypatch.setattr(OP, "gpu_runtime_partial", lambda *a, **k: partial)
    monkeypatch.setattr(GR, "load_component_spec", lambda *a, **k: {
        "schema": 1,
        "directml": {"direct": [{"bytes": 100}], "wheels": []},
    })
    return startup_prompts


@pytest.mark.parametrize("vendor_ids", [None, []])
def test_auto_enumeration_failure_offers_directml_prompt(monkeypatch, vendor_ids):
    startup_prompts = _setup(monkeypatch, vendor_ids=vendor_ids)
    mw = _FakeMW(onnx_device="auto")

    startup_prompts.StartupPrompts(mw)._maybe_prompt_gpu_setup()

    assert len(_FakeMessageBox.instances) == 1
    box = _FakeMessageBox.instances[0]
    assert box.text
    assert mw.started == ["directml"]


@pytest.mark.parametrize("vendor_ids", [None, []])
def test_explicit_directml_offers_prompt_without_vendor_evidence(monkeypatch, vendor_ids):
    startup_prompts = _setup(monkeypatch, vendor_ids=vendor_ids)
    mw = _FakeMW(onnx_device="directml")

    startup_prompts.StartupPrompts(mw)._maybe_prompt_gpu_setup()

    assert len(_FakeMessageBox.instances) == 1
    assert mw.started == ["directml"]


def test_cpu_setting_suppresses_directml_prompt(monkeypatch):
    startup_prompts = _setup(monkeypatch, vendor_ids=None)
    mw = _FakeMW(onnx_device="cpu")

    startup_prompts.StartupPrompts(mw)._maybe_prompt_gpu_setup()

    assert _FakeMessageBox.instances == []
    assert mw.started == []


def test_dismissed_setting_suppresses_directml_prompt(monkeypatch):
    startup_prompts = _setup(monkeypatch, vendor_ids=None, partial=False)
    mw = _FakeMW(onnx_device="auto", gpu_setup_prompt="dismissed")

    startup_prompts.StartupPrompts(mw)._maybe_prompt_gpu_setup()

    assert _FakeMessageBox.instances == []
    assert mw.started == []
