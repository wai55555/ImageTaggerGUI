"""Readable connection-diagnostics report window."""
from __future__ import annotations

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
)


class VlmDiagnosticsReportDialog(QDialog):
    """Show diagnostics in a large, scrollable, read-only text area."""

    def __init__(self, title: str, header: str, text: str, get_string,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        screen = (parent.screen() if parent is not None else None) \
            or QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            max_w = max(320, available.width() - 80)
            max_h = max(240, available.height() - 80)
        else:
            max_w, max_h = 900, 680
        self.setMinimumSize(min(720, max_w), min(520, max_h))
        self.resize(min(900, max_w), min(680, max_h))
        layout = QVBoxLayout(self)
        summary = QLabel(header)
        summary.setWordWrap(True)
        layout.addWidget(summary)
        self.report_edit = QPlainTextEdit()
        self.report_edit.setReadOnly(True)
        self.report_edit.setPlainText(text)
        self.report_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.report_edit.setFont(
            QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        layout.addWidget(self.report_edit, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText(
            get_string("Vlm", "Close_Button"))
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
