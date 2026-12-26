"""Calibration settings dialog (material choice, saved result, recalibrate/delete)."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class CalibrationDialog(QDialog):
    """Non-modal calibration panel reached from the tagger settings row."""

    def __init__(
        self,
        parent: QWidget | None,
        *,
        get_string: Callable[..., str],
        settings: Any,
        on_calibrate: Callable[[str, str | None], None],
        on_delete: Callable[[], None],
        status_provider: Callable[[], Any] | None = None,
    ) -> None:
        super().__init__(parent)
        self._get_string = get_string
        self._settings = settings
        self._on_calibrate = on_calibrate
        self._on_delete = on_delete
        self._status_provider = status_provider
        self._running = False
        self._last_payload_present = False

        self.setWindowTitle(get_string("Calibration", "Window_Title"))
        self.setModal(False)

        layout = QVBoxLayout(self)
        description = QLabel(get_string("Calibration", "Description"))
        description.setWordWrap(True)
        layout.addWidget(description)

        material_group = QGroupBox(get_string("Calibration", "Material_Label"))
        material_layout = QVBoxLayout(material_group)
        self.material_combo = QComboBox()
        self.material_combo.addItem(get_string("Calibration", "Material_Charts"), "charts")
        self.material_combo.addItem(get_string("Calibration", "Material_Real"), "real")
        self.material_combo.currentIndexChanged.connect(self._update_material_controls)
        material_layout.addWidget(self.material_combo)

        self.real_dir_row = QWidget()
        real_row_layout = QHBoxLayout(self.real_dir_row)
        real_row_layout.setContentsMargins(0, 0, 0, 0)
        real_row_layout.addWidget(QLabel(get_string("Calibration", "Real_Folder_Label")))
        self.real_dir_line = QLineEdit(str(getattr(settings.paths, "input_dir", "")))
        self.real_dir_line.setPlaceholderText(get_string("Calibration", "Real_Folder_Placeholder"))
        real_row_layout.addWidget(self.real_dir_line, 1)
        self.browse_button = QPushButton(get_string("Calibration", "Browse_Button"))
        self.browse_button.clicked.connect(self._browse_real_dir)
        real_row_layout.addWidget(self.browse_button)
        material_layout.addWidget(self.real_dir_row)
        layout.addWidget(material_group)

        saved_group = QGroupBox(get_string("Calibration", "Saved_Group"))
        saved_layout = QVBoxLayout(saved_group)
        self.saved_status_label = QLabel()
        self.saved_status_label.setWordWrap(True)
        saved_layout.addWidget(self.saved_status_label)
        layout.addWidget(saved_group)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        buttons = QHBoxLayout()
        self.calibrate_button = QPushButton(get_string("Calibration", "Calibrate_Button"))
        self.calibrate_button.clicked.connect(self._handle_calibrate)
        self.delete_button = QPushButton(get_string("Calibration", "Delete_Button"))
        self.delete_button.clicked.connect(self._handle_delete)
        self.close_button = QPushButton(get_string("Calibration", "Close_Button"))
        self.close_button.clicked.connect(self.close)
        buttons.addWidget(self.calibrate_button)
        buttons.addWidget(self.delete_button)
        buttons.addStretch(1)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)

        self._update_material_controls()
        self.refresh_saved_status()

    def _update_material_controls(self) -> None:
        is_real = self.material_combo.currentData() == "real"
        self.real_dir_row.setVisible(is_real)
        enabled = is_real and not self._running
        self.real_dir_line.setEnabled(enabled)
        self.browse_button.setEnabled(enabled)

    def _browse_real_dir(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            self._get_string("Calibration", "Select_Real_Folder_Title"),
            self.real_dir_line.text() or "",
        )
        if selected:
            self.real_dir_line.setText(selected)

    def current_material(self) -> tuple[str, str | None]:
        mode = str(self.material_combo.currentData() or "charts")
        if mode == "real":
            text = self.real_dir_line.text().strip()
            return mode, (text or None)
        return mode, None

    def set_running(self, running: bool) -> None:
        self._running = bool(running)
        enabled = not self._running
        self.material_combo.setEnabled(enabled)
        self.calibrate_button.setEnabled(enabled)
        self.delete_button.setEnabled(enabled and self._last_payload_present)
        self._update_material_controls()
        if self._running:
            self.status_label.setText(self._get_string("Calibration", "Status_Running"))

    def set_status(self, text: str) -> None:
        self.status_label.setText(str(text))

    def refresh_saved_status(self) -> None:
        status = None
        if self._status_provider is not None:
            try:
                status = self._status_provider()
            except Exception as exc:  # noqa: BLE001 - keep dialog usable
                status = None
                self.saved_status_label.setText(
                    self._get_string("Calibration", "Saved_Unreadable", reasons=str(exc)))
        kind = getattr(status, "status", "none") if status is not None else "none"
        self._last_payload_present = kind in ("valid", "invalid")
        if kind == "valid":
            self.saved_status_label.setText(self._get_string(
                "Calibration", "Saved_Valid",
                batch=getattr(status, "batch", "?"),
                workers=getattr(status, "workers", "?"),
                material_source=getattr(status, "material_source", "?"),
                provider=getattr(status, "provider", "?"),
            ))
            self.calibrate_button.setText(self._get_string("Calibration", "Recalibrate_Button"))
            self.delete_button.setEnabled(not self._running)
        elif kind == "invalid":
            reasons = "; ".join(getattr(status, "problems", ()) or ("invalid",))
            self.saved_status_label.setText(
                self._get_string("Calibration", "Saved_Invalid", reasons=reasons))
            self.calibrate_button.setText(self._get_string("Calibration", "Recalibrate_Button"))
            self.delete_button.setEnabled(not self._running)
        else:
            self.saved_status_label.setText(self._get_string("Calibration", "Saved_None"))
            self.calibrate_button.setText(self._get_string("Calibration", "Calibrate_Button"))
            self.delete_button.setEnabled(False)

    def _handle_calibrate(self) -> None:
        mode, real_dir = self.current_material()
        if mode == "real":
            if real_dir is None:
                self.status_label.setText(
                    self._get_string("Calibration", "Error_Real_Folder_Required"))
                return
            try:
                is_dir = Path(real_dir).is_dir()
            except OSError as exc:
                self.status_label.setText(self._get_string(
                    "Calibration", "Error_Real_Folder_Check_Failed", reason=str(exc)))
                return
            if not is_dir:
                self.status_label.setText(
                    self._get_string("Calibration", "Error_Real_Folder_Not_Found"))
                return
        self._on_calibrate(mode, real_dir)

    def _handle_delete(self) -> None:
        self._on_delete()
        self.refresh_saved_status()
