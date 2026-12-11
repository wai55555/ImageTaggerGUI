"""VLM prompt preview / custom-prompt editor."""
from __future__ import annotations

from collections.abc import Callable

from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

import vlm_profiles
from vlm_prompt_preview import PromptPreview


class VlmPromptPreviewDialog(QDialog):
    """Show effective prompts and routing metadata without making a request."""

    _SETTING_VALUE_PREFIXES = {
        "prompt_mode": "Opt_PromptMode",
        "language": "Opt_Language",
        "detail_level": "Opt_Detail",
        "sentence_mode": "Opt_Sentence",
        "character_name_mode": "Opt_CharName",
        "markdown": "Opt_Markdown",
        "image_format": "PromptPreview_ImageFormat",
    }

    def __init__(self, preview: PromptPreview, get_string: Callable[..., str],
                 parent: QWidget | None = None, *,
                 on_save: Callable[[str | None, str, str, str], str | None] | None = None,
                 on_delete: Callable[[str], bool] | None = None,
                 custom_prompts: list[dict] | None = None,
                 selected_prompt_id: str = ""):
        super().__init__(parent)
        self.preview = preview
        self._t = get_string
        self._on_save = on_save
        self._on_delete = on_delete
        self._custom_prompts = [dict(p) for p in (custom_prompts or [])]
        self._selected_prompt_id = str(selected_prompt_id or "")
        self.setWindowTitle(self._t("Vlm", "PromptPreview_Title"))
        self.setMinimumSize(420, 360)
        screen = QGuiApplication.primaryScreen()
        available = screen.availableGeometry() if screen is not None else None
        if available is None:
            width, height = 760, 680
        else:
            width = max(420, min(760, int(available.width() * 0.90)))
            height = max(400, min(680, int(available.height() * 0.85)))
        self.resize(width, height)
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        body = QVBoxLayout(content)

        note = QLabel(self._t("Vlm", "PromptPreview_Note"))
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")
        body.addWidget(note)
        if self._on_save is not None:
            edit_note = QLabel(self._t("Vlm", "PromptPreview_EditNote"))
            edit_note.setWordWrap(True)
            body.addWidget(edit_note)
            self._build_preset_group(body)

        summary = QGroupBox(self._t("Vlm", "PromptPreview_Summary"))
        summary_form = QFormLayout(summary)
        summary_form.addRow(
            self._t("Vlm", "PromptPreview_Profile"),
            QLabel(self.preview.profile_id or self._t("Vlm", "PromptPreview_Default")),
        )
        body.addWidget(summary)

        system_group = QGroupBox(self._t("Vlm", "PromptPreview_SystemPrompt"))
        system_layout = QVBoxLayout(system_group)
        self.system_edit = self._prompt_edit(self.preview.system_prompt)
        self.system_prompt_edit = self.system_edit
        system_layout.addWidget(self.system_edit)
        if self.preview.custom_system_prompt_active:
            custom_note = QLabel(self._t("Vlm", "PromptPreview_CustomOverride"))
            custom_note.setWordWrap(True)
            custom_note.setStyleSheet("color: gray;")
            system_layout.addWidget(custom_note)
        system_layout.addWidget(self._copy_button(
            self._t("Vlm", "PromptPreview_CopySystem"),
            lambda: self.system_edit.toPlainText()))
        body.addWidget(system_group)

        user_group = QGroupBox(self._t("Vlm", "PromptPreview_UserPrompt"))
        user_layout = QVBoxLayout(user_group)
        self.user_edit = self._prompt_edit(self.preview.user_prompt)
        self.user_prompt_edit = self.user_edit
        user_layout.addWidget(self.user_edit)
        user_layout.addWidget(self._copy_button(
            self._t("Vlm", "PromptPreview_CopyUser"),
            lambda: self.user_edit.toPlainText()))
        body.addWidget(user_group)

        settings_group = QGroupBox(self._t("Vlm", "PromptPreview_Destinations"))
        settings_form = QFormLayout(settings_group)
        for item in self.preview.settings:
            name = self._t("Vlm", f"PromptPreview_Setting_{item.name}")
            value = self._localized_setting_value(item.name, item.value)
            destination = self._t("Vlm", f"PromptPreview_Destination_{item.destination}")
            if item.overridden:
                value = f"{value} ({self._t('Vlm', 'PromptPreview_Overridden')})"
            elif item.ignored_by_mode:
                value = f"{value} ({self._t('Vlm', 'PromptPreview_IgnoredByMode')})"
            settings_form.addRow(name, QLabel(f"{value}  [{destination}]"))
        body.addWidget(settings_group)

        route_group = QGroupBox(self._t("Vlm", "PromptPreview_Routes"))
        route_layout = QVBoxLayout(route_group)
        route_note = QLabel(self._t("Vlm", "PromptPreview_Routes_Note"))
        route_note.setWordWrap(True)
        route_note.setStyleSheet("color: gray;")
        route_layout.addWidget(route_note)
        if self.preview.routes:
            for route in self.preview.routes:
                label = QLabel(self._t(
                    "Vlm", "PromptPreview_Route",
                    connection=route.connection_name or self._t("Vlm", "PromptPreview_Unknown"),
                    model=route.model_id or self._t("Vlm", "PromptPreview_Unset"),
                    protocol=route.protocol or self._t("Vlm", "PromptPreview_Unknown"),
                ))
                label.setWordWrap(True)
                route_layout.addWidget(label)
        else:
            route_layout.addWidget(QLabel(self._t("Vlm", "PromptPreview_NoRoutes")))
        for placement in self.preview.placements:
            fallback = ""
            if placement.fallback_protocol:
                # 先頭に空白を入れて、直前の max-token 欄と続けて表示されないようにする。
                fallback = " " + self._t(
                    "Vlm", "PromptPreview_Fallback",
                    protocol=placement.fallback_protocol,
                )
            label = QLabel(self._t(
                "Vlm", "PromptPreview_Placement",
                protocol=placement.protocol,
                system=placement.system_field,
                user=placement.user_field,
                max_tokens=placement.max_tokens_field,
                fallback=fallback,
            ))
            label.setWordWrap(True)
            route_layout.addWidget(label)
        body.addWidget(route_group)

        copy_all = QPushButton(self._t("Vlm", "PromptPreview_CopyAll"))
        copy_all.clicked.connect(lambda: QGuiApplication.clipboard().setText(
            f"{self._t('Vlm', 'PromptPreview_SystemPrompt')}:\n{self.system_edit.toPlainText()}\n\n"
            f"{self._t('Vlm', 'PromptPreview_UserPrompt')}:\n{self.user_edit.toPlainText()}"))
        body.addWidget(copy_all)
        body.addStretch(1)
        scroll.setWidget(content)
        root.addWidget(scroll, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        if self._on_save is not None:
            save_btn = buttons.addButton(
                self._t("Vlm", "PromptPreview_SaveCustom"),
                QDialogButtonBox.ButtonRole.AcceptRole)
            save_btn.clicked.connect(self._save_custom_prompts)
        root.addWidget(buttons)
        if self._on_save is not None and self._current_preset() is not None:
            # Initial selection must show the preset's raw text, not the rendered
            # preview system prompt (which can hide an empty system field).
            self._on_preset_changed()

    def _build_preset_group(self, body: QVBoxLayout) -> None:
        group = QGroupBox(self._t("Vlm", "Settings_CustomPrompts"))
        form = QFormLayout(group)
        row = QHBoxLayout()
        self.preset_combo = QComboBox()
        row.addWidget(self.preset_combo, 1)
        self.preset_new_btn = QPushButton(self._t("Vlm", "CustomPrompt_New"))
        self.preset_delete_btn = QPushButton(self._t("Vlm", "CustomPrompt_Delete"))
        row.addWidget(self.preset_new_btn)
        row.addWidget(self.preset_delete_btn)
        form.addRow(self._t("Vlm", "Settings_CustomPrompts"), row)
        self.preset_name_edit = QLineEdit()
        form.addRow(self._t("Vlm", "CustomPrompt_Name"), self.preset_name_edit)
        self.save_status = QLabel()
        self.save_status.setStyleSheet("color: gray;")
        form.addRow("", self.save_status)
        body.addWidget(group)
        self.preset_new_btn.clicked.connect(self._new_preset)
        self.preset_delete_btn.clicked.connect(self._delete_preset)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        self._reload_preset_combo(self._selected_prompt_id)
        selected = self._current_preset()
        self.preset_name_edit.setText(
            selected["name"] if selected is not None
            else self._t("Vlm", "CustomPrompt_DefaultName"))

    def _reload_preset_combo(self, select_id: str = "") -> None:
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        if not select_id:
            self.preset_combo.addItem(
                self._t("Vlm", "CustomPrompt_New"), "")
        for preset in self._custom_prompts:
            self.preset_combo.addItem(preset["name"], preset["id"])
        index = self.preset_combo.findData(select_id) if select_id else 0
        self.preset_combo.setCurrentIndex(max(index, 0))
        self.preset_combo.blockSignals(False)
        self.preset_delete_btn.setEnabled(bool(self.preset_combo.currentData()))

    def _current_preset(self) -> dict | None:
        pid = self.preset_combo.currentData()
        if not pid:
            return None
        return next((p for p in self._custom_prompts if p["id"] == pid), None)

    def _on_preset_changed(self) -> None:
        preset = self._current_preset()
        self.preset_delete_btn.setEnabled(preset is not None)
        if preset is None:
            self.preset_name_edit.setText(self._default_preset_name())
            self.system_edit.clear()
            self.user_edit.clear()
            self.save_status.setText("")
            return
        self.preset_name_edit.setText(preset["name"])
        self.system_edit.setPlainText(preset["system_prompt"])
        self.user_edit.setPlainText(preset["user_prompt"])
        self.save_status.setText("")

    def _default_preset_name(self) -> str:
        base = self._t("Vlm", "CustomPrompt_DefaultName")
        names = {str(p.get("name", "")) for p in self._custom_prompts}
        index = 1
        while f"{base} {index}" in names:
            index += 1
        return f"{base} {index}"

    def _new_preset(self) -> None:
        pid = vlm_profiles.new_custom_prompt_id()
        name = self._default_preset_name()
        self._custom_prompts.append({
            "id": pid, "name": name, "system_prompt": "", "user_prompt": ""})
        self._reload_preset_combo(pid)
        self.preset_name_edit.setText(name)
        self.system_edit.clear()
        self.user_edit.clear()
        self.save_status.setText("")

    def _delete_preset(self) -> None:
        preset = self._current_preset()
        if preset is None or self._on_delete is None:
            return
        if QMessageBox.question(
                self, self._t("Vlm", "Settings_CustomPrompts"),
                self._t("Vlm", "CustomPrompt_Delete_Confirm")) != QMessageBox.StandardButton.Yes:
            return
        if not self._on_delete(preset["id"]):
            return
        self._custom_prompts = [p for p in self._custom_prompts
                                if p["id"] != preset["id"]]
        next_id = self._custom_prompts[0]["id"] if self._custom_prompts else ""
        self._reload_preset_combo(next_id)
        self._on_preset_changed()

    def _localized_setting_value(self, name: str, value: str | None) -> str:
        if value is None:
            return self._t("Vlm", "PromptPreview_ProviderDefault")
        prefix = self._SETTING_VALUE_PREFIXES.get(name)
        if prefix is None:
            return value
        key = f"{prefix}_{value}"
        try:
            localized = self._t("Vlm", key)
        except (KeyError, TypeError, ValueError):
            return value
        # LocaleManager returns the key itself when a section/key is unavailable.
        return value if not localized or localized == key else localized

    @staticmethod
    def _prompt_edit(text: str) -> QPlainTextEdit:
        edit = QPlainTextEdit()
        edit.setReadOnly(False)
        edit.setPlainText(text)
        edit.setMinimumHeight(100)
        edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        return edit

    @staticmethod
    def _copy_button(label: str, get_text) -> QPushButton:
        button = QPushButton(label)
        button.clicked.connect(lambda: QGuiApplication.clipboard().setText(get_text()))
        return button

    def _save_custom_prompts(self) -> None:
        """Create/update the selected custom prompt and keep the dialog open."""
        if self._on_save is None:
            return
        preset = self._current_preset()
        if (preset is None
                and not self.system_edit.toPlainText().strip()
                and not self.user_edit.toPlainText().strip()):
            # Deleting the last preset leaves an empty editor. Do not turn a
            # subsequent Save into a new empty preset.
            return
        name = self.preset_name_edit.text().strip() or self._t(
            "Vlm", "CustomPrompt_DefaultName")
        saved_id = self._on_save(
            preset["id"] if preset is not None else None,
            name, self.system_edit.toPlainText(), self.user_edit.toPlainText())
        if not saved_id:
            return
        entry = {"id": saved_id, "name": name,
                 "system_prompt": self.system_edit.toPlainText(),
                 "user_prompt": self.user_edit.toPlainText()}
        replaced = False
        for index, item in enumerate(self._custom_prompts):
            if item["id"] == saved_id:
                self._custom_prompts[index] = entry
                replaced = True
                break
        if not replaced and preset is not None:
            # The parent may assign a fresh id to a preset created in this dialog.
            # Replace the local entry instead of leaving a duplicate.
            for index, item in enumerate(self._custom_prompts):
                if item["id"] == preset["id"]:
                    self._custom_prompts[index] = entry
                    replaced = True
                    break
        if not replaced:
            self._custom_prompts.append(entry)
        self._reload_preset_combo(saved_id)
        self.save_status.setText(self._t("Vlm", "CustomPrompt_Saved"))
