"""Searchable model picker for one connection (REQ-P1..P4)."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QLineEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from vlm_models import LiveModel


class VlmModelPickerDialog(QDialog):
    """List one connection's models, grouped by provider prefix when present."""

    MODEL_ROLE = Qt.ItemDataRole.UserRole

    def __init__(self, connection_name: str, provider_id: str,
                 models: list[LiveModel] | tuple[LiveModel, ...],
                 selected_model_id: str, get_string, parent=None):
        super().__init__(parent)
        self._get_string = get_string
        self._provider = provider_id or ""
        self._models = list(models)
        self._selected = str(selected_model_id or "").strip()
        self._chosen = self._selected
        self.setWindowTitle(get_string("Vlm", "ModelPicker_Title",
                                       connection=connection_name))
        self.setMinimumSize(520, 420)
        layout = QVBoxLayout(self)
        self.search = QLineEdit()
        self.search.setPlaceholderText(get_string("Vlm", "ModelPicker_Search"))
        self.search.textChanged.connect(self._apply_filter)
        layout.addWidget(self.search)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.itemDoubleClicked.connect(self._accept_item)
        layout.addWidget(self.tree, 1)
        self.unlisted_label = QLabel()
        self.unlisted_label.setStyleSheet("color: #b45f06;")
        self.unlisted_label.setWordWrap(True)
        self.unlisted_label.setVisible(False)
        layout.addWidget(self.unlisted_label)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(
            get_string("Vlm", "ModelPicker_Select"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(
            get_string("Vlm", "ModelPicker_Cancel"))
        buttons.accepted.connect(self._accept_current)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._build()
        self.search.setFocus()

    def selected_model_id(self) -> str:
        return self._chosen

    def _accept_current(self) -> None:
        """Adopt the current row when OK/Enter is used (single click/keyboard)."""
        item = self.tree.currentItem()
        if item is not None:
            parent = item.parent()
            hidden = item.isHidden() or (parent is not None and parent.isHidden())
            model_id = str(item.data(0, self.MODEL_ROLE) or "").strip()
            if model_id and not hidden:
                self._chosen = model_id
        self.accept()

    @staticmethod
    def _label(model: LiveModel) -> str:
        name = model.display_name or model.model_id
        return f"{name} ({model.model_id})" if name != model.model_id else model.model_id

    def _build(self) -> None:
        self.tree.clear()
        selected_model = next(
            (m for m in self._models if m.model_id == self._selected), None)
        if self._selected:
            label = self._label(selected_model or LiveModel(self._selected, ""))
            if selected_model is None:
                label += " — " + self._get_string("Vlm", "ModelPicker_Unlisted")
                self.unlisted_label.setText(self._get_string(
                    "Vlm", "ModelPicker_Unlisted_Tip"))
                self.unlisted_label.setVisible(True)
            item = QTreeWidgetItem([label])
            item.setData(0, self.MODEL_ROLE, self._selected)
            item.setToolTip(0, self._selected)
            if selected_model is None:
                item.setForeground(0, QBrush(QColor("gray")))
            self.tree.addTopLevelItem(item)
            self._selected_item = item
        groups: dict[str, QTreeWidgetItem] = {}
        for model in self._models:
            if model.model_id == self._selected:
                continue
            prefix = model.model_id.split("/", 1)[0] if "/" in model.model_id else ""
            parent = None
            if prefix:
                parent = groups.get(prefix)
                if parent is None:
                    parent = QTreeWidgetItem([prefix])
                    parent.setFlags(parent.flags() & ~Qt.ItemFlag.ItemIsSelectable)
                    self.tree.addTopLevelItem(parent)
                    groups[prefix] = parent
            item = QTreeWidgetItem([self._label(model)])
            item.setData(0, self.MODEL_ROLE, model.model_id)
            item.setToolTip(0, model.model_id)
            if parent is None:
                self.tree.addTopLevelItem(item)
            else:
                parent.addChild(item)
        self.tree.expandAll()
        if self.tree.topLevelItemCount():
            self.tree.setCurrentItem(self.tree.topLevelItem(0))

    def _apply_filter(self) -> None:
        query = self.search.text().strip().lower()

        def matches(item: QTreeWidgetItem) -> bool:
            model_id = str(item.data(0, self.MODEL_ROLE) or "").lower()
            return not query or query in model_id or query in item.text(0).lower()

        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            if top.childCount() == 0:
                top.setHidden(top is not getattr(self, "_selected_item", None)
                              and not matches(top))
                continue
            visible = 0
            for j in range(top.childCount()):
                child = top.child(j)
                keep = matches(child)
                child.setHidden(not keep)
                visible += int(keep)
            top.setHidden(visible == 0)

    def _accept_item(self, item: QTreeWidgetItem, _column: int = 0) -> None:
        model_id = str(item.data(0, self.MODEL_ROLE) or "").strip()
        if model_id:
            self._chosen = model_id
            self.accept()
