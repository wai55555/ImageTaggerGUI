from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QKeyEvent, QWheelEvent
from PySide6.QtWidgets import QLineEdit, QListWidget, QWidget

from utils import GetString, default_get_string_fallback, write_debug_log


class PathLineEdit(QLineEdit):
    # ... (class is unchanged) ...
    folder_dropped = Signal(str)
    def __init__(self, parent: QWidget | None = None, get_string: GetString | None = None):
        super().__init__(parent)
        self.get_string: GetString = get_string if get_string else default_get_string_fallback
        self.setAcceptDrops(True)
    def _accepted_folder(self, event) -> str | None:
        """ドロップを受け入れるフォルダパスを返す（受理と drop で同じ規則を使う）。

        REQ-8B.3 / R9-5: 受理条件と drop の条件を 1 箇所に揃える。
        - ローカルファイル URL がちょうど 1 件だけ
        - フォルダ、または対応画像／`.txt`（その親フォルダを対象にする）
        非ローカル URL（http 等）は受け入れない（R2-5: CWD を読み込まない）。
        """
        if not event.mimeData().hasUrls():
            return None
        urls = event.mimeData().urls()
        if len(urls) != 1 or not urls[0].isLocalFile():
            return None
        raw = urls[0].toLocalFile()
        if not raw:
            return None
        path = Path(raw)
        # パス欄はフォルダだけを表せる（画像や .txt を落としても親フォルダへ
        # 読み替えない。ウィンドウ側の D&D とは受理集合が違うことが仕様）。
        if path.is_dir():
            return str(path)
        return None

    def dragEnterEvent(self, event: QDragEnterEvent):
        if self._accepted_folder(event) is not None:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent):
        folder = self._accepted_folder(event)
        if folder is None:
            event.ignore()
            return
        self.setText(folder)
        self.folder_dropped.emit(folder)
        event.acceptProposedAction()


class TagListWidget(QListWidget):
    """A QListWidget that supports keyboard selection and Ctrl + wheel navigation."""
    def __init__(self, parent: QWidget | None = None, get_string: GetString | None = None):
        super().__init__(parent)
        self.get_string: GetString = get_string if get_string else default_get_string_fallback

    def keyPressEvent(self, event: QKeyEvent):
        key = event.key()
        
        if key in (Qt.Key.Key_Up, Qt.Key.Key_W, Qt.Key.Key_A, Qt.Key.Key_H, Qt.Key.Key_K, Qt.Key.Key_Left):
            current = self.currentRow()
            if current == -1 and self.count() > 0:
                # REQ-8B.6 / R4-12: 無選択のときの Up は、Down と同じく先頭行を選ぶ
                # （以前は何もせずイベントだけを飲んでいた）。
                self.setCurrentRow(0)
                self.itemClicked.emit(self.currentItem())
                self.scrollToItem(self.currentItem())
            elif current > 0:
                self.setCurrentRow(current - 1)
                self.itemClicked.emit(self.currentItem())
                self.scrollToItem(self.currentItem())
                write_debug_log(str(self.get_string("CustomWidgets", "Image_List_Key_Up")), self.get_string)
        
        elif key in (Qt.Key.Key_Down, Qt.Key.Key_S, Qt.Key.Key_D, Qt.Key.Key_J, Qt.Key.Key_L, Qt.Key.Key_Right):
            current = self.currentRow()
            if current < self.count() - 1:
                self.setCurrentRow(current + 1)
                self.itemClicked.emit(self.currentItem())
                self.scrollToItem(self.currentItem())
                write_debug_log(str(self.get_string("CustomWidgets", "Image_List_Key_Down")), self.get_string)
        
        else:
            super().keyPressEvent(event)

    def wheelEvent(self, event: QWheelEvent):
        """
        Overrides the default wheel event.
        - With Ctrl key: Navigates to the previous/next image.
        - Without Ctrl key: Performs the standard list scrolling.
        """
        # --- MODIFIED: Use bitwise AND for a more robust check ---
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = event.angleDelta().y()
            current = self.currentRow()

            if delta > 0:
                if current > 0:
                    self.setCurrentRow(current - 1)
                    self.itemClicked.emit(self.currentItem())
                    self.scrollToItem(self.currentItem())
            elif delta < 0:
                if current < self.count() - 1:
                    self.setCurrentRow(current + 1)
                    self.itemClicked.emit(self.currentItem())
                    self.scrollToItem(self.currentItem())
            
            event.accept()
        else:
            super().wheelEvent(event)
