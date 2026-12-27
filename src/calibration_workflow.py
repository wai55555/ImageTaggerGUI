"""Owns the calibration worker thread and progress dialog."""
from __future__ import annotations

import copy
import time
from typing import Any

from PySide6.QtCore import QObject, Qt, QThread, Signal

from calibration_worker import CalibrationWorker
from utils import write_debug_log


class CalibrationWorkflow(QObject):
    progress = Signal(str)
    finished = Signal(object)

    def __init__(self, mw: Any) -> None:
        super().__init__(mw if isinstance(mw, QObject) else None)
        self.mw: Any = mw
        self._thread: QThread | None = None
        self._worker: CalibrationWorker | None = None
        self._progress_dialog: Any = None
        self._show_progress = False

    def is_running(self) -> bool:
        return bool(self._thread is not None and self._thread.isRunning())

    def _get_string(self, key: str, **kwargs: Any) -> str:
        return self.mw.locale_manager.get_string("Calibration", key, **kwargs)

    def _format_progress(self, phase: str, info: Any) -> str:
        data = info if isinstance(info, dict) else {}
        try:
            if phase == "material":
                return self._get_string("Progress_Material")
            if phase == "material_done":
                return self._get_string(
                    "Progress_Material_Done", seconds=float(data.get("seconds", 0.0)))
            if phase == "measure":
                return self._get_string(
                    "Progress_Measure", batch=data.get("batch", "?"),
                    workers=data.get("workers", "?"))
            if phase == "verify":
                return self._get_string(
                    "Progress_Verifying", batch=data.get("batch", "?"),
                    workers=data.get("workers", "?"))
            if phase == "cancelling":
                return self._get_string("Progress_Cancelling")
        except Exception:  # noqa: BLE001, S110 - fall back to generic progress label
            pass
        return self._get_string("Status_Running")

    def start(
        self,
        *,
        material_mode: str,
        real_dir: str | None = None,
        show_progress_dialog: bool = True,
    ) -> bool:
        if self.is_running():
            write_debug_log("CalibrationWorkflow.start ignored: calibration already running")
            return False
        snapshot = copy.deepcopy(self.mw.settings)
        thread = QThread()
        worker = CalibrationWorker(
            snapshot, material_mode=material_mode, real_dir=real_dir)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_worker_progress)
        worker.finished.connect(self._on_worker_finished)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._on_thread_finished)
        self._thread = thread
        self._worker = worker
        self._show_progress = bool(show_progress_dialog)
        if self._show_progress:
            self._open_progress_dialog()
        thread.start()
        return True

    def _open_progress_dialog(self) -> None:
        from PySide6.QtWidgets import QProgressDialog, QWidget

        parent = self.mw if isinstance(self.mw, QWidget) else None
        dialog = QProgressDialog(
            self._get_string("Progress_Material"),
            self._get_string("Progress_Cancel"),
            0, 0, parent,
        )
        dialog.setWindowTitle(self._get_string("Window_Title"))
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.canceled.connect(self.cancel)
        dialog.show()
        self._progress_dialog = dialog

    def _close_progress_dialog(self) -> None:
        dialog = self._progress_dialog
        self._progress_dialog = None
        if dialog is None:
            return
        try:
            dialog.blockSignals(True)
            dialog.close()
            dialog.deleteLater()
        except RuntimeError:
            pass

    def _on_worker_progress(self, phase: str, info: Any) -> None:
        text = self._format_progress(phase, info)
        if self._progress_dialog is not None:
            try:
                self._progress_dialog.setLabelText(text)
            except RuntimeError:
                self._progress_dialog = None
        self.progress.emit(text)

    def _on_worker_finished(self, result: Any) -> None:
        self._close_progress_dialog()
        self.finished.emit(result)

    def _on_thread_finished(self) -> None:
        finished_thread = self.sender()
        if self._thread is not None and self._thread is finished_thread:
            self._thread.deleteLater()
            self._thread = None
            self._worker = None
        elif finished_thread is not None and finished_thread is not self._thread:
            finished_thread.deleteLater()

    def cancel(self) -> None:
        worker = self._worker
        if worker is None:
            return
        worker.stop()
        if self._progress_dialog is not None:
            try:
                self._progress_dialog.setLabelText(self._get_string("Progress_Cancelling"))
            except RuntimeError:
                self._progress_dialog = None
        self.progress.emit(self._get_string("Progress_Cancelling"))

    def stop_all(self, timeout: float = 5.0) -> None:
        self._close_progress_dialog()
        worker = self._worker
        thread = self._thread
        if worker is not None:
            worker.stop()
        if thread is not None and thread.isRunning():
            thread.quit()
            deadline = time.monotonic() + timeout
            while thread.isRunning() and time.monotonic() < deadline:
                thread.wait(50)
            if thread.isRunning():
                write_debug_log(
                    "CalibrationWorkflow.stop_all: calibration worker did not stop in time; "
                    "detaching thread")
                try:
                    import worker_host

                    worker_host.detach_running_thread(thread, worker)
                except Exception:  # noqa: BLE001, S110 - best-effort detach
                    pass
        self._thread = None
        self._worker = None
