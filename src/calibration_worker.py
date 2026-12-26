"""Qt worker that runs calibration off the GUI thread."""
from __future__ import annotations

import threading
from typing import Any

from PySide6.QtCore import QObject, Signal, Slot

from utils import write_debug_log


class CalibrationWorker(QObject):
    progress = Signal(str, object)
    finished = Signal(object)

    def __init__(self, settings: Any, *, material_mode: str = "charts",
                 real_dir: str | None = None) -> None:
        super().__init__()
        self._settings = settings
        self._material_mode = material_mode
        self._real_dir = real_dir
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def is_stopped(self) -> bool:
        return self._stop_event.is_set()

    @Slot()
    def run(self) -> None:
        result: dict[str, Any]
        try:
            import calibration_core

            run_result = calibration_core.run_calibration(
                self._settings,
                material_mode=self._material_mode,
                real_dir=self._real_dir,
                cancel_checker=self.is_stopped,
                progress_callback=lambda phase, info: self.progress.emit(phase, info),
            )
            result = run_result.as_dict()
        except Exception as exc:  # noqa: BLE001 - always emit one terminal result
            write_debug_log(f"CalibrationWorker: unexpected failure: {exc!r}")
            result = {
                "status": "failed",
                "reason": "exception",
                "payload": None,
                "material_elapsed_s": 0.0,
                "measurement_elapsed_s": 0.0,
                "problems": [f"{type(exc).__name__}: {exc}"],
                "storage_action": "",
            }
        self.finished.emit(result)
