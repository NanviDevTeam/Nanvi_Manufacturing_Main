"""Background jobs: every long task runs in a QThread so the UI never freezes."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot

log = logging.getLogger(__name__)


class JobCancelled(Exception):
    pass


class Worker(QObject):
    """Runs ``fn(*args, progress=..., cancelled=...)`` in a worker thread."""

    progress = Signal(int)
    finished = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, fn: Callable[..., Any], *args: Any) -> None:
        super().__init__()
        self._fn = fn
        self._args = args
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    @Slot()
    def run(self) -> None:
        try:
            result = self._fn(*self._args, progress=self.progress.emit, cancelled=lambda: self._cancel)
        except Exception as exc:  # noqa: BLE001 - every failure is reported to the UI
            if self._cancel or type(exc).__name__ in ("ImportCancelled", "JobCancelled"):
                self.cancelled.emit()
            elif type(exc).__name__ in ("NotReadable", "InputError"):  # expected; the window offers a way on
                log.debug("Job stopped", exc_info=True)
                self.failed.emit(f"{type(exc).__name__}: {exc}")
            else:
                log.exception("Background job failed")
                self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.finished.emit(result)


class _Relay(QObject):
    """Lives in the GUI thread and calls plain functions there.

    A lambda or local function connected straight to a worker signal runs in the WORKER thread; opening a
    message box from there corrupts memory and closes the whole program.
    """

    def __init__(self, on_finished, on_failed, on_cancelled) -> None:
        super().__init__()
        self._finished, self._failed, self._cancelled = on_finished, on_failed, on_cancelled

    @Slot(object)
    def finished(self, result: object) -> None:
        self._finished(result)

    @Slot(str)
    def failed(self, message: str) -> None:
        self._failed(message)

    @Slot()
    def cancelled(self) -> None:
        self._cancelled()


class Job:
    """Owns a thread + worker pair and cleans both up when done.  Create it in the GUI thread."""

    def __init__(self, fn: Callable[..., Any], *args: Any) -> None:
        self.thread = QThread()
        self.worker = Worker(fn, *args)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        for sig in (self.worker.finished, self.worker.failed, self.worker.cancelled):
            sig.connect(self.thread.quit)
        self.thread.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)

    def when_done(self, on_finished, on_failed, on_cancelled) -> None:
        """The functions to call, always in the GUI thread."""
        self._relay = _Relay(on_finished, on_failed, on_cancelled)
        self.worker.finished.connect(self._relay.finished, Qt.QueuedConnection)
        self.worker.failed.connect(self._relay.failed, Qt.QueuedConnection)
        self.worker.cancelled.connect(self._relay.cancelled, Qt.QueuedConnection)

    def start(self) -> None:
        self.thread.start()

    def cancel(self) -> None:
        self.worker.cancel()
