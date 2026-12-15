"""
Background execution helper for long-running computations in napari-TRACE.

Uses ``napari.qt.threading.create_worker`` with a cancellable Qt progress dialog
in interactive desktop sessions so heavy tasks (fluorescence quantification,
nuclear foci counting, harmonization, auto-tracking) do not freeze the UI.
Automatically runs synchronously under ``QT_QPA_PLATFORM=offscreen`` or
``CURATOR_SYNC_WORKERS=1`` so automated tests remain deterministic.
"""

from __future__ import annotations

import os
from typing import Any, Callable

from .log import get_logger

_log = get_logger("workers")
_ACTIVE_WORKERS: list[Any] = []


def _should_run_sync() -> bool:
    if os.environ.get("CURATOR_SYNC_WORKERS", "").strip() in ("1", "true", "yes"):
        return True
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() in ("offscreen", "minimal"):
        return True
    try:
        from qtpy.QtWidgets import QApplication
        if QApplication.instance() is None:
            return True
    except Exception:
        return True
    return False


def run_in_background(fn: Callable,
                      *args,
                      title: str = "Running...",
                      on_done: Callable[[Any], None] | None = None,
                      on_error: Callable[[Exception], None] | None = None,
                      parent=None,
                      **kwargs):
    """Run ``fn(*args, **kwargs)`` off the Qt main thread when interactive.

    Returns the result directly in sync/offscreen mode, or the napari worker
    object in async GUI mode.
    """
    if _should_run_sync():
        try:
            res = fn(*args, **kwargs)
        except Exception as exc:
            _log.exception("Worker task '%s' failed", title)
            if on_error is not None:
                on_error(exc)
                return None
            raise
        if on_done is not None:
            on_done(res)
        return res

    from napari.qt.threading import create_worker
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QProgressDialog

    dlg = QProgressDialog(title, "Cancel", 0, 0, parent)
    dlg.setWindowTitle("napari-TRACE")
    dlg.setWindowModality(Qt.NonModal)
    dlg.setMinimumDuration(200)
    dlg.show()

    cancelled = {"flag": False}
    worker = create_worker(fn, *args, **kwargs)
    _ACTIVE_WORKERS.append(worker)

    def _cleanup():
        try:
            dlg.close()
        except Exception:
            pass
        if worker in _ACTIVE_WORKERS:
            _ACTIVE_WORKERS.remove(worker)

    def _on_cancel():
        cancelled["flag"] = True
        try:
            worker.quit()
        except Exception:
            pass
        _cleanup()

    def _on_returned(res):
        _cleanup()
        if not cancelled["flag"] and on_done is not None:
            on_done(res)

    def _on_errored(exc):
        _cleanup()
        _log.exception("Background task '%s' failed: %s", title, exc)
        if not cancelled["flag"] and on_error is not None:
            on_error(exc)

    dlg.canceled.connect(_on_cancel)
    worker.returned.connect(_on_returned)
    worker.errored.connect(_on_errored)
    worker.start()
    return worker
