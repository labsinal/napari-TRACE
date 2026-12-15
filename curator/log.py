"""
Structured logging for napari-TRACE.

Provides a single ``curator`` logger with console output and an optional
per-session file handler (``<work_dir>/curator_session.log``) so errors and
warnings from long desktop sessions are preserved for debugging.
"""

from __future__ import annotations

import logging
import os

LOG_FILENAME = "curator_session.log"


def get_logger(name: str = "curator") -> logging.Logger:
    """Return a child logger under the ``curator`` namespace."""
    if name == "curator" or name.startswith("curator."):
        return logging.getLogger(name)
    return logging.getLogger(f"curator.{name}")


def setup_logging(work_dir: str | None = None, level: int = logging.INFO) -> logging.Logger:
    """Attach console (once) and optional session file handler to the root curator logger."""
    logger = logging.getLogger("curator")
    logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")

    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in logger.handlers):
        sh = logging.StreamHandler()
        sh.setLevel(level)
        sh.setFormatter(fmt)
        logger.addHandler(sh)

    if work_dir and os.path.isdir(work_dir):
        log_path = os.path.abspath(os.path.join(work_dir, LOG_FILENAME))
        already = any(isinstance(h, logging.FileHandler)
                      and os.path.abspath(getattr(h, "baseFilename", "")) == log_path
                      for h in logger.handlers)
        if not already:
            try:
                fh = logging.FileHandler(log_path, encoding="utf-8")
                fh.setLevel(logging.DEBUG)
                fh.setFormatter(fmt)
                logger.addHandler(fh)
            except OSError:
                pass
    return logger
