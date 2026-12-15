"""
Lightweight crash-recovery autosave for curation sessions.

Writes an atomic snapshot of the working tracking table (and optional metadata)
to ``<work_dir>/.curator_autosave/`` without ever touching the user's original
files or the curated save files. Cleared automatically after a normal SAVE ALL
so previously saved sessions open with zero extra prompts.

Pure file I/O (no Qt imports); the UI drives it with a QTimer when dirty.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import shutil

import pandas as pd

AUTOSAVE_DIR = ".curator_autosave"
TABLE_FILE = "recovery_table.csv"
META_FILE = "recovery_meta.json"


def _dir(work_dir: str) -> str:
    return os.path.join(work_dir, AUTOSAVE_DIR)


def write_autosave(work_dir: str, df: pd.DataFrame,
                   source_csv: str = "") -> str | None:
    """Atomically persist a recovery snapshot of ``df``. Returns table path."""
    if not work_dir or df is None:
        return None
    adir = _dir(work_dir)
    os.makedirs(adir, exist_ok=True)
    tbl_path = os.path.join(adir, TABLE_FILE)
    meta_path = os.path.join(adir, META_FILE)
    tmp_tbl = tbl_path + ".tmp"
    tmp_meta = meta_path + ".tmp"

    df.to_csv(tmp_tbl, index=False)
    os.replace(tmp_tbl, tbl_path)

    meta = {
        "saved_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "source_csv": os.path.basename(source_csv) if source_csv else "",
        "rows": int(len(df)),
    }
    with open(tmp_meta, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    os.replace(tmp_meta, meta_path)
    return tbl_path


def recovery_info(work_dir: str, curated_csv: str | None = None) -> dict | None:
    """Return autosave metadata if a recovery snapshot newer than ``curated_csv`` exists."""
    if not work_dir:
        return None
    adir = _dir(work_dir)
    tbl_path = os.path.join(adir, TABLE_FILE)
    meta_path = os.path.join(adir, META_FILE)
    if not os.path.exists(tbl_path):
        return None
    if curated_csv and os.path.exists(curated_csv):
        try:
            if os.path.getmtime(tbl_path) <= os.path.getmtime(curated_csv):
                return None
        except OSError:
            pass
    meta = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as fh:
                meta = json.load(fh)
        except Exception:
            meta = {}
    meta["table_path"] = tbl_path
    return meta


def load_autosave(work_dir: str) -> pd.DataFrame | None:
    """Load the recovery CSV if present, else None."""
    info = recovery_info(work_dir)
    if not info:
        return None
    return pd.read_csv(info["table_path"])


def clear_autosave(work_dir: str) -> None:
    """Remove any recovery snapshot (called after a clean SAVE ALL)."""
    if not work_dir:
        return
    adir = _dir(work_dir)
    if os.path.isdir(adir):
        shutil.rmtree(adir, ignore_errors=True)
