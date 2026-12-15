"""
Curation quality-of-life helpers & widgets:
  * Live cell summary card for selected ID [A] (generation, mother, daughters,
    frame span, outcome flag, and active anomalies).
  * Direct "next anomaly" navigator cycling through flagged tracks.
"""

from __future__ import annotations

import pandas as pd

from . import analysis, biostats, config, lineage
from .config import COL_FRAME, COL_OUTCOME, COL_PARENT, COL_TRACK, COL_TREATMENT


def format_cell_summary(df: pd.DataFrame, track_id: int,
                        thresholds: config.Thresholds | None = None) -> str:
    """Compact 2-line human-readable summary of ``track_id`` (pure pandas)."""
    tid = int(track_id or 0)
    if tid <= 0 or df is None or df.empty:
        return "Cell [A]: none selected (Shift+click a cell)"

    sub = df[df[COL_TRACK] == tid]
    if sub.empty:
        return f"Cell {tid}: not in tracking table"

    frs = sub[COL_FRAME].dropna().astype(int)
    f0, f1, n_f = (int(frs.min()), int(frs.max()), int(frs.nunique())) if not frs.empty else (0, 0, 0)

    # Outcome
    oc = "none"
    if COL_OUTCOME in sub.columns:
        vals = [str(v) for v in sub[COL_OUTCOME] if str(v) not in ("", "nan", "None", "Unknown")]
        if vals:
            oc = vals[0]

    # Phase
    phase = ""
    if COL_TREATMENT in sub.columns:
        m = sub[COL_TREATMENT].dropna().mode()
        if not m.empty:
            phase = str(m.iloc[0])

    # Lineage: mother, daughters, generation
    p_of = lineage.parent_of(df) if COL_PARENT in df.columns else {}
    mother = p_of.get(tid, -1)
    daughters = sorted(c for c, m in p_of.items() if m == tid)
    gen = biostats._generation_map(p_of).get(tid, 0) if p_of else 0

    # Local anomalies for this track
    flags = []
    if thresholds is not None and not frs.empty:
        s = sub.sort_values(COL_FRAME)
        fr_arr = s[COL_FRAME].to_numpy(dtype=float)
        if len(fr_arr) < thresholds.min_valid_frames and oc == "none":
            flags.append("short")
        if len(fr_arr) > 1:
            dt = fr_arr[1:] - fr_arr[:-1]
            if (dt > thresholds.gap_tolerance).any() and oc == "none":
                flags.append("gap")
            if config.COL_X in s.columns and config.COL_Y in s.columns:
                import numpy as np
                dx = np.diff(s[config.COL_X].to_numpy(dtype=float))
                dy = np.diff(s[config.COL_Y].to_numpy(dtype=float))
                dist = np.sqrt(dx ** 2 + dy ** 2)
                if np.any(dist > thresholds.max_jump_px * np.maximum(dt, 1.0)):
                    flags.append("jump")

    line1 = f"Cell {tid} (F{gen}) | frames {f0}..{f1} ({n_f}f) | flag: {oc}"
    if phase:
        line1 += f" | {phase}"
    mother_s = str(mother) if mother > 0 else "-"
    dau_s = ",".join(str(d) for d in daughters) if daughters else "-"
    anom_s = ", ".join(flags) if flags else "ok"
    line2 = f"Mother: {mother_s} | Daughters: {dau_s} | Checks: {anom_s}"
    return f"{line1}\n{line2}"


def next_anomaly_target(df: pd.DataFrame,
                        thresholds: config.Thresholds,
                        current_track: int = 0) -> tuple[int, int, str] | None:
    """Return ``(track_id, first_frame, reason)`` for the next anomalous track.

    Cycles in priority order (jumps -> gaps -> short -> missing outcome) past
    ``current_track`` so repeated presses of the shortcut step through every
    issue without opening the Diagnostics dialog.
    """
    if df is None or df.empty:
        return None
    rep = analysis.detect_anomalies(df, thresholds, include_outcome_checks=True)
    ordered: list[tuple[int, str]] = []
    seen: set[int] = set()
    for tid in sorted(set(rep.jumps)):
        if tid not in seen:
            ordered.append((int(tid), "jump"))
            seen.add(int(tid))
    for tid in sorted(set(rep.gaps)):
        if tid not in seen:
            ordered.append((int(tid), "gap"))
            seen.add(int(tid))
    for tid in sorted(set(rep.short)):
        if tid not in seen:
            ordered.append((int(tid), "short"))
            seen.add(int(tid))
    for msg in rep.no_outcome:
        try:
            tid = int(str(msg).split()[1])
        except (IndexError, ValueError):
            continue
        if tid not in seen:
            ordered.append((tid, "no outcome"))
            seen.add(tid)

    if not ordered:
        return None

    cur = int(current_track or 0)
    ids_only = [t for t, _ in ordered]
    if cur in ids_only:
        idx = (ids_only.index(cur) + 1) % len(ordered)
    else:
        idx = 0
    tid, reason = ordered[idx]
    sub = df.loc[df[COL_TRACK] == tid, COL_FRAME].dropna()
    first_frame = int(sub.min()) if not sub.empty else 0
    return tid, first_frame, reason


def build_cell_summary_label():
    """Create the Qt widget for the live cell summary card (lazy Qt import)."""
    from qtpy.QtWidgets import QLabel
    lab = QLabel("Cell [A]: none selected (Shift+click a cell)")
    lab.setWordWrap(True)
    lab.setStyleSheet(
        "QLabel { background: rgba(128,128,128,0.12); border: 1px solid rgba(128,128,128,0.3);"
        " border-radius: 4px; padding: 5px 7px; font-size: 11px; }"
    )
    return lab
