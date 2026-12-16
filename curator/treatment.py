"""
Treatment-phase logic (single treatment, sequential multi-treatments, cycles,
and overlapping co-treatments).

The treatment schedule is temporal and shared by every cell in the dish.
Supports both:
  * Legacy single-window dict: ``{"mode": "treated", "start": 10, "end": 30}``
  * Multi-phase schedule dict:
      ``{
          "mode": "treated",
          "start": 10, "end": 70,
          "phases": [
              {"name": "starvation", "start": 10, "end": 25},
              {"name": "TMZ", "start": 26, "end": 45},
              {"name": "TMZ", "start": 55, "end": 70},
          ],
          "default_label": "control",
          "between_label": "washout",
      }``

Rules:
  * Frames before the earliest phase start receive ``default_label`` (default: ``"control"``).
  * Frames inside one phase receive that phase's ``name``.
  * Frames inside two or more overlapping phases with distinct names receive
    ``"name1 + name2"`` (preserving order, deduplicated).
  * Frames after the earliest phase start that are not inside any active phase
    (gaps between cycles or after the final phase) receive ``between_label``
    (default: ``"washout"``).
"""

from __future__ import annotations

import numpy as np

from .config import (
    COL_FRAME, COL_TREATMENT, GROUP_COLORS,
    TREAT_CONTROL, TREAT_TREATED, TREAT_WASHOUT,
)

# Colorblind-friendly palette for custom treatment/phase names beyond control/treated/washout.
_EXTRA_PHASE_COLORS = (
    "#DD8452", "#937860", "#DA8BC3", "#CCB974",
    "#64B5CD", "#C44E52", "#8172B3", "#8C8C8C",
)


def default_config() -> dict:
    return {
        "mode": TREAT_CONTROL,
        "start": 0,
        "end": -1,
        "phases": [],
        "default_label": TREAT_CONTROL,
        "between_label": TREAT_WASHOUT,
    }


def make_schedule(phases: list[dict],
                  default_label: str = TREAT_CONTROL,
                  between_label: str = TREAT_WASHOUT) -> dict:
    """Build a normalized multi-phase treatment config dict."""
    cleaned = []
    for p in (phases or []):
        name = str(p.get("name", "")).strip() or TREAT_TREATED
        start = int(p.get("start", 0))
        end = int(p.get("end", -1)) if p.get("end") is not None else -1
        cleaned.append({"name": name, "start": start, "end": end})
    cleaned.sort(key=lambda item: (item["start"], item["end"] if item["end"] >= 0 else 10**9))
    def_lbl = str(default_label or TREAT_CONTROL).strip() or TREAT_CONTROL
    btw_lbl = str(between_label or TREAT_WASHOUT).strip() or TREAT_WASHOUT
    if not cleaned:
        return {
            "mode": TREAT_CONTROL,
            "start": 0,
            "end": -1,
            "phases": [],
            "default_label": def_lbl,
            "between_label": btw_lbl,
        }
    first_start = min(p["start"] for p in cleaned)
    has_open_end = any(p["end"] < 0 for p in cleaned)
    last_end = -1 if has_open_end else max(p["end"] for p in cleaned)
    return {
        "mode": TREAT_TREATED,
        "start": first_start,
        "end": last_end,
        "phases": cleaned,
        "default_label": def_lbl,
        "between_label": btw_lbl,
    }


def phases_from_config(config: dict | None) -> list[dict]:
    """Return normalized, sorted list of ``{name, start, end}`` from any config dict."""
    if not config:
        return []
    raw_phases = config.get("phases")
    if isinstance(raw_phases, list) and len(raw_phases) > 0:
        out = []
        for p in raw_phases:
            name = str(p.get("name", "")).strip() or TREAT_TREATED
            start = int(p.get("start", 0))
            end = int(p.get("end", -1)) if p.get("end") is not None else -1
            out.append({"name": name, "start": start, "end": end})
        out.sort(key=lambda item: (item["start"], item["end"] if item["end"] >= 0 else 10**9))
        return out
    if config.get("mode") == TREAT_TREATED:
        start = int(config.get("start", 0))
        end = config.get("end", -1)
        end = -1 if end is None else int(end)
        return [{"name": TREAT_TREATED, "start": start, "end": end}]
    return []


def phase_color(name: str, idx: int = 0) -> str:
    """Consistent color for a phase name across all plots."""
    low = str(name).strip().lower()
    if low in GROUP_COLORS:
        return GROUP_COLORS[low]
    if str(name) in GROUP_COLORS:
        return GROUP_COLORS[str(name)]
    return _EXTRA_PHASE_COLORS[int(idx) % len(_EXTRA_PHASE_COLORS)]


def describe_config(config: dict | None) -> str:
    """Short human-readable summary of the schedule (for audit log / info toast)."""
    phases = phases_from_config(config)
    if not phases:
        return "control (whole movie)"
    parts = [
        f"{p['name']} [{p['start']}..{'end' if p['end'] < 0 else p['end']}]"
        for p in phases
    ]
    btw = (config or {}).get("between_label", TREAT_WASHOUT)
    return ", ".join(parts) + f" (between/after: {btw})"


def treatment_for_frame(frame, config: dict | None) -> str:
    """Label for a single frame given the configuration dict."""
    if not config:
        return TREAT_CONTROL
    phases = phases_from_config(config)
    def_lbl = str(config.get("default_label") or TREAT_CONTROL)
    if not phases:
        return def_lbl
    f = int(frame)
    first_start = min(p["start"] for p in phases)
    if f < first_start:
        return def_lbl
    active: list[str] = []
    for p in phases:
        end = p["end"]
        if f >= p["start"] and (end < 0 or f <= end):
            if p["name"] not in active:
                active.append(p["name"])
    if active:
        return " + ".join(active)
    return str(config.get("between_label") or TREAT_WASHOUT)


def apply_treatment(df, config: dict | None):
    """Assign the treatment/phase label to every row based on its frame."""
    phases = phases_from_config(config)
    def_lbl = str((config or {}).get("default_label") or TREAT_CONTROL)
    if not phases:
        df[COL_TREATMENT] = def_lbl
        return df

    # Fast exact mapping over unique frames present in the table.
    frames = df[COL_FRAME].fillna(-1).astype(int).to_numpy()
    uniq = np.unique(frames)
    lut = {int(fr): treatment_for_frame(int(fr), config) for fr in uniq}
    df[COL_TREATMENT] = [lut[int(fr)] for fr in frames]
    return df
