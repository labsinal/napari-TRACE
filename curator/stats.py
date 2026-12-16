"""
Statistics and plotting.

Contains the existing research plots plus two requested additions:

  * Temporal-gradient scatter: a population mean line with one point per cell
    per frame, colored on a red->blue gradient by frame, to reveal whether a
    quantity drifts in a consistent direction over time.

  * Customizable plotting: pick any numeric column for X and Y and a grouping
    key (frame, track_id, fase or outcome) and get a scatter / mean-line.

All figures are produced with matplotlib; the module never imports Qt directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize

from . import config
from .config import (
    COL_TRACK, COL_FRAME, COL_X, COL_Y, COL_OUTCOME, COL_PARENT, COL_TREATMENT,
    GROUP_COLORS, TREAT_TREATED, TREAT_WASHOUT, TREAT_CONTROL,
)
from . import analysis


def tag_points(coll, tracks, frames=None):
    """Give each point of a scatter its own hover label ("track 12, frame 3")."""
    tracks = np.asarray(tracks)
    if frames is None:
        coll.point_labels = [f"track {int(t)}" for t in tracks]
    else:
        coll.point_labels = [f"track {int(t)}, frame {int(f)}"
                             for t, f in zip(tracks, np.asarray(frames))]
    return coll


def _hover_label(art, event):
    labels = getattr(art, "point_labels", None)
    if labels is None:
        return art.get_gid()
    ind = art.contains(event)[1].get("ind", [])
    return labels[ind[0]] if len(ind) else None


def _hover_track_ids(fig):
    """Hovering a line or point that carries a track shows it.

    Lines carry it as their gid ("track 12"); scatters made by
    :func:`tag_points` carry one label per point.
    """
    arts = [a for ax in fig.axes for a in (*ax.lines, *ax.collections)
            if a.get_gid() or getattr(a, "point_labels", None) is not None]
    # topmost first, so a point drawn over a line wins
    arts.sort(key=lambda a: -a.get_zorder())
    if not arts:
        return
    tips = {}

    def on_move(event):
        hit = None
        if event.inaxes is not None:
            for a in arts:
                if a.axes is event.inaxes and a.contains(event)[0]:
                    hit = a
                    break
        changed = False
        for ax, tip in tips.items():
            if tip.get_visible() and (hit is None or hit.axes is not ax):
                tip.set_visible(False)
                changed = True
        if hit is not None:
            ax = hit.axes
            if ax not in tips:
                tips[ax] = ax.annotate("", (0, 0), xytext=(8, 8),
                                       textcoords="offset points", fontsize=8,
                                       bbox=dict(boxstyle="round", fc="w", alpha=0.9))
            tips[ax].xy = (event.xdata, event.ydata)
            tips[ax].set_text(_hover_label(hit, event))
            tips[ax].set_visible(True)
            changed = True
        if changed:
            fig.canvas.draw_idle()
    fig.canvas.mpl_connect("motion_notify_event", on_move)


_LAST_FIGURE = None


def last_figure():
    """Return the most recently shown matplotlib Figure (for publication export)."""
    return _LAST_FIGURE


def show(fig):
    global _LAST_FIGURE
    _LAST_FIGURE = fig
    _hover_track_ids(fig)
    fig.tight_layout()
    try:
        plt.show(block=False)
    except Exception:
        plt.show()


def save_publication_figure(fig, path: str, dpi: int = 300) -> str:
    """Save a figure in publication quality (PNG/SVG/PDF with editable vector fonts)."""
    with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}):
        fig.tight_layout()
        fig.savefig(path, dpi=int(dpi), bbox_inches="tight")
    return path


def box_with_points(ax, groups, title, ylabel, show_stats: bool = True):
    """Box plot with jittered points for a dict of label -> values.

    When ``show_stats`` is True and at least two groups have >= 2 finite values,
    annotates the non-parametric test result (Mann-Whitney U + Cliff's delta
    for 2 groups; Kruskal-Wallis for 3+ groups).
    """
    labels, data, ids = [], [], []
    for lab, arr in groups.items():
        tid = np.asarray(arr.index) if isinstance(arr, pd.Series) else None
        arr = np.asarray(arr, dtype=float)
        ok = ~np.isnan(arr)
        if ok.any():
            labels.append(lab)
            data.append(arr[ok])
            ids.append(None if tid is None else tid[ok])
    if not data:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.set_title(title, fontweight="bold")
        return
    positions = list(range(1, len(labels) + 1))
    bp = ax.boxplot(data, positions=positions, widths=0.5,
                    patch_artist=True, showfliers=False)
    from . import treatment as treat_mod
    for idx, (patch, lab) in enumerate(zip(bp["boxes"], labels)):
        patch.set_facecolor(GROUP_COLORS.get(lab) or treat_mod.phase_color(lab, idx))
        patch.set_alpha(0.6)
    for med in bp["medians"]:
        med.set_color("black")
    for pos, arr, tid in zip(positions, data, ids):
        jitter = np.random.normal(0, 0.06, size=arr.size)
        pts = ax.scatter(np.full(arr.size, pos) + jitter, arr, s=14,
                         color="black", alpha=0.35, zorder=3)
        if tid is not None:
            tag_points(pts, tid)
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{l}\n(n={d.size})" for l, d in zip(labels, data)])
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    if show_stats:
        from . import biostats
        cmp = biostats.compare_groups(dict(zip(labels, data)))
        if cmp.get("test") and np.isfinite(cmp.get("pvalue", np.nan)):
            pstr = biostats.format_pvalue(cmp["pvalue"])
            if cmp["test"] == "Mann-Whitney U" and np.isfinite(cmp.get("effect_size", np.nan)):
                note = f"MWU {pstr}, δ={cmp['effect_size']:+.2f}"
            else:
                note = f"KW {pstr}"
            ax.text(0.02, 0.97, note, transform=ax.transAxes,
                    va="top", ha="left", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white",
                              ec="#cccccc", alpha=0.88))


def shade_treatment(ax, treatment_config, max_frame):
    """Shade one or more treatment/phase windows (plus between/after gaps) on a time-axis plot.

    Supports both legacy single-window dicts (``{mode, start, end}``) and
    multi-phase schedules (``{phases: [{name, start, end}, ...]}``). A missing
    or control-only config is a safe no-op.
    """
    from . import treatment as treat_mod
    phases = treat_mod.phases_from_config(treatment_config)
    if not phases:
        return

    seen_labels: set[str] = set()
    color_idx: dict[str, int] = {}
    covered: list[tuple[int, int]] = []
    for p in phases:
        name = p["name"]
        if name not in color_idx:
            color_idx[name] = len(color_idx)
        start = p["start"]
        end = max_frame if (p["end"] is None or p["end"] < 0) else p["end"]
        lbl = name if name not in seen_labels else None
        seen_labels.add(name)
        ax.axvspan(start, end, color=treat_mod.phase_color(name, color_idx[name]),
                   alpha=0.14, label=lbl)
        covered.append((start, end))

    # Shade gaps between cycles and after the final phase with between_label.
    covered.sort()
    merged: list[list[int]] = []
    for s, e in covered:
        if merged and s <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    btw = str((treatment_config or {}).get("between_label") or TREAT_WASHOUT)
    btw_color = treat_mod.phase_color(btw, len(color_idx))
    gap_spans = []
    for (_, e1), (s2, _) in zip(merged[:-1], merged[1:]):
        if s2 > e1:
            gap_spans.append((e1, s2))
    if merged and 0 <= merged[-1][1] < max_frame:
        gap_spans.append((merged[-1][1], max_frame))
    for gs, ge in gap_spans:
        lbl = btw if btw not in seen_labels else None
        seen_labels.add(btw)
        ax.axvspan(gs, ge, color=btw_color, alpha=0.10, label=lbl)

    ax.legend(loc="best", fontsize=8)


# ---------------------------------------------------------------------------
# Free-form request: temporal-gradient boxplot
# ---------------------------------------------------------------------------
# Human-readable names for the categorical grouping keys, used on the X axis.
_GRADIENT_GROUP_LABELS = {
    "final_outcome": "Outcome",
    "outcome": "Outcome",
    COL_TREATMENT: "Phase",
    "is_mitotic": "Mitotic?",
    "time": "Time window",
}


def _group_for_cellframe(df, group_by):
    """Map (frame, track) -> group label for a categorical grouping key.

    Supports 'final_outcome'/'outcome' (each track's final fate), 'fase'
    (per-row experiment phase) and 'is_mitotic' (track is a mother / flagged
    Mitosis). Returns a dict keyed by (int frame, int track). Used to colour a
    cell/frame point's box by an attribute of its track rather than by time.
    """
    lookup = {}
    d = df.dropna(subset=[COL_FRAME, COL_TRACK]).copy()
    if d.empty:
        return lookup
    d[COL_TRACK] = d[COL_TRACK].astype(int)
    d[COL_FRAME] = d[COL_FRAME].astype(int)

    if group_by in ("final_outcome", "outcome"):
        per_track = _final_outcome_per_track(d)
        # Group by each track's final outcome; unknown/none stays "No outcome".
        for f, t in zip(d[COL_FRAME], d[COL_TRACK]):
            oc = per_track.get(int(t), "none")
            lookup[(int(f), int(t))] = TRAJ_OUTCOME_LABELS.get(oc, "No outcome")
    elif group_by == "is_mitotic":
        mothers = set()
        if COL_PARENT in d.columns:
            mothers = set(int(p) for p in d.loc[d[COL_PARENT] > 0, COL_PARENT]
                          .dropna().unique())
        per_track = _final_outcome_per_track(d)
        for f, t in zip(d[COL_FRAME], d[COL_TRACK]):
            ti = int(t)
            is_mito = ti in mothers or per_track.get(ti) == "Mitosis"
            lookup[(int(f), ti)] = "Mitotic" if is_mito else "Non-mitotic"
    elif group_by == COL_TREATMENT:
        col = d[COL_TREATMENT] if COL_TREATMENT in d.columns else None
        for i, (f, t) in enumerate(zip(d[COL_FRAME], d[COL_TRACK])):
            lookup[(int(f), int(t))] = (str(col.iloc[i]) if col is not None
                                        else TREAT_CONTROL)
    return lookup


def _table_areas(df, mask, px_area=1.0):
    """(frame, track_id, area) for the TABLE rows only, read from the mask.

    Mask-wide reads also counted blobs with no row (orphans, quarantined
    cells) and ignored the border / interpolated filters applied to ``df``:
    one 25 px cell plus two stray blobs read as a mean of 53.7 (audit
    2026-12-12). Every mask-based plot goes through here instead.
    """
    d = df.dropna(subset=[COL_TRACK, COL_FRAME])
    d = d[d[COL_TRACK] > 0][[COL_TRACK, COL_FRAME]].copy()
    d[COL_TRACK] = d[COL_TRACK].astype(int)
    d[COL_FRAME] = d[COL_FRAME].astype(int)
    d = analysis.annotate_area(d.drop_duplicates(), mask).dropna(subset=[config.COL_AREA])
    d["area"] = d[config.COL_AREA] * px_area
    return d


def gradient_over_time(df, mask, value="area", pixel_size=1.0, frame_interval=1.0,
                       cmap_name="coolwarm", group_by="final_outcome", n_time_bins=8):
    """Boxplot per group with a blue->red temporal-gradient point overlay.

    Underneath: a boxplot of ``value`` summarising EVERY cell/frame pair in each
    group (median, quartiles, whiskers over all frames). On top: one point per
    cell/frame pair, jittered within its box and coloured on a blue->red
    gradient by frame (blue = frame 0 / early, red = last frame / late), so any
    temporal drift in the quantity shows up as a colour trend inside each box.

    ``group_by`` selects what the X axis (the boxes) represents:
      - "final_outcome" : one box per final fate (Mitose / Fim / ...). This is
        the example case: X = outcome, Y = area over all frames of those cells.
      - "fase"          : one box per experiment phase (control/treated/washout).
      - "is_mitotic"    : mitotic vs non-mitotic tracks.
      - "time"          : bin frames into ``n_time_bins`` equal time windows
        (the legacy "by time" view).
    ``value`` is 'area' (read from the mask) or any numeric column in ``df``.
    Returns the matplotlib Figure.
    """
    is_time = group_by == "time"

    # Build the (frame, track) -> group lookup for categorical groupings.
    group_lookup = {} if is_time else _group_for_cellframe(df, group_by)

    # Collect (frame, value, group) per cell/frame pair.
    frames_all, vals_all, groups_all, tracks_all = [], [], [], []

    if value == "area":
        if mask is None:
            raise ValueError("The area gradient needs a mask.")
        ta = _table_areas(df, mask, pixel_size ** 2)
        frames_all = ta[COL_FRAME].tolist()
        vals_all = ta["area"].tolist()
        tracks_all = ta[COL_TRACK].tolist()
        if not is_time:
            groups_all = [group_lookup.get((int(f), int(t)), "No outcome")
                          for f, t in zip(frames_all, tracks_all)]
        ylabel = f"Area ({'µm²' if pixel_size != 1.0 else 'px²'})"
    else:
        if value not in df.columns:
            raise ValueError(f"Column '{value}' is not in the table.")
        d = df.dropna(subset=[COL_FRAME, value, COL_TRACK])
        frames_all = d[COL_FRAME].to_numpy(dtype=float).tolist()
        vals_all = d[value].to_numpy(dtype=float).tolist()
        tracks_all = d[COL_TRACK].to_numpy().tolist()
        if not is_time:
            for f, t in zip(d[COL_FRAME], d[COL_TRACK]):
                groups_all.append(group_lookup.get((int(f), int(t)), "No outcome"))
        ylabel = pretty(value)

    if not frames_all:
        raise ValueError("No data to plot.")

    frames_all = np.asarray(frames_all, dtype=float)
    vals_all = np.asarray(vals_all, dtype=float)
    tracks_all = np.asarray(tracks_all)

    # Define the groups (boxes) and assign each point to one.
    if is_time:
        fmin, fmax = frames_all.min(), frames_all.max()
        nb = max(1, int(n_time_bins))
        edges = np.linspace(fmin, fmax + 1e-9, nb + 1)
        assign = np.clip(np.digitize(frames_all, edges) - 1, 0, nb - 1)
        box_labels = []
        for i in range(nb):
            lo, hi = edges[i] * frame_interval, edges[i + 1] * frame_interval
            box_labels.append(f"{lo:.0f}-{hi:.0f}")
    else:
        groups_all = np.asarray(groups_all, dtype=object)
        present = set(groups_all)
        # Order the boxes sensibly per grouping; unknown labels go last.
        if group_by in ("final_outcome", "outcome"):
            preferred = list(TRAJ_OUTCOME_COLORS) + ["No outcome"]
        elif group_by == COL_TREATMENT:
            preferred = [TREAT_CONTROL, TREAT_TREATED, TREAT_WASHOUT]
        elif group_by == "is_mitotic":
            preferred = ["Mitotic", "Non-mitotic"]
        else:
            preferred = []
        box_labels = [g for g in preferred if g in present]
        box_labels += sorted(g for g in present if g not in box_labels)
        point_box = {lab: i for i, lab in enumerate(box_labels)}
        assign = np.array([point_box[g] for g in groups_all])

    xlabel = _GRADIENT_GROUP_LABELS.get(group_by, str(group_by))

    # Build the per-box value arrays (all cell/frame pairs of that group).
    box_data = [vals_all[assign == i] for i in range(len(box_labels))]
    positions = list(range(1, len(box_labels) + 1))

    fig, ax = plt.subplots(figsize=(12, 6))
    # Boxplot underneath: median/quartiles/whiskers over all frames in the group.
    bp = ax.boxplot([d if d.size else [np.nan] for d in box_data],
                    positions=positions, widths=0.6, patch_artist=True,
                    showfliers=False, zorder=1)
    for patch in bp["boxes"]:
        patch.set_facecolor("#E8E8E8")
        patch.set_alpha(0.7)
    for med in bp["medians"]:
        med.set_color("black")

    # Points on top, coloured blue (early) -> red (late) by frame, jittered.
    norm = Normalize(vmin=frames_all.min(), vmax=frames_all.max())
    cmap = matplotlib.colormaps[cmap_name]
    for i in range(len(box_labels)):
        sel = assign == i
        if not np.any(sel):
            continue
        jitter = np.random.normal(0, 0.08, size=int(sel.sum()))
        tag_points(ax.scatter(np.full(int(sel.sum()), positions[i]) + jitter, vals_all[sel],
                              c=frames_all[sel], cmap=cmap, norm=norm, s=16, alpha=0.6,
                              zorder=3, edgecolors="none"),
                   tracks_all[sel], frames_all[sel])

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax)
    cbar.set_label("Frame (blue = early, red = late)")
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{l}\n(n={d.size})" for l, d in zip(box_labels, box_data)],
                       fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} by {xlabel.lower()} with temporal gradient",
                 fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    return fig


# ---------------------------------------------------------------------------
# Free-form request: customizable plotting
# ---------------------------------------------------------------------------
GROUPING_KEYS = (COL_FRAME, COL_TRACK, COL_TREATMENT, COL_OUTCOME)


def _tag_rows(coll, rows):
    if COL_TRACK in rows.columns:
        tag_points(coll, rows[COL_TRACK],
                   rows[COL_FRAME] if COL_FRAME in rows.columns else None)


def custom_plot(df, x_col, y_col, group_by=None, agg="mean", kind="scatter",
                show_legend=True):
    """Flexible plot of ``y_col`` against ``x_col``.

    Parameters
    ----------
    group_by : str or None
        A column to group by (e.g. frame, track_id, fase, outcome). When
        set with ``kind='line'`` the aggregated value per x is drawn per group.
    agg : {'mean','median','sum','count'}
        Aggregation used when grouping for a line plot.
    kind : {'scatter','line'}
    show_legend : bool
        When False, no legend is drawn even if the plot is grouped.

    ``df`` may be the raw per-frame table or a per-track summary; any numeric
    column present is valid for either axis. Returns the matplotlib Figure.
    """
    for c in (x_col, y_col):
        if c not in df.columns:
            raise ValueError(f"Column '{c}' not in dataframe.")
    d = df.dropna(subset=[x_col, y_col]).copy()
    if d.empty:
        raise ValueError("No data after dropping NaNs for the chosen columns.")

    fig, ax = plt.subplots(figsize=(10, 6))

    if group_by and group_by in d.columns and kind == "line":
        for i, (key, g) in enumerate(d.groupby(group_by)):
            grp = g.groupby(x_col)[y_col].agg(agg).sort_index()
            color = GROUP_COLORS.get(str(key),
                                     matplotlib.colormaps["tab10"](i % 10))
            ax.plot(grp.index, grp.values, marker="o", ms=3, linewidth=1.6,
                    label=str(key), color=color,
                    gid=f"{group_by} {key}")
        if show_legend:
            ax.legend(title=group_by, fontsize=8, loc="best")
    elif group_by and group_by in d.columns and kind == "scatter":
        for i, (key, g) in enumerate(d.groupby(group_by)):
            color = GROUP_COLORS.get(str(key), matplotlib.colormaps["tab10"](i % 10))
            _tag_rows(ax.scatter(g[x_col], g[y_col], s=16, alpha=0.5,
                                 label=str(key), color=color, edgecolors="none",
                                 gid=f"{group_by} {key}"), g)
        if show_legend:
            ax.legend(title=group_by, fontsize=8, loc="best")
    else:
        if kind == "line":
            grp = d.groupby(x_col)[y_col].agg(agg).sort_index()
            ax.plot(grp.index, grp.values, marker="o", ms=3, color="#4C72B0")
        else:
            _tag_rows(ax.scatter(d[x_col], d[y_col], s=16, alpha=0.5,
                                 color="#4C72B0", edgecolors="none"), d)

    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col if not (group_by and kind == "line") else f"{agg}({y_col})")
    title = f"{y_col} vs {x_col}"
    if group_by:
        title += f" by {group_by}"
    ax.set_title(title, fontweight="bold")
    ax.grid(alpha=0.3)
    return fig


# ---------------------------------------------------------------------------
# Per-track trajectory plots (one line per cell, colored by final outcome)
# ---------------------------------------------------------------------------
# Color and legend label per final outcome, matching the uploaded figures
# (Mitosis = green, Exit/"Fim" = blue). Anything else falls back to grey.
TRAJ_OUTCOME_COLORS = {
    "Mitosis": "#5BC85B",
    "Exit": "#5B9BD5",
    "Death": "#C44E52",
    "Senescence": "#8172B2",
    "Ambiguous": "#E0A030",
    "Death/Senescence": "#937860",   # pre-0.12 tables, not yet split
}
TRAJ_OUTCOME_LABELS = {
    "Mitosis": "Mitosis",
    "Exit": "Exit",
    "Death": "Death",
    "Senescence": "Senescence",
    "Ambiguous": "Ambiguous",
    "Death/Senescence": "Death/Senescence (old label)",
}
_TRAJ_DEFAULT_COLOR = "#9E9E9E"


# Human-readable titles/axis labels for the quantities the plots expose.
PRETTY_LABELS = {
    "area_px": "Area (px²)",
    "perimeter": "Perimeter (px)",
    "circularity": "Circularity",
    "aspect": "Aspect",
    "area_box": "Area / Box",
    "radius_ratio": "Radius Ratio",
    "roundness": "Roundness",
    "nii": "Nuclear Irregularity Index",
    "speed": "Speed",
    "cum_distance": "Cumulative Distance",
    "abs_displacement": "Linear Displacement",
    "net_disp": "Net Displacement",
    "step_disp": "Step Displacement",
}


def pretty(col):
    """Pretty, English display name for a quantity column."""
    if not col:
        return ""
    if col in PRETTY_LABELS:
        return PRETTY_LABELS[col]
    return str(col).replace("_", " ").title()


def _final_outcome_per_track(df):
    """Map track_id -> final outcome string (first non-empty outcome seen).

    Mirrors compute_track_summary's rule so trajectory colors match the rest of
    the tool. Tracks with no outcome map to "none".
    """
    out = {}
    if COL_OUTCOME not in df.columns:
        return out
    for tid, g in df.groupby(COL_TRACK):
        vals = [v for v in g[COL_OUTCOME].astype(str)
                if v not in ("", "nan", "None")]
        out[int(tid)] = vals[0] if vals else "none"
    return out


def _shade_tmz(ax, treatment_config):
    """Shade every treatment/phase window on a trajectory plot.

    Returns a list of legend handles (one per distinct phase name) or None so
    the caller can merge them into a combined legend. Single-phase legacy
    configs keep the soft pink band.
    """
    from . import treatment as treat_mod
    phases = treat_mod.phases_from_config(treatment_config)
    if not phases:
        return None
    if len(phases) == 1 and phases[0]["name"] == TREAT_TREATED:
        start, end = phases[0]["start"], phases[0]["end"]
        if end < 0:
            end = ax.get_xlim()[1]
        return [ax.axvspan(start, end, color="#F4C7C3", alpha=0.5, zorder=0, label="TMZ")]

    handles = []
    seen: set[str] = set()
    color_idx: dict[str, int] = {}
    xlim_hi = ax.get_xlim()[1]
    for p in phases:
        name = p["name"]
        if name not in color_idx:
            color_idx[name] = len(color_idx)
        start = p["start"]
        end = xlim_hi if p["end"] < 0 else p["end"]
        lbl = name if name not in seen else None
        h = ax.axvspan(start, end, color=treat_mod.phase_color(name, color_idx[name]),
                       alpha=0.22, zorder=0, label=lbl)
        if name not in seen:
            seen.add(name)
            handles.append(h)
    return handles or None


def _label_line_end(ax, x, y, text, color):
    """Put a small bold track label just past the last point of a line."""
    if len(x) == 0:
        return
    ax.annotate(str(text), xy=(x[-1], y[-1]), xytext=(4, 0),
                textcoords="offset points", color=color, fontsize=7,
                fontweight="bold", va="center", clip_on=True)


def _rolling(values, win, stat, frames=None):
    """Centered rolling statistic over a 1-D array; returns (centers_idx, vals).

    stat is one of: 'persistence', 'cv', 'slope', 'path', 'net', 'mean'.
    For directional stats ('persistence','path','net') the input is an (n,2)
    array of x/y positions; otherwise a 1-D scalar series. Windows shorter than
    3 points are skipped.

    ``frames`` (the rows' frame numbers) makes the window ``win`` FRAMES wide
    around each row instead of ``win`` rows: a track with a hole (dropped
    detection, or rows removed by the border/interpolated filters) no longer
    gets windows that silently span many more frames. Without it, rows are
    assumed consecutive. Scalar stats ignore NaN; 'slope' is per frame.
    """
    n = len(values)
    if n < 3 or win < 3:
        return np.array([]), np.array([])
    half = win // 2
    f = np.arange(n, dtype=float) if frames is None else np.asarray(frames, float)
    centers, out = [], []
    for c in range(n):
        sel = np.abs(f - f[c]) <= half
        seg, fs = values[sel], f[sel]
        if len(seg) < 3:
            continue
        if stat in ("cv", "slope", "mean"):
            ok = np.isfinite(seg)
            seg, fs = seg[ok], fs[ok]
            if seg.size < 2:
                out.append(np.nan)
            elif stat == "cv":
                m = np.mean(seg)
                out.append(float(np.std(seg) / m) if m else np.nan)
            elif stat == "slope":
                out.append(float(np.polyfit(fs, seg, 1)[0]) if np.ptp(fs) > 0 else np.nan)
            else:
                out.append(float(np.mean(seg)))
        else:
            # Directional: seg is (m,2) positions.
            d = np.diff(seg, axis=0)
            steplen = np.sqrt((d ** 2).sum(axis=1))
            path = float(steplen.sum())
            net = float(np.sqrt(((seg[-1] - seg[0]) ** 2).sum()))
            if stat == "path":
                out.append(path)
            elif stat == "net":
                out.append(net)
            else:  # persistence = net / path (directionality in the window)
                out.append((net / path) if path > 0 else np.nan)
        centers.append(c)
    return np.asarray(centers, dtype=int), np.asarray(out, dtype=float)


# Window-mode catalogue: label -> (stat, needs_xy, ylabel, title).
WINDOW_MODES = {
    "persistence": ("persistence", True, "Persistence", "Local Migratory Persistence"),
    "area_cv": ("cv", False, "Area Variation (CV)", "Nuclear Envelope Instability (CV)"),
    "area_slope": ("slope", False, "Area Slope (trend)", "Expansion / Retraction Rate (slope)"),
    "path": ("path", True, "Path Length", "Motor Effort in Window"),
    "net": ("net", True, "Net Displacement", "Migration Efficacy in Window"),
    "speed_mean": ("mean", False, "Mean Speed", "Mean Speed per Time Window"),
    "nii_mean": ("mean", False, "Nuclear Irregularity Index", "NII — Local Mean in Window"),
    "nii_cv": ("cv", False, "NII Variation (CV)", "NII Variability in Window"),
    "nii_slope": ("slope", False, "NII Trend (slope)", "NII Trend in Window"),
}
# Window modes whose series is the per-frame NII (needs the mask).
_NII_WINDOW_MODES = {"nii_mean", "nii_cv", "nii_slope"}


def trajectories(df, mask=None, mode="timeseries", y_col=None,
                 treatment_config=None, pixel_size=1.0, frame_interval=1.0,
                 window=11, smooth=1, min_frames=3, max_tracks=None,
                 show_labels=True, title=None, ylabel=None):
    """One line per cell over time, colored by final outcome, with a TMZ band.

    This reproduces the family of figures the user provided. ``mode`` selects
    the flavour:

      * ``"timeseries"`` : plot ``y_col`` (e.g. ``area_px``, a speed column,
        ``circularity``, ``perimeter``) against frame, one line per track.
      * ``"cumulative"`` : cumulative sum of the per-step value of ``y_col``
        along each track (the odometer / distance-travelled plot). If
        ``y_col`` is None, uses per-step euclidean displacement from x/y.
      * ``"spider"``     : x/y trajectory translated so each track starts at the
        origin (X vs Y displacement).
      * ``"window"``     : a centered rolling-window statistic (see
        ``WINDOW_MODES``) selected through ``y_col`` being one of its keys.

    Coloring uses each track's final outcome (Mitose=green, Fim=blue), matching
    the rest of the tool. ``smooth`` applies a centered moving average of that
    many frames to scalar series before plotting (1 = no smoothing). Returns the
    matplotlib Figure.
    """
    needed = [COL_TRACK, COL_FRAME, COL_X, COL_Y]
    d = df.dropna(subset=needed).copy()
    if d.empty:
        raise ValueError("No data with track/frame/position to plot.")
    d[COL_TRACK] = d[COL_TRACK].astype(int)
    d = d[d[COL_TRACK] > 0].sort_values([COL_TRACK, COL_FRAME])

    # Ensure a requested derived per-frame column is present, merging it from
    # the mask on demand (perimeter/circularity, the NII morphometry columns,
    # area_px). Works for every mode, so cumulative/window can use them too.
    def _ensure_col(col):
        nonlocal d
        if not col or col in d.columns:
            return
        if col in ("perimeter", "circularity"):
            src = analysis.morphology_timeseries(mask)
            if src.empty:
                raise ValueError("Perimeter/circularity need a mask.")
            d = d.merge(src[["frame", "track_id", col]],
                        on=["frame", "track_id"], how="left")
        elif col == "area_px":
            d = analysis.annotate_area(d, mask)
        elif col in analysis.MORPHOMETRY_COLS:
            # NII plus the shape descriptors (eccentricity, solidity,
            # orientation, axis lengths) -- all come from nuclear_morphometry.
            src = analysis.nuclear_morphometry(mask)
            if src.empty:
                raise ValueError("Nuclear morphometry needs a mask.")
            d = d.merge(src[["frame", "track_id", col]],
                        on=["frame", "track_id"], how="left")

    if mode in ("timeseries", "cumulative") and y_col:
        _ensure_col(y_col)
    if mode == "window" and y_col in _NII_WINDOW_MODES:
        _ensure_col("nii")
    if mode == "window" and y_col in ("area_cv", "area_slope"):
        _ensure_col("area_px")

    outcomes = _final_outcome_per_track(d)

    # Optionally cap the number of tracks (longest-lived first) to keep the plot
    # readable on huge datasets.
    track_ids = list(d[COL_TRACK].unique())
    if max_tracks and len(track_ids) > max_tracks:
        order = d.groupby(COL_TRACK).size().sort_values(ascending=False).index
        track_ids = list(order[:max_tracks])
        d = d[d[COL_TRACK].isin(track_ids)]

    fig, ax = plt.subplots(figsize=(13, 6) if mode != "spider" else (9, 8))
    is_window = mode == "window"
    win_stat, needs_xy, win_ylabel, win_title = (None, False, None, None)
    if is_window:
        if y_col not in WINDOW_MODES:
            raise ValueError(f"window y_col must be one of {list(WINDOW_MODES)}")
        win_stat, needs_xy, win_ylabel, win_title = WINDOW_MODES[y_col]

    seen_outcomes = set()
    max_x = 0
    for tid, g in d.groupby(COL_TRACK):
        if len(g) < min_frames:
            continue
        oc = outcomes.get(int(tid), "none")
        color = TRAJ_OUTCOME_COLORS.get(oc, _TRAJ_DEFAULT_COLOR)
        seen_outcomes.add(oc)
        frames = g[COL_FRAME].to_numpy(dtype=float)
        xs = g[COL_X].to_numpy(dtype=float) * pixel_size
        ys = g[COL_Y].to_numpy(dtype=float) * pixel_size

        if mode == "spider":
            X = xs - xs[0]
            Y = ys - ys[0]
            ax.plot(X, Y, color=color, alpha=0.6, linewidth=1.0, gid=f"track {int(tid)}")
            if show_labels:
                _label_line_end(ax, X, Y, int(tid), color)
            continue

        if mode == "cumulative":
            if y_col and y_col in g.columns:
                step = np.abs(np.diff(g[y_col].to_numpy(dtype=float), prepend=g[y_col].iloc[0]))
            else:
                step = np.sqrt(np.diff(xs, prepend=xs[0]) ** 2 +
                               np.diff(ys, prepend=ys[0]) ** 2)
            yvals = np.cumsum(step)
            xvals = frames
        elif is_window:
            if needs_xy:
                centers, yvals = _rolling(np.stack([xs, ys], axis=1), window, win_stat,
                                         frames=frames)
            else:
                if y_col == "speed_mean":
                    # divided by the frames each step really spans; the first
                    # row has no step (NaN, not a fake 0 speed)
                    series = np.concatenate([[np.nan], np.sqrt(np.diff(xs) ** 2 + np.diff(ys) ** 2)
                                             / (np.diff(frames) * frame_interval)])
                elif y_col in _NII_WINDOW_MODES:
                    if "nii" not in g.columns:
                        raise ValueError("NII window needs a mask.")
                    series = g["nii"].to_numpy(dtype=float)
                else:  # area-based windows
                    if "area_px" in g.columns:
                        series = g["area_px"].to_numpy(dtype=float)
                    else:
                        raise ValueError("Area window needs an area column / mask.")
                centers, yvals = _rolling(series, window, win_stat, frames=frames)
            if len(centers) == 0:
                continue
            xvals = frames[centers]
        else:  # timeseries
            if y_col not in g.columns:
                raise ValueError(f"Column '{y_col}' not available for plotting.")
            yvals = g[y_col].to_numpy(dtype=float)
            if smooth and smooth > 1 and len(yvals) >= smooth:
                # centred mean over the points that exist: np.convolve(mode=
                # "same") padded the edges with zeros and bent every line down
                # at both ends (100 -> 60, 80 with smooth=5)
                yvals = (pd.Series(yvals).rolling(smooth, center=True, min_periods=1)
                         .mean().to_numpy())
            xvals = frames

        ax.plot(xvals, yvals, color=color, alpha=0.6, linewidth=1.0, gid=f"track {int(tid)}")
        if len(xvals):
            max_x = max(max_x, float(np.nanmax(xvals)))
        if show_labels:
            _label_line_end(ax, xvals, yvals, int(tid), color)

    # TMZ band (time-axis modes only).
    band = None
    if mode != "spider":
        band = _shade_tmz(ax, treatment_config)
    else:
        ax.axhline(0, color="black", linestyle="--", linewidth=1, alpha=0.7)
        ax.axvline(0, color="black", linestyle="--", linewidth=1, alpha=0.7)

    # Legend: one entry per outcome present, plus the TMZ band if drawn.
    from matplotlib.lines import Line2D
    handles = []
    for oc in TRAJ_OUTCOME_COLORS:
        if oc in seen_outcomes:
            handles.append(Line2D([0], [0], color=TRAJ_OUTCOME_COLORS[oc],
                                  lw=2, label=TRAJ_OUTCOME_LABELS[oc]))
    if band is not None:
        if isinstance(band, list):
            handles.extend(band)
        else:
            handles.append(band)
    if handles:
        ax.legend(handles=handles, title="Outcome", loc="upper right",
                  fontsize=9, framealpha=0.9)

    # Axis labels and title per mode.
    if mode == "spider":
        ax.set_xlabel("X displacement")
        ax.set_ylabel("Y displacement")
        ax.set_title(title or "Spider plot (all tracks)", fontweight="bold")
        ax.set_aspect("equal", adjustable="datalim")
    else:
        # x is the frame number (the TMZ band is in frames too), whatever the
        # frame interval: the label said "min" while plotting frames
        tu = "frame"
        if is_window:
            ax.set_xlabel(f"Window centre ({tu})")
            ax.set_ylabel(ylabel or win_ylabel)
            ax.set_title(title or win_title, fontweight="bold")
        elif mode == "cumulative":
            ax.set_xlabel(f"Time ({tu})")
            if y_col:
                ax.set_ylabel(ylabel or f"Cumulative change in {pretty(y_col)}")
                ax.set_title(title or f"Accumulated change — {pretty(y_col)}",
                             fontweight="bold")
            else:
                ax.set_ylabel(ylabel or "Cumulative distance")
                ax.set_title(title or "Total distance travelled (odometer)",
                             fontweight="bold")
        else:
            ax.set_xlabel(f"Time ({tu})")
            ax.set_ylabel(ylabel or pretty(y_col) or "Value")
            ax.set_title(title or pretty(y_col) or "Trajectories", fontweight="bold")
    ax.grid(alpha=0.3)
    return fig


# ---------------------------------------------------------------------------
# Compare one cell against the rest of the dataset, by group (paginated)
# ---------------------------------------------------------------------------
# (metric column in the per-track summary, pretty page title)
COMPARE_METRICS = [
    ("lifetime", "Lifetime"),
    ("total_distance", "Total Distance"),
    ("net_displacement", "Net Displacement"),
    ("mean_speed", "Mean Speed"),
    ("directionality", "Directionality"),
    ("confinement_ratio", "Confinement Ratio"),
    ("persistence_time", "Persistence Time"),
    ("mean_turning_angle", "Mean Turning Angle"),
    ("diffusion_coeff", "Diffusion Coefficient"),
    ("mean_area", "Mean Area"),
    ("max_area", "Max Area"),
    ("mean_nii", "Nuclear Irregularity Index (mean)"),
    ("mean_aspect", "Aspect (mean)"),
    ("mean_roundness", "Roundness (mean)"),
    ("mean_circularity", "Circularity (mean)"),
    ("mean_radius_ratio", "Radius Ratio (mean)"),
    ("mean_area_box", "Area / Box (mean)"),
    ("mean_perimeter", "Perimeter (mean)"),
]

_GROUP_PALETTE = {
    "All cells": "#9E9E9E",
    "Mitotic": GROUP_COLORS["mitotic"],
    "Non-mitotic": GROUP_COLORS["non-mitotic"],
    "Control": GROUP_COLORS[TREAT_CONTROL],
    "Treated": GROUP_COLORS[TREAT_TREATED],
    "Washout": GROUP_COLORS[TREAT_WASHOUT],
}


def _robust_z(value, arr):
    """Robust z = (value - median) / (1.4826 * MAD); falls back to mean/std."""
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 3 or not np.isfinite(value):
        return np.nan
    med = np.median(arr)
    mad = np.median(np.abs(arr - med))
    if mad > 0:
        return float((value - med) / (1.4826 * mad))
    std = arr.std()
    return float((value - arr.mean()) / std) if std > 0 else np.nan


def _compare_groups(summary, df):
    """Return an ordered dict {group_name: boolean mask over summary rows}."""
    tid = summary["track_id"].astype(int)
    outcomes = _final_outcome_per_track(df)
    mothers = set()
    if COL_PARENT in df.columns:
        mothers = set(int(p) for p in df.loc[df[COL_PARENT] > 0, COL_PARENT]
                      .dropna().unique())

    def is_mito(t):
        return int(t) in mothers or outcomes.get(int(t)) == "Mitosis"

    mito_mask = tid.map(is_mito).to_numpy()
    groups = {
        "All cells": np.ones(len(summary), dtype=bool),
        "Mitotic": mito_mask,
        "Non-mitotic": ~mito_mask,
    }
    if COL_TREATMENT in summary.columns:
        # the summary's phase (most frequent along the track), so a cell is in
        # the same phase here as in every summary plot; .first() put a
        # control->treated cell in Control here and Treated there
        phase = summary[COL_TREATMENT].astype(str).to_numpy()
        seen_vals = set()
        for name, val in (("Control", TREAT_CONTROL), ("Treated", TREAT_TREATED),
                          ("Washout", TREAT_WASHOUT)):
            mask = phase == val
            if mask.any():
                groups[name] = mask
                seen_vals.add(val)
        for val in dict.fromkeys(phase.tolist()):
            if val and val not in seen_vals and val not in ("nan", "None"):
                mask = phase == val
                if mask.any():
                    groups[val] = mask
                    seen_vals.add(val)
    return groups


def _compare_metric_figure(label, values, groups, target_value, target_id):
    """One page: per-group violin/density of a metric with the cell marked."""
    from . import treatment as treat_mod
    fig, ax = plt.subplots(figsize=(9, 6))
    names, data, colors, ztexts = [], [], [], []
    for gname, gmask in groups.items():
        v = values[gmask]
        v = v[np.isfinite(v)]
        if v.size < 2:
            continue
        names.append(gname)
        data.append(v)
        colors.append(_GROUP_PALETTE.get(gname) or treat_mod.phase_color(gname, len(colors)))
        z = _robust_z(target_value, v)
        ztexts.append("Z=n/a" if not np.isfinite(z) else f"Z={z:+.1f}")

    if not data:
        ax.text(0.5, 0.5, "Not enough data for this metric.",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_title(label, fontweight="bold")
        return fig

    pos = list(range(1, len(data) + 1))
    parts = ax.violinplot(data, positions=pos, widths=0.8, showmedians=True,
                          showextrema=False)
    for body, col in zip(parts["bodies"], colors):
        body.set_facecolor(col)
        body.set_alpha(0.55)
        body.set_edgecolor("#444444")
    if "cmedians" in parts:
        parts["cmedians"].set_color("black")
    # jittered points behind, so small groups are still readable
    for i, v in enumerate(data):
        jit = np.random.normal(0, 0.06, size=v.size)
        ax.scatter(np.full(v.size, pos[i]) + jit, v, s=9, alpha=0.25,
                   color=colors[i], edgecolors="none", zorder=2)

    # The target cell's value, as a line across the plot plus a marker.
    z_all = _robust_z(target_value, values[groups["All cells"]])
    if np.isfinite(target_value):
        ax.axhline(target_value, color="#C00000", linestyle="--", linewidth=1.6,
                   zorder=4, label=f"cell {target_id} = {target_value:.3g}")
        ax.scatter(pos, [target_value] * len(pos), marker="D", s=45,
                   color="#C00000", zorder=5)
        ax.legend(loc="upper right", fontsize=9, framealpha=0.9)

    ax.set_xticks(pos)
    ax.set_xticklabels([f"{n}\n(n={d.size})\n{z}"
                        for n, d, z in zip(names, data, ztexts)], fontsize=8)
    ax.set_ylabel(label)
    flag = ""
    if np.isfinite(z_all):
        flag = "  —  OUTLIER" if abs(z_all) >= 3.0 else "  —  within range"
    ztitle = "" if not np.isfinite(z_all) else f"  (robust Z vs all = {z_all:+.1f}{flag})"
    ax.set_title(f"{label} — cell {target_id}{ztitle}", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    return fig


def compare_cell_pages(df, mask, target_id, pixel_size=1.0, frame_interval=1.0):
    """Build one comparison figure per metric for ``target_id`` vs groups.

    Returns a list of (page_title, Figure): each page is a single metric shown as
    per-group violins (All / Mitotic / Non-mitotic / Control / Treated ...) with
    the target cell drawn as a red line and its robust Z-score per group, so the
    user can see, one characteristic at a time, whether the cell is an outlier.
    """
    summary = analysis.compute_track_summary(df, mask, pixel_size, frame_interval)
    if summary is None or summary.empty:
        raise ValueError("No per-track summary to compare against.")
    ids = set(summary["track_id"].astype(int))
    if int(target_id) not in ids:
        raise ValueError(f"Cell {int(target_id)} is not in the dataset summary.")
    trow = summary[summary["track_id"].astype(int) == int(target_id)].iloc[0]
    groups = _compare_groups(summary, df)

    pages = []
    for col, label in COMPARE_METRICS:
        if col not in summary.columns:
            continue
        values = summary[col].to_numpy(dtype=float)
        if not np.isfinite(values).any():
            continue
        tval = float(trow[col]) if np.isfinite(trow.get(col, np.nan)) else np.nan
        pages.append((label, _compare_metric_figure(label, values, groups,
                                                     tval, int(target_id))))
    if not pages:
        raise ValueError("No comparable metrics available.")
    return pages


# ---------------------------------------------------------------------------
# Nuclear Morphometric Analysis (NMA): area vs NII, one point per (track, frame)
# ---------------------------------------------------------------------------
def nma_scatter(df, mask, pixel_size=1.0, treatment_config=None,
                max_points=None):
    """Area vs NII scatter, one point per (track, frame), after the NMA method.

    Reproduces the area-versus-Nuclear-Irregularity-Index plot: each cell
    contributes one point per frame it is observed in, so a single nucleus
    traces its size/shape over time. Points are coloured by the track's final
    outcome. Returns the matplotlib Figure.
    """
    nm = analysis.nuclear_morphometry(mask)
    if nm is None or nm.empty:
        raise ValueError("Nuclear morphometry (NII) needs a mask.")
    # only the table's (track, frame) rows: no orphan / quarantined blobs, and
    # the border / interpolated filters applied to df hold here too
    keys = df.dropna(subset=[COL_TRACK, COL_FRAME])[[COL_TRACK, COL_FRAME]].astype(int)
    nm = nm.merge(keys.drop_duplicates(), on=[COL_TRACK, COL_FRAME], how="inner")
    nm = nm.dropna(subset=["nii", "area_px"])
    if nm.empty:
        raise ValueError("No nuclei with finite NII / area to plot.")

    area = nm["area_px"].to_numpy(dtype=float)
    if pixel_size != 1.0:
        area = area * (pixel_size ** 2)
    nii = nm["nii"].to_numpy(dtype=float)
    tracks = nm["track_id"].to_numpy(dtype=int)
    nm_frames = nm["frame"].to_numpy(dtype=int)

    outcomes = _final_outcome_per_track(df)
    colors = np.array([TRAJ_OUTCOME_COLORS.get(outcomes.get(int(t), "none"),
                                               _TRAJ_DEFAULT_COLOR) for t in tracks])

    if max_points and len(nii) > max_points:
        idx = np.random.choice(len(nii), int(max_points), replace=False)
        area, nii, colors = area[idx], nii[idx], colors[idx]
        tracks, nm_frames = tracks[idx], nm_frames[idx]

    fig, ax = plt.subplots(figsize=(9, 8))
    tag_points(ax.scatter(nii, area, c=colors, s=12, alpha=0.5, edgecolors="none"),
               tracks, nm_frames)

    from matplotlib.lines import Line2D
    seen = set(outcomes.values())
    handles = [Line2D([0], [0], marker="o", linestyle="", markersize=7,
                      color=TRAJ_OUTCOME_COLORS[o], label=TRAJ_OUTCOME_LABELS[o])
               for o in TRAJ_OUTCOME_COLORS
               if o in seen]
    if handles:
        ax.legend(handles=handles, title="Outcome", loc="upper right",
                  fontsize=9, framealpha=0.9)

    ax.set_xlabel(pretty("nii"))
    ax.set_ylabel(f"Area ({'µm²' if pixel_size != 1.0 else 'px²'})")
    ax.set_title("Nuclear Morphometry — Area vs NII (one point per cell-frame)",
                 fontweight="bold")
    ax.grid(alpha=0.3)
    return fig


# ---------------------------------------------------------------------------
# Standard research plots (operate on the per-track summary)
# ---------------------------------------------------------------------------
def time_unit(frame_interval):
    return "min" if frame_interval != 1.0 else "frames"


def length_unit(pixel_size):
    return "um" if pixel_size != 1.0 else "px"


def lifetime_figure(summary, frame_interval):
    summary = summary.set_index(COL_TRACK, drop=False)
    treat_groups = {t: summary.loc[summary[COL_TREATMENT] == t, "lifetime"]
                    for t in summary[COL_TREATMENT].unique()}
    mito_groups = {
        "mitotic": summary.loc[summary.is_mitotic, "lifetime"],
        "non-mitotic": summary.loc[~summary.is_mitotic, "lifetime"],
    }
    unit = time_unit(frame_interval)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    box_with_points(axes[0], treat_groups, "Lifetime by phase", f"Lifetime ({unit})")
    box_with_points(axes[1], mito_groups, "Lifetime: mitotic vs non-mitotic", f"Lifetime ({unit})")
    return fig


def migration_figure(summary, pixel_size, frame_interval):
    summary = summary.set_index(COL_TRACK, drop=False)
    lu, tu = length_unit(pixel_size), time_unit(frame_interval)
    groups = sorted(summary[COL_TREATMENT].unique())
    speed = {t: summary.loc[summary[COL_TREATMENT] == t, "mean_speed"] for t in groups}
    disp = {t: summary.loc[summary[COL_TREATMENT] == t, "net_displacement"] for t in groups}
    direction = {t: summary.loc[summary[COL_TREATMENT] == t, "directionality"] for t in groups}
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    box_with_points(axes[0], speed, "Mean speed", f"Speed ({lu}/{tu})")
    box_with_points(axes[1], disp, "Net displacement", f"Displacement ({lu})")
    box_with_points(axes[2], direction, "Directionality ratio", "Net / total path")
    return fig


def motility_figure(summary, pixel_size, frame_interval):
    summary = summary.set_index(COL_TRACK, drop=False)
    """Boxplots of the richer motility metrics by experiment phase."""
    lu, tu = length_unit(pixel_size), time_unit(frame_interval)
    groups = sorted(summary[COL_TREATMENT].unique())

    def by_group(col):
        return {t: summary.loc[summary[COL_TREATMENT] == t, col].dropna() for t in groups}

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    box_with_points(axes[0], by_group("diffusion_coeff"),
                    "Diffusion coefficient", f"D ({lu}^2/{tu})")
    box_with_points(axes[1], by_group("persistence_time"),
                    "Persistence time", f"Time ({tu})")
    box_with_points(axes[2], by_group("mean_turning_angle"),
                    "Mean turning angle", "Angle (rad)")
    box_with_points(axes[3], by_group("confinement_ratio"),
                    "Confinement ratio", "Net / total path")
    return fig


def outcomes_figure(summary):
    counts = summary["final_outcome"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    # colour by outcome (same palette as every other plot), not by rank
    colors = [TRAJ_OUTCOME_COLORS.get(str(o), _TRAJ_DEFAULT_COLOR) for o in counts.index]
    ax.bar(counts.index, counts.values, color=colors)
    ax.set_title("Track outcome distribution", fontweight="bold")
    ax.set_ylabel("Number of tracks")
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(v), ha="center", va="bottom", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    return fig, counts


def growth_figure(df, treatment_config, max_frame):
    valid = df.dropna(subset=[COL_TRACK, COL_FRAME]).copy()
    valid = valid[valid[COL_TRACK] > 0]
    counts = valid.groupby(COL_FRAME)[COL_TRACK].nunique()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(counts.index, counts.values, color="#4C72B0", linewidth=2)
    ax.set_title("Population growth (unique cells per frame)", fontweight="bold")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Cell count")
    ax.grid(alpha=0.3)
    shade_treatment(ax, treatment_config, max_frame)
    return fig


def division_figure(df, treatment_config, max_frame):
    """Divisions per frame, one event per MOTHER (not per daughter).

    A division yields two daughters, each carrying parent_id on its first row,
    so counting daughters reported every division twice. The event frame is the
    first frame of the mother's earliest daughter.
    """
    links = df[df[COL_PARENT] > 0]
    if links.empty:
        return None
    birth = links.groupby(COL_TRACK)[COL_FRAME].min()          # per daughter
    mother = links.groupby(COL_TRACK)[COL_PARENT].first().astype(int)
    division = birth.groupby(mother).min()                     # per mother
    events = division.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(events.index, events.values, color="#C44E52", width=0.9)
    ax.set_title("Division events over time", fontweight="bold")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Number of divisions")
    ax.grid(axis="y", alpha=0.3)
    shade_treatment(ax, treatment_config, max_frame)
    return fig, int(events.sum())


def msd_figure(df, pixel_size, frame_interval, max_lag=20):
    valid = df.dropna(subset=[COL_TRACK, COL_FRAME, COL_X, COL_Y]).copy()
    valid[COL_TRACK] = valid[COL_TRACK].astype(int)
    valid = valid[valid[COL_TRACK] > 0].sort_values([COL_TRACK, COL_FRAME])
    if valid.empty:
        return None
    ps = pixel_size
    lag_values = {lag: [] for lag in range(1, max_lag + 1)}
    for _, g in valid.groupby(COL_TRACK):
        g = g.drop_duplicates(COL_FRAME)
        # lags in real frames, not rows (see analysis.frame_lag_pairs)
        lags, msd = analysis.msd_by_lag(g[COL_FRAME].to_numpy(dtype=float),
                                        g[COL_X].to_numpy(dtype=float) * ps,
                                        g[COL_Y].to_numpy(dtype=float) * ps, max_lag)
        for lag, v in zip(lags.astype(int), msd):
            lag_values[int(lag)].append(v)
    lags = [lag for lag in lag_values if lag_values[lag]]
    if not lags:
        return None
    msd = [np.mean(lag_values[lag]) for lag in lags]
    tu, lu = time_unit(frame_interval), length_unit(pixel_size)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(np.array(lags) * frame_interval, msd, "o-", color="#4C72B0", linewidth=2)
    ax.set_title("Ensemble mean squared displacement", fontweight="bold")
    ax.set_xlabel(f"Time lag ({tu})")
    ax.set_ylabel(f"MSD ({lu}^2)")
    ax.grid(alpha=0.3)
    return fig


def area_figure(summary, df, mask, pixel_size, treatment_config, max_frame):
    summary = summary.set_index(COL_TRACK, drop=False)
    lu = length_unit(pixel_size)
    area_groups = {t: summary.loc[summary[COL_TREATMENT] == t, "mean_area"]
                   for t in sorted(summary[COL_TREATMENT].unique())}
    per_frame = _table_areas(df, mask, pixel_size ** 2).groupby(COL_FRAME)["area"].mean()
    frames, mean_areas = per_frame.index.tolist(), per_frame.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    box_with_points(axes[0], area_groups, "Mean area by phase", f"Area ({lu}^2)")
    axes[1].plot(frames, mean_areas, color="#4C72B0", linewidth=2)
    axes[1].set_title("Mean cell area over time", fontweight="bold")
    axes[1].set_xlabel("Frame")
    axes[1].set_ylabel(f"Mean area ({lu}^2)")
    axes[1].grid(alpha=0.3)
    shade_treatment(axes[1], treatment_config, max_frame)
    return fig
