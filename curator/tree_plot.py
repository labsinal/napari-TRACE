"""Lineage tree plot (extracted, uses the shared lineage classifier).

Performance notes
-----------------
The nodes are drawn with a SINGLE vectorized ``scatter`` call rather than one
``scatter`` per node: on a dense dataset (thousands of cells) the per-node
version took minutes (each call builds a separate matplotlib artist), which
showed up as the viewer hanging when "Show lineage tree plot" was clicked.

A tree with thousands of nodes is also illegible, so by default only the
largest families (those with the most members, i.e. real division trees) are
drawn, up to ``max_families`` / ``max_nodes``. Single-cell "families" (flagged
but unlinked) are excluded by default since they carry no genealogy; pass
``include_singles=True`` to show them too.
"""

from __future__ import annotations

import sys

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from . import lineage
from .config import (COL_TRACK, COL_FRAME, COL_OUTCOME, OUTCOME_EXIT, OUTCOME_DEATH,
                     OUTCOME_SENESCENCE, OUTCOME_DEATH_OR_SENESCENCE)


def lineage_tree_figure(df, max_families=60, max_nodes=400,
                        include_singles=False, time_table=None):
    """Draw cell lineage trees, biggest families first.

    Parameters
    ----------
    max_families : int
        Cap on how many families (distinct roots) to draw, largest first.
    max_nodes : int
        Hard cap on total nodes drawn; families are added largest-first until
        this is reached, so the figure stays legible and fast.
    include_singles : bool
        Include one-cell families (flagged but with no parent/children).
    time_table : DataFrame, optional
        curator.timeaxis table (``frame``, ``tempo_h``): the y axis is then in
        real hours instead of frames.

    The y axis is time: each dot is where the cell first appears and its line
    runs to its last frame; links are right angles. Colour is how long the cell
    was seen (blue short, red long). A cell still there in the last frame ends in
    an arrow and one that left the field a bar (both times are only a minimum);
    one that died ends in an X, a senescent one in a square, a pre-0.12
    "Death/Senescence" in a plus. Lines ending in a division have no mark.
    Returns the matplotlib Figure, or None if there is nothing to draw.
    """
    groups = lineage.classify_lineage(df)
    if not groups.all_nodes:
        return None
    children_of = groups.children_of

    # Build each family (root -> set of member nodes) so we can rank by size.
    p_of = lineage.parent_of(df)
    root_cache: dict[int, int] = {}
    members_by_root: dict[int, set] = {}
    for node in groups.all_nodes:
        r = lineage._root_in_map(p_of, int(node), root_cache)
        members_by_root.setdefault(r, set()).add(int(node))

    # Optionally drop single-cell families (no genealogy to show).
    families = [(r, m) for r, m in members_by_root.items()
                if include_singles or len(m) > 1]
    if not families:
        # Everything is a single; fall back to showing singles so the user sees
        # something rather than an empty plot.
        families = list(members_by_root.items())
    # Largest families first.
    families.sort(key=lambda rm: len(rm[1]), reverse=True)

    # Select families up to the node/family caps.
    selected_roots = []
    total = 0
    for r, m in families:
        if len(selected_roots) >= max_families or total + len(m) > max_nodes:
            break
        selected_roots.append(r)
        total += len(m)
    if not selected_roots:  # the very first family already exceeds max_nodes
        selected_roots = [families[0][0]]
    n_families_total = len(families)
    truncated = len(selected_roots) < n_families_total

    # Time of each cell: first and last frame it appears in (hours when a time
    # table is given). The y axis is that time, so a dot sits where the cell is
    # born and its vertical line runs until it divides, dies or the movie ends.
    span = df.groupby(COL_TRACK)[COL_FRAME].agg(["min", "max"])
    # How each line ends: an X if the cell died, a bar if it left the field, an
    # arrow if it is still there in the last frame (exit and arrow are censored:
    # the cell was alive when it stopped being seen, its time is a minimum).
    last_frame = int(df[COL_FRAME].max())
    fate = (df.sort_values(COL_FRAME).groupby(COL_TRACK)[COL_OUTCOME].last()
            if COL_OUTCOME in df.columns else None)
    fates = dict(fate.items()) if fate is not None else {}
    def _with(outcome):
        return {int(k) for k, o in fates.items() if o == outcome}
    died, left = _with(OUTCOME_DEATH), _with(OUTCOME_EXIT)
    senescent, either = _with(OUTCOME_SENESCENCE), _with(OUTCOME_DEATH_OR_SENESCENCE)
    alive = {int(k) for k, m in span["max"].items()
             if int(m) == last_frame and int(k) not in died | left | senescent | either}
    if time_table is not None:
        hours = time_table.set_index("frame")["tempo_h"]
        span = span.apply(lambda col: col.map(hours))
        unit = "h"
    else:
        unit = "frame"
    t0 = {int(k): float(v) for k, v in span["min"].items()}
    t1 = {int(k): float(v) for k, v in span["max"].items()}

    # x layout: leaves left to right, a parent centred over its children.
    sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))
    pos_x, visited = {}, set()
    leaf_x = [0]

    def layout_node(node):
        if node in visited:
            return
        visited.add(node)
        children = [c for c in children_of.get(node, []) if c in t0]
        if not children:
            pos_x[node] = leaf_x[0]
            leaf_x[0] += 1
        else:
            for c in children:
                layout_node(c)
            xs = [pos_x[c] for c in children if c in pos_x]
            pos_x[node] = sum(xs) / len(xs) if xs else leaf_x[0]
            if not xs:
                leaf_x[0] += 1

    for r in selected_roots:
        if r in t0:
            layout_node(r)
            leaf_x[0] += 1

    drawn = [n for n in pos_x if n in t0]
    if not drawn:
        return None
    fig, ax = plt.subplots(figsize=(12, 8))
    title = "Cell lineages"
    if truncated:
        title += f" (showing {len(selected_roots)} of {n_families_total} families, biggest first)"
    ax.set_title(title, fontsize=15, fontweight="bold", pad=20)

    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    life = np.array([t1[n] - t0[n] for n in drawn], dtype=float)
    norm = Normalize(vmin=float(life.min()), vmax=float(max(life.max(), life.min() + 1e-9)))
    cmap = matplotlib.colormaps["coolwarm"]        # blue = short life, red = long

    # End marks sit half a frame past the last appearance, so a cell born in
    # the last frame (or seen once) does not hide its dot under its mark.
    step = (float(time_table.attrs.get("modal_interval_h", 1.0))
            if time_table is not None else 1.0)
    marked = alive | left | died | senescent | either
    end_y = {n: t1[n] + (0.5 * step if n in marked else 0.0) for n in drawn}
    # Life lines: one vertical segment per cell, birth -> last appearance.
    # point_labels: hovering a life line or a dot names the track (stats.show)
    names = [f"track {int(n)}" for n in drawn]
    ax.add_collection(LineCollection(
        [[(pos_x[n], t0[n]), (pos_x[n], end_y[n])] for n in drawn],
        colors=cmap(norm(life)), linewidths=3.0, zorder=1)).point_labels = names
    # Division links, right angles only: across at the parent's last time,
    # then down to the daughter's birth.
    links = []
    for p, children in children_of.items():
        if p not in pos_x:
            continue
        for c in children:
            if c in pos_x:
                links.append([(pos_x[p], t1[p]), (pos_x[c], t1[p]), (pos_x[c], t0[c])])
    if links:
        ax.add_collection(LineCollection(links, colors="gray", linewidths=1.5, zorder=1))

    # Nodes: ONE vectorized scatter for all of them (the key speedup), at birth.
    xs = np.array([pos_x[n] for n in drawn], dtype=float)
    ys = np.array([t0[n] for n in drawn], dtype=float)
    # Small fixed dots with the label beside them: a label inside the dot does
    # not fit ("1.1.1") and big dots overlap when a daughter is born one frame
    # after her mother or sisters sit one column apart.
    sc = ax.scatter(xs, ys, s=70, c=life, cmap=cmap, norm=norm,
                    edgecolors="#2C3E50", linewidth=1.2, zorder=3)
    sc.point_labels = names
    cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(f"time alive in the movie ({unit}s)")
    # End marks, coloured like the cell's line.
    from matplotlib.lines import Line2D
    handles = []
    for group, marker, text in ((alive, "v", "still there at the end of the movie"),
                                (left, "_", "left the field"),
                                (died, "x", "died"),
                                (senescent, "s", "senescent"),
                                (either, "+", "died or senescent (pre-0.12 label, re-flag)")):
        sel = [n for n in drawn if n in group]
        if not sel:
            continue
        ax.scatter([pos_x[n] for n in sel], [end_y[n] for n in sel], marker=marker,
                   s=110, c=[t1[n] - t0[n] for n in sel], cmap=cmap, norm=norm,
                   linewidths=2.5, zorder=2)
        handles.append(Line2D([], [], color="#2C3E50", marker=marker, linestyle="",
                              markersize=9, markeredgewidth=2.5, label=text))
    if handles:      # in a strip of its own under the plot, never over the data
        fig.legend(handles=handles, loc="lower center", ncol=len(handles),
                   frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.005))
    # Labels: the genealogy path (1 -> 1.1, 1.2 -> 1.1.1 ...) derived from
    # parent_id, NOT the raw track_id. This is purely a display translation;
    # IDs and the mask are never rewritten. The real track_id goes on a second
    # line so cells can still be located in the curator.
    hlabels = lineage.hierarchical_labels(df)
    if len(drawn) <= 200:
        for n in drawn:
            ax.annotate(f"{hlabels.get(n, str(n))}\nid {n}", (pos_x[n], t0[n]),
                        xytext=(6, 0), textcoords="offset points", ha="left",
                        va="center", fontsize=7, linespacing=1.0, color="#1A252F",
                        zorder=4)

    # Set limits explicitly (LineCollection/scatter don't autoscale reliably).
    ends = [end_y[n] for n in drawn]
    pad = max(1.0, 0.05 * (max(ends) - min(ys)))
    ax.set_xlim(min(xs) - 1, max(xs) + 1)
    ax.set_ylim(max(ends) + pad, min(ys) - pad)      # time runs downwards
    ax.set_ylabel(f"time ({'hours' if unit == 'h' else 'frame'})")
    ax.set_xticks([])
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(rect=(0, 0.06 if handles else 0, 1, 1))
    return fig
