"""Every plot button of the Statistics tab, with every choice of its dropdowns.

Runs with ``matplotlib.cm.get_cmap`` removed, as in matplotlib >= 3.9 where it
is gone (the "module 'matplotlib.cm' has no attribute 'get_cmap'" error).
Any exception or error message from a plot counts as a failure.
"""
import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import sys
import tempfile
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm
import matplotlib.pyplot as plt
import napari
import numpy as np

from curator import app  # noqa: F401  (creates the QApplication first)
from curator import data_io, treatment as treat, ui
from curator.config import Thresholds
from curator.state import CuratorState
from test_ui_smoke import _session, _click


def _button_text(prefix):
    from qtpy.QtWidgets import QApplication, QPushButton
    for w in QApplication.allWidgets():
        if isinstance(w, QPushButton) and w.text().startswith(prefix):
            return w.text()
    return ""

if hasattr(matplotlib.cm, "get_cmap"):
    del matplotlib.cm.get_cmap                # behave like matplotlib >= 3.9

# a choice that legitimately has nothing to draw on 4 frames is not a bug
OK_MESSAGES = ("No valid tracks", "No data", "not enough", "Need at least",
               "No divisions", "Put a cell ID", "Select ID", "is not in the table")


def main():
    from qtpy.QtWidgets import QApplication, QComboBox, QLabel
    problems, seen = [], []

    def _err(msg, *a, **k):
        seen.append(f"{str(msg)[:40]} <- {where[0]}")
        if not any(s.lower() in str(msg).lower() for s in OK_MESSAGES):
            problems.append(f"{where[0]}: {msg}")
    ui.show_error = _err
    sys.excepthook = lambda t, v, tb: problems.append(
        f"{where[0]}: {''.join(traceback.format_exception(t, v, tb))}")
    plt.show = lambda *a, **k: None
    where = ["setup"]

    work = tempfile.mkdtemp()
    csv, mask_path, T = _session(work)
    df, masks, images, *_ = data_io.load_data(csv, mask_path, mask_path, None)
    napari.run = lambda *a, **k: None
    # the session's "raw" image is its own mask (0 around every nucleus), which
    # leaves every C/N ratio empty; give it real-looking intensities instead
    images = np.random.default_rng(0).integers(100, 4000, images.shape).astype(np.uint16)
    df.loc[df["track_id"] == 2, "parent_id"] = 1     # one division, for the lineage plots
    df.loc[df["track_id"] == 1, "final_outcome"] = "Mitosis"
    viewer = ui.build_viewer(CuratorState(df, masks), images, csv,
                             mask_path, work, treat.default_config(),
                             Thresholds(min_valid_frames=1), None)
    _click("Compute C/N ratio")                       # fluorescence columns too

    def combos(label):
        out = []
        for lab in QApplication.allWidgets():
            if isinstance(lab, QLabel) and lab.text() == label:
                out += lab.parent().findChildren(QComboBox)[:1]
        assert out, f"no dropdown labelled {label!r}"
        return out

    def combo(label):
        return combos(label)[0]

    def items(cb):
        return [cb.itemText(i) for i in range(cb.count())]

    from matplotlib.backend_bases import MouseEvent as _ME
    from curator import stats as _stats
    _shown, _show = [], _stats.show
    def _record(fig):
        _show(fig)
        _shown.append(fig)
    _stats.show = _record
    hover = {}                                # plot -> label the mouse found

    def _hover_first_point(fig):
        """Move the mouse onto the first labelled point/line; return the tooltip."""
        fig.canvas.draw()
        empty = [False]
        for ax in fig.axes:
            for art in sorted((*ax.collections, *ax.lines), key=lambda a: -a.get_zorder()):
                if getattr(art, "point_labels", None) is None and not art.get_gid():
                    continue
                if hasattr(art, "get_offsets"):
                    pts = art.get_offsets()
                else:
                    pts = np.column_stack(art.get_data())
                pts = np.asarray(pts, dtype=float)
                pts = pts[np.isfinite(pts).all(axis=1)] if len(pts) else pts
                if not len(pts):
                    empty[0] = True                # labelled, but every value is NaN
                    continue
                px, py = ax.transData.transform(pts[0])
                fig.canvas.callbacks.process(
                    "motion_notify_event", _ME("motion_notify_event", fig.canvas, px, py))
                tips = [t for t in ax.texts if t.get_visible() and t.get_text()
                        and type(t).__name__ == "Annotation" and t.get_bbox_patch()]
                return tips[-1].get_text() if tips else "(no tooltip)"
        return "(all NaN)" if empty[0] else None

    def press(tag, button):
        where[0] = tag
        _shown.clear()
        _click(button)
        for fig in _shown:
            hover[tag] = _hover_first_point(fig)
        plt.close("all")

    n = 0
    # -- quick statistics (dialog/file buttons are covered elsewhere)
    for b in ("Lifetime", "Migration", "Motility", "Area", "Population growth",
              "Outcome distribution", "Division events over time",
              "Mean squared displacement", "Plot NMA", "Show lineage tree plot"):
        try:
            press(b, b)
            n += 1
        except AssertionError:
            problems.append(f"button {b!r} not found")

    # -- temporal gradient: every quantity x every grouping
    qy, gx = combo("Quantity (Y):"), combo("Group boxes by (X):")
    for g in items(gx):
        gx.setCurrentText(g)
        for y in items(qy):
            qy.setCurrentText(y)
            press(f"gradient {y} by {g}", "Plot boxplot + temporal gradient")
            n += 1

    # -- trajectories: every mode, and every quantity / window metric it uses
    mode = combo("Plot type:")
    for m in items(mode):
        mode.setCurrentText(m)
        if m in ("timeseries", "cumulative"):
            ty = [cb for cb in combos("Quantity (Y):") if cb is not qy][0]
            for y in items(ty):
                ty.setCurrentText(y)
                press(f"trajectories {m} {y}", "Plot trajectories")
                n += 1
        elif m == "window":
            wk = combo("Window metric:")
            for k in items(wk):
                wk.setCurrentText(k)
                press(f"trajectories window {k}", "Plot trajectories")
                n += 1
        else:
            press(f"trajectories {m}", "Plot trajectories")
            n += 1

    # -- custom plot: both sources, every Y, every grouping, both kinds
    src, cx, cy = combo("Data source:"), combo("X axis:"), combo("Y axis:")
    grp, kind = combo("Group by:"), combo("Kind:")
    for s in items(src):
        src.setCurrentText(s)
        cx.setCurrentIndex(0)
        for y in items(cy):
            cy.setCurrentText(y)
            for g in items(grp):
                grp.setCurrentText(g)
                for k in items(kind):
                    kind.setCurrentText(k)
                    press(f"custom [{s}] {cx.currentText()} vs {y} by {g} ({k})",
                          "Plot custom")
                    n += 1

    # -- readout windows: hover names the track, a click selects it, a click
    # elsewhere or a drag moves the movie, Focus drives the viewer's focus mode
    from matplotlib.backend_bases import MouseEvent
    where[0] = "readout windows"
    sys.excepthook = sys.__excepthook__
    _click("Measure nuclear texture")
    for title, col in (("C/N ratio over time", "raw_video_cn_ratio"),
                       ("Nuclear texture over time", "raw_video_nuc_median")):
        dlg = [w for w in QApplication.topLevelWidgets() if w.windowTitle() == title]
        assert dlg and dlg[0].isVisible(), f"{title} did not open after measuring"
        dlg = dlg[0]
        assert dlg.col.currentText() == col, dlg.col.currentText()
        has = sorted(int(t) for t, v in dlg.df.groupby("track_id")[col]
                     if v.notna().any())                  # a cell with no value has no line
        assert sorted(dlg.lines) == has, (sorted(dlg.lines), has)
        tid = 3
        dlg.canvas.draw()
        ln = dlg.lines[tid]
        x, y = ln.get_xdata()[1], ln.get_ydata()[1]
        px, py = dlg.ax.transData.transform((x, y))
        dlg._move(MouseEvent("motion_notify_event", dlg.canvas, px, py))
        assert dlg._tip.get_visible() and dlg._tip.get_text() == f"track {tid}"
        dlg._press(MouseEvent("button_press_event", dlg.canvas, px, py, button=1))
        assert dlg.selected == tid and ln.get_linewidth() > 2
        lo, hi = dlg.ax.get_ylim()
        ex, ey = dlg.ax.transData.transform((3, hi - (hi - lo) * 0.01))
        dlg._press(MouseEvent("button_press_event", dlg.canvas, ex, ey, button=1))
        assert viewer.dims.current_step[0] == 3, "click off the lines did not move the movie"
        dlg._move(MouseEvent("motion_notify_event", dlg.canvas,
                             *dlg.ax.transData.transform((2, hi - (hi - lo) * 0.01))))
        assert viewer.dims.current_step[0] == 2, "drag did not move the movie"
        dlg._release(None)
        viewer.dims.set_current_step(0, 1)
        assert list(dlg._vline.get_xdata()) == [1, 1]
        dlg.focus.setChecked(True)
        assert _button_text("Focus mode: ON").startswith(f"Focus mode: ON (ID {tid})"), \
            "Focus box did not focus the selected cell"
        dlg.focus.setChecked(False)
        assert _button_text("Focus mode: OFF")
    # every plot that draws one mark per cell must name the cell under the mouse
    per_cell = ["Lifetime", "Migration", "Motility", "Area", "Plot NMA",
                "Show lineage tree plot"] + \
        [k for k in hover if k.startswith(("gradient", "trajectories"))] + \
        [k for k in hover if k.startswith("custom") and "(scatter)" in k]
    for k in per_cell:
        if k in hover and not str(hover[k]).startswith(("track ", "(all NaN)")):
            problems.append(f"hover on {k}: {hover[k]!r}")
    print("hover examples:", {k: hover[k] for k in list(hover)[:6]})
    viewer.close()
    from collections import Counter
    for m, c in Counter(s[:160] for s in seen).most_common(): print("MSG", c, m)
    print(f"{n} plots drawn; {len(seen)} messages, {len(problems)} problems")
    for p in problems[:40]:
        print("PROBLEM", p)
    assert not problems, f"{len(problems)} plots failed"
    print("ALL PLOTS OK")


if __name__ == "__main__":
    try:
        main()
    finally:
        sys.excepthook = sys.__excepthook__     # the plots' hook must not hide this
