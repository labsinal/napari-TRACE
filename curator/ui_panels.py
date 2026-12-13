"""
Auxiliary Qt panels used by the main UI.

  * DiagnosticsDialog - navigable visual diagnostics: distributions
    of track lifetime, per-frame displacement and divisions, plus clickable
    lists of flagged cells that jump the viewer to the offending frame/cell.
  * RelinkDialog - review and approve assisted gap-relink suggestions.

These import Qt and so are only loaded inside the napari environment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtpy.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem,
    QLabel, QPushButton, QTabWidget, QWidget, QSpinBox, QComboBox,
    QTableWidget, QTableWidgetItem, QSplitter, QFileDialog, QSlider, QCheckBox,
)
from qtpy.QtCore import Qt

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from . import analysis
from .config import COL_TRACK, COL_FRAME, COL_X, COL_Y, COL_PARENT, COL_OUTCOME


class DiagnosticsDialog(QDialog):
    """Visual, navigable replacement for the console diagnostic report."""

    def __init__(self, viewer, state, report, summary, thresholds, jump_cb,
                 parent=None, initial_tab=0):
        super().__init__(parent)
        self.setWindowTitle("Diagnostics")
        self.resize(720, 640)
        self.viewer = viewer
        self.state = state
        self.report = report
        self.summary = summary
        self.thresholds = thresholds
        self.jump_cb = jump_cb

        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        layout.addWidget(tabs)

        tabs.addTab(self._distributions_tab(), "Distributions")
        tabs.addTab(self._anomaly_list_tab(), "Flagged cells")
        tabs.addTab(self._morphology_tab(), "Morphology")
        tabs.addTab(self._mass_balance_tab(), "Mass balance")
        tabs.setCurrentIndex(int(initial_tab))

        hint = QLabel("Double-click any listed cell to jump to its frame and select it.")
        hint.setWordWrap(True)
        layout.addWidget(hint)

    # -- distributions -------------------------------------------------
    def _distributions_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        fig = Figure(figsize=(7, 6))
        canvas = FigureCanvas(fig)
        v.addWidget(canvas)

        df = self.state.df
        ax1 = fig.add_subplot(311)
        if not self.summary.empty:
            ax1.hist(self.summary["lifetime"].dropna().values, bins=30, color="#4C72B0")
        ax1.set_title("Track lifetime (tails = suspicious)", fontsize=10, fontweight="bold")
        ax1.set_ylabel("count")

        ax2 = fig.add_subplot(312)
        steps = []
        d = df.dropna(subset=[COL_TRACK, COL_FRAME, COL_X, COL_Y]).sort_values([COL_TRACK, COL_FRAME])
        for _, g in d.groupby(COL_TRACK):
            x = g[COL_X].to_numpy(dtype=float)
            y = g[COL_Y].to_numpy(dtype=float)
            if len(x) > 1:
                steps.append(np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2))
        if steps:
            allsteps = np.concatenate(steps)
            ax2.hist(allsteps, bins=40, color="#DD8452")
            ax2.axvline(self.thresholds.max_jump_px, color="red", linestyle="--",
                        label=f"jump threshold {self.thresholds.max_jump_px:.0f}px")
            ax2.legend(fontsize=8)
        ax2.set_title("Per-frame displacement", fontsize=10, fontweight="bold")
        ax2.set_ylabel("count")

        ax3 = fig.add_subplot(313)
        links = df[df[COL_PARENT] > 0]
        if not links.empty:
            birth = links.groupby(COL_TRACK)[COL_FRAME].min()
            events = birth.value_counts().sort_index()
            ax3.bar(events.index, events.values, color="#C44E52")
        ax3.set_title("Divisions per frame", fontsize=10, fontweight="bold")
        ax3.set_xlabel("frame")
        ax3.set_ylabel("count")

        fig.tight_layout()
        return w

    # -- anomaly lists -------------------------------------------------
    def _anomaly_list_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        lst = QListWidget()
        v.addWidget(lst)

        def add_section(title, ids):
            header = QListWidgetItem(f"— {title} ({len(ids)}) —")
            header.setFlags(Qt.NoItemFlags)
            lst.addItem(header)
            for tid in ids:
                first = self._first_frame_of(int(tid))
                it = QListWidgetItem(f"  cell {int(tid)}  (frame {first})")
                it.setData(Qt.UserRole, (first, int(tid)))
                lst.addItem(it)

        add_section("Short tracks", self.report.short)
        add_section("Gaps (vanished then returned)", self.report.gaps)
        add_section("Impossible jumps", self.report.jumps)

        # Lineage violations as informational rows.
        from . import lineage as lin
        viols = lin.validate_lineage(self.state.df)
        if not viols.is_empty():
            header = QListWidgetItem(f"— Lineage violations ({len(viols.messages())}) —")
            header.setFlags(Qt.NoItemFlags)
            lst.addItem(header)
            for m in viols.messages():
                lst.addItem(QListWidgetItem(f"  {m}"))

        lst.itemDoubleClicked.connect(self._on_item)
        return w

    def _mass_balance_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(QLabel(
            "Frame transitions whose cell-count change is not explained by "
            "divisions, exits/deaths or border entries.\n"
            "Positive residual = likely split / spurious object; "
            "negative = likely fusion / dropped cell.\n"
            "Double-click to jump to the earlier frame of the transition."))
        lst = QListWidget()
        v.addWidget(lst)
        rep = analysis.check_mass_conservation(
            self.state.df, self.state.mask, self.thresholds)
        if rep.is_empty():
            lst.addItem(QListWidgetItem("No unexplained count changes found."))
        else:
            for r in rep.rows:
                kind = ("split/appearance" if r["residual"] > 0
                        else "fusion/disappearance")
                bits = []
                if r["unexplained_appeared"]:
                    bits.append(f"+{sorted(r['unexplained_appeared'])}")
                if r["unexplained_disappeared"]:
                    bits.append(f"-{sorted(r['unexplained_disappeared'])}")
                detail = ("  " + " ".join(bits)) if bits else ""
                it = QListWidgetItem(
                    f"frame {r['frame']}->{r['frame']+1}  "
                    f"count {r['n_prev']}->{r['n_curr']}  "
                    f"(obs {r['observed_delta']:+d}, exp {r['expected_delta']:+d}, "
                    f"res {r['residual']:+d}, {kind}){detail}")
                # Jump to the earlier frame; preselect an unexplained cell if any.
                pick = (sorted(r["unexplained_disappeared"])
                        or sorted(r["unexplained_appeared"]))
                tid = int(pick[0]) if pick else None
                it.setData(Qt.UserRole, (int(r["frame"]), tid))
                lst.addItem(it)
        lst.itemDoubleClicked.connect(self._on_item)
        return w

    def _morphology_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        lst = QListWidget()
        v.addWidget(lst)
        me = analysis.detect_morphology_errors(self.state.mask, self.thresholds)
        if me.empty:
            lst.addItem(QListWidgetItem("No morphology anomalies found."))
        else:
            for _, row in me.iterrows():
                it = QListWidgetItem(
                    f"frame {int(row['frame'])}  cell {int(row['track_id'])}  "
                    f"area={row['area']:.0f}  sol={row['solidity']:.2f}  "
                    f"ecc={row['eccentricity']:.2f}  [{row['reason']}]")
                it.setData(Qt.UserRole, (int(row["frame"]), int(row["track_id"])))
                lst.addItem(it)
        lst.itemDoubleClicked.connect(self._on_item)
        return w

    # -- helpers -------------------------------------------------------
    def _first_frame_of(self, tid):
        g = self.state.df[self.state.df[COL_TRACK] == tid]
        if g.empty:
            return 0
        return int(g[COL_FRAME].min())

    def _on_item(self, item):
        data = item.data(Qt.UserRole)
        if data:
            frame, tid = data
            self.jump_cb(frame, tid)


class CellPairingDialog(QDialog):
    """Navigable list of nucleus <-> whole-cell pairing problems.

    ``items`` are (frame, nucleus_id, cell_label, text); double-click jumps to
    the frame and selects both labels. Non-modal, so the user can paint the
    whole-cell layer while the list stays open.
    """

    def __init__(self, header, items, pick_cb, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Nucleus <-> cell pairing review")
        self.resize(620, 460)
        layout = QVBoxLayout(self)
        lbl = QLabel(header)
        lbl.setWordWrap(True)
        layout.addWidget(lbl)
        self.lst = QListWidget()
        for frame, nid, cid, text in items:
            it = QListWidgetItem(text)
            it.setData(Qt.UserRole, (frame, nid, cid))
            self.lst.addItem(it)
        self.lst.itemDoubleClicked.connect(
            lambda item: pick_cb(*item.data(Qt.UserRole)))
        layout.addWidget(self.lst)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        layout.addWidget(btn_close)


class CellNucleiDialog(QDialog):
    """Which nuclei belong to the cell of nucleus [A] in the current frame.

    Like the lineage editor: it only reads ``state.df`` (``cell_label`` and
    ``cell_link``) and delegates every change to ``edit_cb``, which records a
    manual link over the chosen frame range, re-pairs and registers one Ctrl+Z.
    """

    SCOPES = ("This frame", "From this frame on", "Whole movie")

    def __init__(self, parent, state, tid, frame_cb, edit_cb, jump_cb):
        super().__init__(parent)
        self.setWindowTitle(f"Cell <-> nuclei of {int(tid)}")
        self.state, self.tid = state, int(tid)
        self.frame_cb, self.edit_cb, self.jump_cb = frame_cb, edit_cb, jump_cb
        self.resize(420, 460)
        v = QVBoxLayout(self)
        self.header = QLabel("")
        self.header.setWordWrap(True)
        v.addWidget(self.header)
        v.addWidget(QLabel("Nuclei in this cell (double-click to jump):"))
        self.lst = QListWidget()
        self.lst.itemDoubleClicked.connect(
            lambda it: self.jump_cb(self.frame_cb(), it.data(Qt.UserRole)))
        v.addWidget(self.lst)
        srow = QHBoxLayout()
        srow.addWidget(QLabel("Apply to:"))
        self.scope = QComboBox()
        self.scope.addItems(self.SCOPES)
        srow.addWidget(self.scope)
        v.addLayout(srow)
        b_det = QPushButton("Remove selected nucleus from this cell")
        b_det.clicked.connect(self._detach)
        b_auto = QPushButton("Back to automatic")
        b_auto.clicked.connect(self._auto)
        v.addWidget(b_det)
        v.addWidget(b_auto)
        irow = QHBoxLayout()
        irow.addWidget(QLabel("Nucleus ID:"))
        self.id_spin = QSpinBox()
        self.id_spin.setRange(0, 2_000_000_000)
        irow.addWidget(self.id_spin)
        b_att = QPushButton("Attach nucleus to this cell")
        b_att.clicked.connect(self._attach)
        irow.addWidget(b_att)
        v.addLayout(irow)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        v.addWidget(self.status)
        b_close = QPushButton("Close")
        b_close.clicked.connect(self.accept)
        v.addWidget(b_close)
        self.refresh()

    def _cell(self):
        df, f = self.state.df, self.frame_cb()
        if "cell_label" not in df.columns:
            return f, 0
        row = df[(df[COL_FRAME] == f) & (df[COL_TRACK] == self.tid)]
        return f, (int(row["cell_label"].iloc[0]) if not row.empty else 0)

    def refresh(self):
        f, c = self._cell()
        df = self.state.df
        self.lst.clear()
        if not c:
            self.header.setText(f"Frame {f}: nucleus {self.tid} has no cell. Open this "
                                f"window on a nucleus of the target cell to attach it.")
            return
        here = df[(df[COL_FRAME] == f) & (df["cell_label"] == c)]
        kind = "multinucleated" if len(here) > 1 else "one nucleus"
        self.header.setText(f"Frame {f}: cell {c} ({kind}).")
        link = here["cell_link"] if "cell_link" in here.columns else ["auto"] * len(here)
        for n, k in zip(here[COL_TRACK], link):
            it = QListWidgetItem(f"nucleus {int(n)}  ({k})")
            it.setData(Qt.UserRole, int(n))
            self.lst.addItem(it)

    def _run(self, action, nucleus):
        f, c = self._cell()
        if action == "attach" and not c:
            return self.status.setText("Nucleus [A] has no cell in this frame.")
        if not nucleus:
            return self.status.setText("Select a nucleus (or type its ID).")
        self.status.setText(self.edit_cb(action, int(nucleus), c,
                                         self.scope.currentText(), f))
        self.refresh()

    def _selected(self):
        it = self.lst.currentItem()
        return it.data(Qt.UserRole) if it is not None else 0

    def _detach(self):
        self._run("detach", self._selected())

    def _auto(self):
        self._run("auto", self._selected())

    def _attach(self):
        self._run("attach", self.id_spin.value())


class ReadoutPlotDialog(QDialog):
    """A fluorescence readout over time, one line per cell, tied to the viewer.

    ``table_cb()`` -> DataFrame with track_id, frame and the readout columns;
    ``columns`` are the ones offered in **Plot**. Hovering a line names its
    track; clicking a line puts that track in [A] (``select_cb``) and highlights
    it; clicking or dragging elsewhere moves the movie (``jump_cb(frame)``).
    **Focus** calls ``focus_cb(on, tid)``: the viewer's focus mode on the
    selected cell. ``set_frame`` and ``set_selected`` follow the viewer.
    """

    def __init__(self, parent, title, table_cb, columns, default, jump_cb,
                 select_cb, focus_cb=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(900, 560)
        self.table_cb, self.jump_cb = table_cb, jump_cb
        self.select_cb, self.focus_cb = select_cb, focus_cb
        self.df, self.frame, self.selected = None, None, 0
        self.lines, self._vline, self._tip, self._dragging = {}, None, None, False
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("Plot:"))
        self.col = QComboBox()
        self.col.currentTextChanged.connect(lambda _t: self._plot())
        top.addWidget(self.col, 1)
        self.focus = QCheckBox("Focus")
        self.focus.toggled.connect(
            lambda on: self.focus_cb(on, self.selected) if self.focus_cb else None)
        top.addWidget(self.focus)
        lay.addLayout(top)
        self.fig = Figure(figsize=(9, 5))
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvas(self.fig)
        self.canvas.mpl_connect("button_press_event", self._press)
        self.canvas.mpl_connect("button_release_event", self._release)
        self.canvas.mpl_connect("motion_notify_event", self._move)
        lay.addWidget(self.canvas, 1)
        self.hint = QLabel("Hover a line to see its track; click a line to select it; "
                           "click or drag elsewhere to move the movie.")
        lay.addWidget(self.hint)
        self.refresh(columns, default)

    # ---- data ----
    def refresh(self, columns=None, default=None):
        """Reload the table (after a new measurement) and redraw."""
        self.df = self.table_cb()
        keep = default or self.col.currentText()
        if columns is not None:
            self.col.blockSignals(True)
            self.col.clear()
            self.col.addItems([c for c in columns if c in self.df.columns])
            if keep in columns:
                self.col.setCurrentText(keep)
            self.col.blockSignals(False)
        self._plot()

    def _plot(self):
        ax, c = self.ax, self.col.currentText()
        ax.clear()
        self.lines, self._vline, self._tip = {}, None, None
        if self.df is None or not c or c not in self.df:
            ax.text(0.5, 0.5, "Nothing measured yet", ha="center", va="center",
                    transform=ax.transAxes)
            self.canvas.draw_idle()
            return
        d = self.df[[COL_TRACK, COL_FRAME, c]].dropna()
        for tid, g in d.groupby(COL_TRACK):
            g = g.sort_values(COL_FRAME)
            (ln,) = ax.plot(g[COL_FRAME], g[c], lw=1.0, alpha=0.6,
                            gid=f"track {int(tid)}")
            self.lines[int(tid)] = ln
        ax.set_xlabel("frame")
        ax.set_ylabel(c)
        ax.set_title(f"{c}: {len(self.lines)} cells")
        x0 = self.frame if self.frame is not None else (d[COL_FRAME].min() if len(d) else 0)
        self._vline = ax.axvline(x0, color="#C44E52", lw=1, ls="--")
        self._tip = ax.annotate("", (0, 0), xytext=(8, 8), textcoords="offset points",
                                fontsize=8, visible=False,
                                bbox=dict(boxstyle="round", fc="w", alpha=0.9))
        self._style()
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _style(self):
        sel = self.selected if self.selected in self.lines else 0
        for tid, ln in self.lines.items():
            if not sel:
                ln.set_alpha(0.6), ln.set_linewidth(1.0), ln.set_zorder(2)
            elif tid == sel:
                ln.set_alpha(1.0), ln.set_linewidth(2.6), ln.set_zorder(5)
            else:
                ln.set_alpha(0.15), ln.set_linewidth(0.8), ln.set_zorder(2)

    # ---- follow the viewer ----
    def set_frame(self, frame):
        self.frame = int(frame)
        if self._vline is not None:
            self._vline.set_xdata([self.frame, self.frame])
            self.canvas.draw_idle()

    def set_selected(self, tid):
        self.selected = int(tid or 0)
        self._style()
        self.canvas.draw_idle()

    def set_focus(self, on):
        self.focus.blockSignals(True)
        self.focus.setChecked(bool(on))
        self.focus.blockSignals(False)

    # ---- mouse ----
    def _line_at(self, event):
        for tid, ln in self.lines.items():
            if ln.contains(event)[0]:
                return tid
        return 0

    def _go(self, event):
        if event.xdata is not None:
            self.jump_cb(int(round(event.xdata)))

    def _press(self, event):
        if event.inaxes is not self.ax or event.button != 1:
            return
        tid = self._line_at(event)
        if tid:
            self.set_selected(tid)
            self.select_cb(tid)
        else:
            self._dragging = True
            self._go(event)

    def _release(self, event):
        self._dragging = False

    def _move(self, event):
        if event.inaxes is not self.ax:
            return
        if self._dragging:
            self._go(event)
            return
        if self._tip is None:
            return
        tid = self._line_at(event)
        if tid:
            self._tip.xy = (event.xdata, event.ydata)
            self._tip.set_text(f"track {tid}")
        if bool(tid) != self._tip.get_visible() or tid:
            self._tip.set_visible(bool(tid))
            self.canvas.draw_idle()


class CellTimelineDialog(QDialog):
    """One cell over time: a table (one row per frame) and a line plot.

    ``build_cb(tid)`` returns the per-frame DataFrame (analysis.track_timeline);
    the dialog only displays it. ``show_cell`` reloads it (new [A] or an edit),
    ``set_frame`` moves the marker of the current frame. Clicking a row, the
    slider, or clicking/dragging on the plot moves the movie to that frame; with
    "Follow cell" on, ``center_cb(y, x)`` keeps the cell in the middle of the view.
    "Focus" calls ``focus_cb(on, tid)``: the viewer's focus mode on this cell.
    """

    def __init__(self, parent, tid, build_cb, jump_cb, center_cb=None, focus_cb=None):
        super().__init__(parent)
        self.build_cb, self.jump_cb, self.center_cb = build_cb, jump_cb, center_cb
        self.focus_cb = focus_cb
        self.tid, self.df, self.frame, self._vline = 0, None, None, None
        self.resize(980, 720)
        v = QVBoxLayout(self)
        top = QHBoxLayout()
        self.header = QLabel("")
        top.addWidget(self.header, 1)
        top.addWidget(QLabel("Plot:"))
        self.col = QComboBox()
        self.col.currentTextChanged.connect(lambda _t: self._plot())
        top.addWidget(self.col)
        self.follow = QCheckBox("Follow cell")
        self.follow.setChecked(True)
        top.addWidget(self.follow)
        self.focus = QCheckBox("Focus")
        self.focus.toggled.connect(
            lambda on: self.focus_cb(on, self.tid) if self.focus_cb else None)
        top.addWidget(self.focus)
        b_csv = QPushButton("Save CSV")
        b_csv.clicked.connect(self._save)
        top.addWidget(b_csv)
        v.addLayout(top)
        split = QSplitter(Qt.Vertical)
        self.fig = Figure(figsize=(9, 3))
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvas(self.fig)
        # click or drag on the plot = scrub the movie through this cell's frames
        self.canvas.mpl_connect("button_press_event", self._scrub)
        self.canvas.mpl_connect("motion_notify_event", self._scrub)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self._go)
        plot_box = QWidget()
        pv = QVBoxLayout(plot_box)
        pv.setContentsMargins(0, 0, 0, 0)
        pv.addWidget(self.canvas)
        pv.addWidget(self.slider)
        split.addWidget(plot_box)
        self.table = QTableWidget()
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.cellClicked.connect(self._row_clicked)
        split.addWidget(self.table)
        v.addWidget(split)
        self.show_cell(tid)

    def show_cell(self, tid):
        self.tid = int(tid)
        self.setWindowTitle(f"Cell {self.tid} over time")
        self.df = self.build_cb(self.tid)
        df = self.df
        self.header.setText(f"Cell {self.tid}: {len(df)} frames"
                            + (f" ({int(df['interpolated'].astype(bool).sum())} gap-filled)"
                               if "interpolated" in df and len(df) else ""))
        self.table.clear()
        self.table.setRowCount(len(df))
        self.table.setColumnCount(len(df.columns))
        self.table.setHorizontalHeaderLabels([str(c) for c in df.columns])
        for i, row in enumerate(df.itertuples(index=False)):
            for j, val in enumerate(row):
                txt = (f"{val:.4g}" if isinstance(val, (float, np.floating)) and np.isfinite(val)
                       else "" if isinstance(val, (float, np.floating)) else str(val))
                self.table.setItem(i, j, QTableWidgetItem(txt))
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(len(df) - 1, 0))
        self.slider.blockSignals(False)
        # pandas' own test, not np.issubdtype: pandas 3 stores text as
        # StringDtype (and Int64/Float64 are pandas dtypes), which numpy cannot
        # read -- "Cell [A] over time" crashed on any text column. Bools stay
        # out, as before.
        numeric = [c for c in df.columns if c not in (COL_TRACK, COL_FRAME)
                   and pd.api.types.is_numeric_dtype(df[c])
                   and not pd.api.types.is_bool_dtype(df[c]) and df[c].notna().any()]
        keep = self.col.currentText()
        self.col.blockSignals(True)
        self.col.clear()
        self.col.addItems(numeric)
        if keep in numeric:
            self.col.setCurrentText(keep)
        elif "nii" in numeric:
            self.col.setCurrentText("nii")
        self.col.blockSignals(False)
        self._plot()

    def set_focus(self, on):
        """Reflect the viewer's focus mode without triggering it again."""
        self.focus.blockSignals(True)
        self.focus.setChecked(bool(on))
        self.focus.blockSignals(False)

    def set_frame(self, frame):
        """Follow the movie: move the marker (no full redraw), the slider, the row."""
        self.frame = int(frame)
        if self._vline is not None:
            self._vline.set_xdata([self.frame, self.frame])
            self.canvas.draw_idle()
        else:
            self._plot()
        hit = np.flatnonzero(self.df[COL_FRAME].to_numpy() == self.frame) if len(self.df) else []
        if len(hit):
            self.table.selectRow(int(hit[0]))
            self.slider.blockSignals(True)
            self.slider.setValue(int(hit[0]))
            self.slider.blockSignals(False)

    def _go(self, row):
        """Move the movie to this cell's row-th frame (and keep the cell centred)."""
        if self.df is None or not len(self.df):
            return
        r = self.df.iloc[int(row)]
        self.jump_cb(int(r[COL_FRAME]), self.tid)
        if (self.follow.isChecked() and self.center_cb is not None
                and COL_X in self.df and COL_Y in self.df
                and np.isfinite(r[COL_X]) and np.isfinite(r[COL_Y])):
            self.center_cb(float(r[COL_Y]), float(r[COL_X]))

    def _scrub(self, event):
        if event.inaxes is not self.ax or event.xdata is None or self.df is None:
            return
        if event.name == "motion_notify_event" and event.button != 1:
            return
        frames = self.df[COL_FRAME].to_numpy()
        if len(frames):
            self._go(int(np.argmin(np.abs(frames - event.xdata))))

    def _plot(self):
        ax, df, c = self.ax, self.df, self.col.currentText()
        ax.clear()
        self._vline = None
        if df is not None and c and c in df:
            # na_value: pandas' nullable columns (Int64...) carry pd.NA, not NaN
            x, y = df[COL_FRAME].to_numpy(), df[c].to_numpy(dtype=float, na_value=np.nan)
            ax.plot(x, y, "-", color="#4C72B0", lw=1.5)
            gap = (df["interpolated"].fillna(False).astype(bool).to_numpy() if "interpolated" in df
                   else np.zeros(len(df), bool))
            ax.plot(x[~gap], y[~gap], "o", color="#4C72B0", ms=4)
            ax.plot(x[gap], y[gap], "o", mfc="white", mec="#4C72B0", ms=4,
                    label="gap-filled" if gap.any() else None)
            self._vline = ax.axvline(self.frame if self.frame is not None else x[0],
                                     color="#C44E52", lw=1, ls="--", label="current frame")
            ax.set_xlabel("frame")
            ax.set_ylabel(c)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(frameon=False, fontsize=8)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _row_clicked(self, row, _col):
        self._go(row)

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save cell table",
                                              f"cell_{self.tid}_over_time.csv", "CSV (*.csv)")
        if path:
            self.df.to_csv(path, index=False)


class RelinkDialog(QDialog):
    """Review assisted gap-relink suggestions and approve them one by one."""

    def __init__(self, viewer, state, suggestions, jump_cb, approve_cb, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Assisted gap relinking")
        self.resize(560, 420)
        self.suggestions = suggestions
        self.jump_cb = jump_cb
        self.approve_cb = approve_cb

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Suggested reconnections (double-click to preview the missing frame):"))
        self.lst = QListWidget()
        for s in suggestions:
            it = QListWidgetItem(
                f"track {s.track_id}: gap {s.gap_start}->{s.gap_end}; "
                f"candidate {s.candidate_id} at frame {s.missing_frame} "
                f"(dist {s.distance:.1f}px)")
            it.setData(Qt.UserRole, s)
            self.lst.addItem(it)
        self.lst.itemDoubleClicked.connect(self._preview)
        layout.addWidget(self.lst)

        row = QHBoxLayout()
        btn_approve = QPushButton("Approve selected")
        btn_close = QPushButton("Close")
        btn_approve.clicked.connect(self._approve)
        btn_close.clicked.connect(self.accept)
        row.addWidget(btn_approve)
        row.addWidget(btn_close)
        layout.addLayout(row)

    def _preview(self, item):
        s = item.data(Qt.UserRole)
        if s:
            self.jump_cb(s.missing_frame, s.track_id)

    def _approve(self):
        item = self.lst.currentItem()
        if item is None:
            return
        s = item.data(Qt.UserRole)
        if s is not None:
            self.approve_cb(s)
            # Remove the approved row so it can't be applied twice.
            self.lst.takeItem(self.lst.row(item))


class GapFillDialog(QDialog):
    """Review and approve synthesized gap fills (interpolated centroid rows).

    Distinct from RelinkDialog: a relink reconnects an existing candidate track
    across a gap, whereas a fill invents new per-frame rows for the SAME track in
    the frames it was missing, so motility/MSD see a continuous path.
    """

    def __init__(self, viewer, state, fills, jump_cb, approve_cb, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Fill gaps (interpolate trajectory)")
        self.resize(600, 440)
        self.jump_cb = jump_cb
        self.approve_cb = approve_cb

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Synthesized centroid rows for frames each track was missing "
            "(double-click to preview the first filled frame). These rows carry "
            "a position but no mask and are marked 'interpolated'."))
        self.lst = QListWidget()
        for fl in fills:
            n = len(fl.frames)
            span = f"{fl.frames[0]}..{fl.frames[-1]}" if n else "-"
            it = QListWidgetItem(
                f"track {fl.track_id}: fill {n} frame(s) [{span}] "
                f"between {fl.gap_start} and {fl.gap_end}  ({fl.method})")
            it.setData(Qt.UserRole, fl)
            self.lst.addItem(it)
        self.lst.itemDoubleClicked.connect(self._preview)
        layout.addWidget(self.lst)

        row = QHBoxLayout()
        btn_approve = QPushButton("Approve selected")
        btn_approve_all = QPushButton("Approve ALL")
        btn_close = QPushButton("Close")
        btn_approve.clicked.connect(self._approve_one)
        btn_approve_all.clicked.connect(self._approve_all)
        btn_close.clicked.connect(self.accept)
        row.addWidget(btn_approve)
        row.addWidget(btn_approve_all)
        row.addWidget(btn_close)
        layout.addLayout(row)

    def _preview(self, item):
        fl = item.data(Qt.UserRole)
        if fl and fl.frames:
            self.jump_cb(fl.frames[0], fl.track_id)

    def _approve_one(self):
        item = self.lst.currentItem()
        if item is None:
            return
        fl = item.data(Qt.UserRole)
        if fl is not None:
            self.approve_cb(fl)
            self.lst.takeItem(self.lst.row(item))

    def _approve_all(self):
        # Iterate from the bottom so row removal does not shift pending indices.
        for r in range(self.lst.count() - 1, -1, -1):
            it = self.lst.item(r)
            fl = it.data(Qt.UserRole)
            if fl is not None:
                self.approve_cb(fl)
                self.lst.takeItem(r)


# ---------------------------------------------------------------------------
# Triage dialog: confidence-ranked review queue + bulk accept + validation
# ---------------------------------------------------------------------------
class TriageDialog(QDialog):
    """Curate-by-exception workflow for very large datasets.

    Shows cells ranked worst-first by a confidence score, lets the user jump to
    each suspicious cell, bulk-accept the confident remainder, and draw a random
    validation sample of the accepted set to estimate an empirical error rate.
    """

    def __init__(self, parent, state, triage_result, jump_cb, accept_cb,
                 sample_cb, triage_review=None):
        super().__init__(parent)
        self.state = state
        self.res = triage_result
        self.jump_cb = jump_cb
        self.accept_cb = accept_cb          # called with list of accepted ids
        self.sample_cb = sample_cb          # called with sampled ids -> opens review
        self.triage_review = triage_review  # persistent checkbox state (or None)
        self.setWindowTitle("Triage queue (curate by exception)")
        self.resize(640, 720)
        v = QVBoxLayout(self)

        v.addWidget(QLabel(self.res.summary()))
        v.addWidget(QLabel(
            "Cells are ranked by a confidence score (low = needs review). Review "
            "the list below (double-click to jump), tick the box once you have "
            "triaged a cell (saved between sessions), then bulk-accept the rest "
            "and validate it with a random sample."))

        self.checked_label = QLabel("")
        v.addWidget(QLabel("— Cells to REVIEW (worst first) —"))
        self.review_list = QListWidget()
        score_by_id = {c.track_id: c for c in self.res.scores}
        for tid in self.res.review:
            c = score_by_id.get(tid)
            if c is None:
                continue
            why = "; ".join(c.reasons) if c.reasons else "low score"
            it = QListWidgetItem(
                f"  cell {tid}  score {c.score:.2f}  [{c.outcome or 'no outcome'}]  "
                f"(frame {c.first_frame})  — {why}")
            it.setData(Qt.UserRole, (c.first_frame, tid))
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            checked = bool(self.triage_review and self.triage_review.is_checked(tid))
            it.setCheckState(Qt.Checked if checked else Qt.Unchecked)
            self.review_list.addItem(it)
        if not self.res.review:
            self.review_list.addItem(QListWidgetItem("  (nothing to review at this cutoff)"))
        self.review_list.itemDoubleClicked.connect(self._on_item)
        # Connect the checkbox handler only after populating, so loading the
        # saved state does not re-trigger a save.
        self.review_list.itemChanged.connect(self._on_check)
        v.addWidget(self.review_list)
        self._update_checked_label()
        v.addWidget(self.checked_label)

        if self.res.outliers:
            v.addWidget(QLabel(
                "— Biological OUTLIERS (far from the population, NOT flagged as "
                "errors — double-click to inspect) —"))
            self.outlier_list = QListWidget()
            for tid in self.res.outliers:
                c = score_by_id.get(tid)
                if c is None:
                    continue
                why = "; ".join(c.deviation_reasons) if c.deviation_reasons \
                    else "far from dataset"
                it = QListWidgetItem(
                    f"  cell {tid}  deviation {c.deviation_score:.2f}  "
                    f"[{c.outcome or 'no outcome'}]  (frame {c.first_frame})  — {why}")
                it.setData(Qt.UserRole, (c.first_frame, tid))
                self.outlier_list.addItem(it)
            self.outlier_list.itemDoubleClicked.connect(self._on_item)
            v.addWidget(self.outlier_list)

        row = QHBoxLayout()
        self.btn_accept = QPushButton(f"Bulk-accept {len(self.res.accept)} confident cells")
        self.btn_accept.clicked.connect(self._accept)
        row.addWidget(self.btn_accept)
        self.btn_sample = QPushButton("Draw validation sample (50)")
        self.btn_sample.clicked.connect(self._sample)
        row.addWidget(self.btn_sample)
        v.addLayout(row)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        v.addWidget(self.status)

    def _update_checked_label(self):
        total = len(self.res.review)
        done = 0
        for i in range(self.review_list.count()):
            it = self.review_list.item(i)
            if it.data(Qt.UserRole) and it.checkState() == Qt.Checked:
                done += 1
        self.checked_label.setText(f"Triaged {done} / {total} review cells.")

    def _on_check(self, item):
        data = item.data(Qt.UserRole)
        if not data:
            return
        _, tid = data
        if self.triage_review is not None:
            self.triage_review.set(int(tid), item.checkState() == Qt.Checked)
        self._update_checked_label()

    def _on_item(self, item):
        data = item.data(Qt.UserRole)
        if data:
            frame, tid = data
            self.jump_cb(int(frame), int(tid))

    def _accept(self):
        n = self.accept_cb(list(self.res.accept))
        self.status.setText(
            f"Accepted {n} cells (logged). Now draw a validation sample to "
            f"confirm the accepted set has a low error rate.")
        self.btn_accept.setEnabled(False)

    def _sample(self):
        self.sample_cb(list(self.res.accept))


# ---------------------------------------------------------------------------
# Identity-swap review dialog
# ---------------------------------------------------------------------------
class SwapDialog(QDialog):
    """List suspected label swaps and jump to each, preselecting the pair.

    The detector cannot tell a real label swap from two cells that genuinely
    cross paths, so it does not edit anything automatically: double-clicking a
    row jumps to the transition and loads the two tracks into [A] and [B] so the
    user can confirm and fix it with a local or future swap.
    """

    def __init__(self, parent, swaps_df, jump_pair_cb):
        super().__init__(parent)
        self.setWindowTitle("Suspected identity swaps")
        self.resize(640, 520)
        self.jump_pair_cb = jump_pair_cb

        v = QVBoxLayout(self)
        v.addWidget(QLabel(
            "Pairs of nearby tracks whose next-frame assignment is cheaper when "
            "exchanged (likely a label swap with no jump or gap).\n"
            "★ = area continuity corroborates the swap. Double-click to jump to "
            "the frame with [A] and [B] preselected, then use Swap/cut or Local "
            "swap to fix it."))
        self.lst = QListWidget()
        for _, r in swaps_df.iterrows():
            star = "★ " if bool(r["area_corroborates"]) else "  "
            it = QListWidgetItem(
                f"{star}frame {int(r['frame'])}->{int(r['frame'])+1}  "
                f"{int(r['track_a'])} <-> {int(r['track_b'])}  "
                f"(sep {r['separation']:.0f}px, gain {r['cost_improvement']:.0f}px)")
            it.setData(Qt.UserRole,
                       (int(r["frame"]), int(r["track_a"]), int(r["track_b"])))
            self.lst.addItem(it)
        self.lst.itemDoubleClicked.connect(self._on_item)
        v.addWidget(self.lst)

        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        v.addWidget(btn_close)

    def _on_item(self, item):
        data = item.data(Qt.UserRole)
        if data:
            frame, a, b = data
            self.jump_pair_cb(int(frame), int(a), int(b))


# ---------------------------------------------------------------------------
# Compare one cell vs the dataset (paginated, one metric per page)
# ---------------------------------------------------------------------------
class CompareCellDialog(QDialog):
    """Show one comparison figure per page with Previous/Next navigation.

    Each page is a single metric (violins per group, the target cell marked and
    its robust Z-score), so nothing is squished and the user can see, one
    characteristic at a time, whether the cell stands out as an outlier.
    """

    def __init__(self, parent, target_id, pages):
        super().__init__(parent)
        self.setWindowTitle(f"Compare cell {target_id} vs dataset")
        self.resize(900, 760)
        self.pages = pages                       # list[(title, Figure)]
        self.idx = 0

        v = QVBoxLayout(self)
        self.header = QLabel("")
        v.addWidget(self.header)

        self.stack = QTabWidget()
        self.stack.setTabBarAutoHide(True)
        self.stack.tabBar().setVisible(False)
        for title, fig in pages:
            page = QWidget()
            pv = QVBoxLayout(page)
            pv.addWidget(FigureCanvas(fig))
            self.stack.addTab(page, title)
        v.addWidget(self.stack)

        nav = QHBoxLayout()
        self.btn_prev = QPushButton("◀ Previous")
        self.btn_prev.clicked.connect(lambda: self._go(-1))
        nav.addWidget(self.btn_prev)
        self.page_label = QLabel("")
        self.page_label.setAlignment(Qt.AlignCenter)
        nav.addWidget(self.page_label, 1)
        self.btn_next = QPushButton("Next ▶")
        self.btn_next.clicked.connect(lambda: self._go(1))
        nav.addWidget(self.btn_next)
        v.addLayout(nav)

        self._refresh()

    def _go(self, step):
        self.idx = max(0, min(len(self.pages) - 1, self.idx + step))
        self._refresh()

    def _refresh(self):
        self.stack.setCurrentIndex(self.idx)
        title = self.pages[self.idx][0]
        self.header.setText(f"Metric: {title}")
        self.page_label.setText(f"{self.idx + 1} / {len(self.pages)}")
        self.btn_prev.setEnabled(self.idx > 0)
        self.btn_next.setEnabled(self.idx < len(self.pages) - 1)


# ---------------------------------------------------------------------------
# Lineage editor (visual parent/daughter editing for one cell)
# ---------------------------------------------------------------------------
class LineageEditorDialog(QDialog):
    """View and edit the lineage of a single cell.

    Shows the cell's parent (mother) and its daughters, and lets the user add a
    daughter, remove a daughter, set/change the parent or detach from the
    parent. Every mutation is delegated to the curation ops through callbacks,
    so the conflict-confirmation rules, undo snapshots and audit log are exactly
    the same as the main panel; this dialog only reads ``state.df`` to display
    the current state and refreshes after each change. Double-clicking the
    parent or a daughter jumps the viewer there and re-centres the editor on it,
    so it doubles as a small lineage browser.
    """

    def __init__(self, parent, state, tid, link_cb, unlink_cb, jump_cb):
        super().__init__(parent)
        self.state = state
        self.tid = int(tid)
        self.link_cb = link_cb        # (mother, daughter) -> (ok: bool, msg: str)
        self.unlink_cb = unlink_cb    # (child,) -> (ok: bool, msg: str)
        self.jump_cb = jump_cb        # (frame, tid) -> None
        self.resize(440, 560)

        v = QVBoxLayout(self)
        self.header = QLabel("")
        self.header.setWordWrap(True)
        v.addWidget(self.header)

        # -- parent (mother) --
        v.addWidget(QLabel("Parent:"))
        self.parent_label = QLabel("")
        self.parent_label.setWordWrap(True)
        v.addWidget(self.parent_label)
        prow = QHBoxLayout()
        self.btn_jump_parent = QPushButton("Jump to parent")
        self.btn_jump_parent.clicked.connect(self._jump_parent)
        prow.addWidget(self.btn_jump_parent)
        self.btn_detach_self = QPushButton("Remove parent")
        self.btn_detach_self.clicked.connect(self._detach_self)
        prow.addWidget(self.btn_detach_self)
        v.addLayout(prow)

        # -- daughters --
        v.addWidget(QLabel("Daughters (double-click to jump):"))
        self.daughter_list = QListWidget()
        self.daughter_list.itemDoubleClicked.connect(self._jump_item)
        v.addWidget(self.daughter_list)
        self.btn_remove_daughter = QPushButton("Remove selected daughter")
        self.btn_remove_daughter.clicked.connect(self._remove_daughter)
        v.addWidget(self.btn_remove_daughter)

        # -- target-ID input + add / set-parent --
        irow = QHBoxLayout()
        irow.addWidget(QLabel("Target ID:"))
        self.id_spin = QSpinBox()
        self.id_spin.setRange(0, 2_000_000_000)
        irow.addWidget(self.id_spin)
        v.addLayout(irow)
        arow = QHBoxLayout()
        self.btn_add_daughter = QPushButton("Add as daughter")
        self.btn_add_daughter.clicked.connect(self._add_daughter)
        arow.addWidget(self.btn_add_daughter)
        self.btn_set_parent = QPushButton("Set as parent")
        self.btn_set_parent.clicked.connect(self._set_parent)
        arow.addWidget(self.btn_set_parent)
        v.addLayout(arow)

        # -- status + close --
        self.status = QLabel("")
        self.status.setWordWrap(True)
        v.addWidget(self.status)
        crow = QHBoxLayout()
        btn_jump_self = QPushButton("Jump to this cell")
        btn_jump_self.clicked.connect(lambda: self._jump(self.tid))
        crow.addWidget(btn_jump_self)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        crow.addWidget(btn_close)
        v.addLayout(crow)

        self._parent_id = None
        self.refresh()

    # -- read current lineage state ------------------------------------
    def _first_frame(self, tid):
        g = self.state.df[self.state.df[COL_TRACK] == int(tid)]
        return int(g[COL_FRAME].min()) if not g.empty else 0

    def _info(self):
        from . import lineage as lin
        df = self.state.df
        g = df[df[COL_TRACK] == self.tid]
        exists = not g.empty
        first = int(g[COL_FRAME].min()) if exists else 0
        par = g[COL_PARENT]
        par = par[par > 0]
        parent = int(par.iloc[0]) if not par.empty else None
        oc = ""
        if exists and COL_OUTCOME in g:
            vals = [str(x) for x in g[COL_OUTCOME] if str(x) not in ("", "nan", "None")]
            oc = vals[0] if vals else ""
        daughters = [int(d) for d in lin.classify_lineage(df).children_of.get(self.tid, [])]
        return exists, first, parent, oc, sorted(daughters)

    def refresh(self):
        exists, first, parent, oc, daughters = self._info()
        self._parent_id = parent
        self.setWindowTitle(f"Lineage editor — cell {self.tid}")
        head = f"Cell {self.tid}"
        head += f"  (first frame {first})" if exists else "  (does not exist in the table)"
        head += f"\nOutcome: {oc}" if oc else "\nOutcome: —"
        self.header.setText(head)

        self.parent_label.setText(f"Parent = {parent}" if parent is not None
                                  else "Parent = none")
        self.btn_jump_parent.setEnabled(parent is not None)
        self.btn_detach_self.setEnabled(parent is not None)

        self.daughter_list.clear()
        if daughters:
            for d in daughters:
                it = QListWidgetItem(f"  daughter {d}  (frame {self._first_frame(d)})")
                it.setData(Qt.UserRole, d)
                self.daughter_list.addItem(it)
        else:
            none_row = QListWidgetItem("  (no daughters)")
            none_row.setFlags(Qt.NoItemFlags)
            self.daughter_list.addItem(none_row)
        self.btn_remove_daughter.setEnabled(bool(daughters))

    # -- actions -------------------------------------------------------
    def _apply(self, result):
        """Store a (ok, msg) callback result in the status line and refresh."""
        ok, msg = result
        self.status.setText(msg)
        self.refresh()

    def _add_daughter(self):
        d = int(self.id_spin.value())
        if d <= 0:
            self.status.setText("Enter a valid daughter ID in 'Target ID'.")
            return
        if d == self.tid:
            self.status.setText("A cell cannot be its own daughter.")
            return
        self._apply(self.link_cb(self.tid, d))   # mother = this cell

    def _set_parent(self):
        m = int(self.id_spin.value())
        if m <= 0:
            self.status.setText("Enter a valid parent ID in 'Target ID'.")
            return
        if m == self.tid:
            self.status.setText("A cell cannot be its own parent.")
            return
        self._apply(self.link_cb(m, self.tid))    # daughter = this cell

    def _remove_daughter(self):
        it = self.daughter_list.currentItem()
        d = it.data(Qt.UserRole) if it is not None else None
        if d is None:
            self.status.setText("Select a daughter in the list first.")
            return
        self._apply(self.unlink_cb(int(d)))

    def _detach_self(self):
        self._apply(self.unlink_cb(self.tid))

    # -- navigation ----------------------------------------------------
    def _jump(self, tid):
        self.jump_cb(self._first_frame(int(tid)), int(tid))
        self.tid = int(tid)                       # re-centre the editor
        self.status.setText(f"Now editing cell {int(tid)}.")
        self.refresh()

    def _jump_item(self, item):
        d = item.data(Qt.UserRole)
        if d is not None:
            self._jump(int(d))

    def _jump_parent(self):
        if self._parent_id is not None:
            self._jump(int(self._parent_id))
