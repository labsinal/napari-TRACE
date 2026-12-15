"""
GUI dialogs for multi-experiment SuperPlots, inter-rater agreement, and
publication-quality vector figure export.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from qtpy.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QHeaderView,
    QInputDialog, QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox,
    QTableWidget, QTableWidgetItem, QTextEdit, QVBoxLayout,
)

from . import aggregator, inter_rater, stats


class SuperPlotDialog(QDialog):
    """Select multiple curated experiment folders, pool them, and generate SuperPlots."""

    def __init__(self, parent=None, default_folder: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Multi-experiment Aggregator & SuperPlot")
        self.resize(780, 680)
        self._pooled = None
        self._fig = None
        self._default_folder = default_folder

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(
            "Add curated experiment folders (each containing exports/*_summary.csv) "
            "and assign each to a biological condition."
        ))

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Condition", "Experiment folder / CSV"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        lay.addWidget(self.table, 1)

        btns = QHBoxLayout()
        b_add = QPushButton("Add folder...")
        b_add.clicked.connect(self._add_folder)
        b_rem = QPushButton("Remove selected")
        b_rem.clicked.connect(self._remove_selected)
        btns.addWidget(b_add)
        btns.addWidget(b_rem)
        btns.addStretch(1)
        lay.addLayout(btns)

        opts = QHBoxLayout()
        opts.addWidget(QLabel("Metric:"))
        self.metric_cb = QComboBox()
        self.metric_cb.setEditable(True)
        self.metric_cb.addItems([
            "lifetime", "mean_speed", "net_displacement", "directionality",
            "mean_area", "mean_nii", "diffusion_coeff", "persistence_time",
        ])
        opts.addWidget(self.metric_cb)
        self.validated_cb = QCheckBox("Validated tracks only")
        opts.addWidget(self.validated_cb)
        b_plot = QPushButton("Build SuperPlot")
        b_plot.clicked.connect(self._build_plot)
        opts.addWidget(b_plot)
        lay.addLayout(opts)

        self.canvas_host = QVBoxLayout()
        lay.addLayout(self.canvas_host, 2)

        foot = QHBoxLayout()
        b_save_fig = QPushButton("Save figure (PNG/SVG/PDF)...")
        b_save_fig.clicked.connect(self._save_fig)
        b_save_csv = QPushButton("Save pooled CSV...")
        b_save_csv.clicked.connect(self._save_csv)
        foot.addWidget(b_save_fig)
        foot.addWidget(b_save_csv)
        foot.addStretch(1)
        lay.addLayout(foot)

    def _add_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select curated experiment folder", self._default_folder)
        if not folder:
            return
        cond, ok = QInputDialog.getText(
            self, "Condition label", "Condition / arm name (e.g. Control, TMZ):",
            text="Control")
        if not ok or not cond.strip():
            return
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.setItem(r, 0, QTableWidgetItem(cond.strip()))
        self.table.setItem(r, 1, QTableWidgetItem(folder))

    def _remove_selected(self):
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.table.removeRow(r)

    def _collect_sources(self):
        folders, conds = [], []
        for r in range(self.table.rowCount()):
            c_item = self.table.item(r, 0)
            f_item = self.table.item(r, 1)
            if c_item and f_item and f_item.text().strip():
                conds.append(c_item.text().strip() or "Condition")
                folders.append(f_item.text().strip())
        return folders, conds

    def _build_plot(self):
        folders, conds = self._collect_sources()
        if not folders:
            return QMessageBox.warning(self, "SuperPlot", "Add at least one experiment folder.")
        try:
            self._pooled = aggregator.pool_experiments(
                folders, conditions=conds, kind="summary",
                validated=self.validated_cb.isChecked())
            fig = aggregator.superplot_figure(self._pooled, metric=self.metric_cb.currentText().strip())
        except Exception as exc:
            return QMessageBox.warning(self, "SuperPlot error", str(exc))

        # Replace canvas
        while self.canvas_host.count():
            w = self.canvas_host.takeAt(0).widget()
            if w is not None:
                w.setParent(None)
        if self._fig is not None:
            plt.close(self._fig)
        self._fig = fig
        canvas = FigureCanvas(fig)
        self.canvas_host.addWidget(canvas)
        canvas.draw()

    def _save_fig(self):
        if self._fig is None:
            return QMessageBox.information(self, "Save figure", "Build a SuperPlot first.")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save publication figure", "superplot.svg",
            "SVG (*.svg);;PDF (*.pdf);;PNG (*.png)")
        if path:
            stats.save_publication_figure(self._fig, path, dpi=300)

    def _save_csv(self):
        if self._pooled is None or self._pooled.empty:
            return QMessageBox.information(self, "Save CSV", "Build a SuperPlot first.")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save pooled table", "pooled_summary.csv", "CSV (*.csv);;Parquet (*.parquet)")
        if not path:
            return
        if path.lower().endswith(".parquet"):
            self._pooled.to_parquet(path, index=False)
        else:
            self._pooled.to_csv(path, index=False)


class InterRaterDialog(QDialog):
    """Compare two curated sessions of the same movie (Cohen's kappa, division F1)."""

    def __init__(self, parent=None, default_a: str = "", on_jump=None):
        super().__init__(parent)
        self.setWindowTitle("Inter-Rater Agreement (Curator A vs Curator B)")
        self.resize(700, 560)
        self._on_jump = on_jump
        self._result = None

        lay = QVBoxLayout(self)

        row_a = QHBoxLayout()
        row_a.addWidget(QLabel("Session A:"))
        self.edit_a = QLineEdit(default_a)
        b_a = QPushButton("Browse...")
        b_a.clicked.connect(lambda: self._pick(self.edit_a))
        row_a.addWidget(self.edit_a, 1)
        row_a.addWidget(b_a)
        lay.addLayout(row_a)

        row_b = QHBoxLayout()
        row_b.addWidget(QLabel("Session B:"))
        self.edit_b = QLineEdit()
        b_b = QPushButton("Browse...")
        b_b.clicked.connect(lambda: self._pick(self.edit_b))
        row_b.addWidget(self.edit_b, 1)
        row_b.addWidget(b_b)
        lay.addLayout(row_b)

        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("Division frame tolerance:"))
        self.tol_spin = QSpinBox()
        self.tol_spin.setRange(0, 20)
        self.tol_spin.setValue(2)
        ctrl.addWidget(self.tol_spin)
        b_run = QPushButton("Compare curations")
        b_run.clicked.connect(self._run)
        ctrl.addWidget(b_run)
        ctrl.addStretch(1)
        lay.addLayout(ctrl)

        self.report_box = QTextEdit()
        self.report_box.setReadOnly(True)
        self.report_box.setMaximumHeight(130)
        lay.addWidget(self.report_box)

        lay.addWidget(QLabel("Disagreements (double-click to select track in viewer):"))
        self.dis_table = QTableWidget(0, 5)
        self.dis_table.setHorizontalHeaderLabels(
            ["Track ID", "Outcome A", "Outcome B", "Parent A", "Parent B"])
        self.dis_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.dis_table.cellDoubleClicked.connect(self._jump_row)
        lay.addWidget(self.dis_table, 1)

    def _pick(self, edit: QLineEdit):
        folder = QFileDialog.getExistingDirectory(self, "Select curated folder", edit.text())
        if folder:
            edit.setText(folder)

    def _run(self):
        fa, fb = self.edit_a.text().strip(), self.edit_b.text().strip()
        if not fa or not fb:
            return QMessageBox.warning(self, "Inter-rater", "Select both Session A and Session B.")
        try:
            res = inter_rater.compare_folders(fa, fb, frame_tol=self.tol_spin.value())
        except Exception as exc:
            return QMessageBox.warning(self, "Compare error", str(exc))
        self._result = res
        self.report_box.setPlainText(inter_rater.format_report(res))
        dis = res["disagreements"]
        self.dis_table.setRowCount(len(dis))
        for r, item in enumerate(dis):
            for c, k in enumerate(("track_id", "outcome_a", "outcome_b", "parent_a", "parent_b")):
                self.dis_table.setItem(r, c, QTableWidgetItem(str(item[k])))

    def _jump_row(self, row: int, _col: int):
        if self._on_jump is None or self._result is None:
            return
        item = self.dis_table.item(row, 0)
        if item:
            try:
                self._on_jump(int(item.text()))
            except Exception:
                pass


class PublicationExportDialog(QDialog):
    """Export the most recently shown matplotlib figure in vector or high-DPI format."""

    def __init__(self, parent=None, fig=None, default_dir: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Export Publication Figure")
        self._fig = fig
        self._default_dir = default_dir

        lay = QVBoxLayout(self)
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Format:"))
        self.fmt_cb = QComboBox()
        self.fmt_cb.addItems(["SVG (vector, editable text)", "PDF (vector, editable text)", "PNG (raster)"])
        row1.addWidget(self.fmt_cb)
        lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("DPI:"))
        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(72, 1200)
        self.dpi_spin.setValue(300)
        row2.addWidget(self.dpi_spin)
        lay.addLayout(row2)

        b_save = QPushButton("Save figure...")
        b_save.clicked.connect(self._save)
        lay.addWidget(b_save)

    def _save(self):
        if self._fig is None:
            return QMessageBox.warning(self, "Export figure", "Generate a plot first.")
        fmt = self.fmt_cb.currentText()
        ext = "svg" if fmt.startswith("SVG") else ("pdf" if fmt.startswith("PDF") else "png")
        start = os.path.join(self._default_dir, f"figure.{ext}") if self._default_dir else f"figure.{ext}"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save publication figure", start, f"*.{ext}")
        if not path:
            return
        stats.save_publication_figure(self._fig, path, dpi=self.dpi_spin.value())
        self.accept()
