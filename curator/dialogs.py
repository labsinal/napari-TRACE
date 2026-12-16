"""
Qt startup dialogs: column mapping and treatment setup.

Kept separate from the rest of the UI so they can be imported only after the
QApplication exists. No business logic here beyond gathering user choices.
"""

from __future__ import annotations

from qtpy.QtWidgets import (
    QDialog, QComboBox, QFormLayout, QDialogButtonBox, QRadioButton,
    QSpinBox, QVBoxLayout, QHBoxLayout, QGroupBox, QButtonGroup, QLabel,
    QGridLayout, QLineEdit, QCheckBox, QMessageBox, QPushButton,
    QTableWidget, QTableWidgetItem, QHeaderView,
)

from . import config
from .config import (
    COL_TRACK, COL_FRAME, COL_X, COL_Y, COLUMN_CANDIDATES,
    TREAT_TREATED, TREAT_CONTROL, TREAT_WASHOUT,
)
from . import io_adapters, treatment as treat_mod


def ask_stack_or_folder(title, what):
    """'stack', 'folder', or None when the box is closed (= cancel)."""
    box = QMessageBox(QMessageBox.Question, title,
                      f"Is the {what} a single TIF stack file or a folder of TIF frames?")
    b_stack = box.addButton("Stack", QMessageBox.AcceptRole)
    b_folder = box.addButton("Folder", QMessageBox.AcceptRole)
    box.addButton(QMessageBox.Cancel)
    box.exec_()
    return {b_stack: "stack", b_folder: "folder"}.get(box.clickedButton())


class ColumnMappingDialog(QDialog):
    """Map the CSV columns onto the internal schema."""

    def __init__(self, columns, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Map CSV columns")
        self.setMinimumWidth(420)
        self.columns = list(columns)

        layout = QFormLayout(self)
        labels = {
            COL_TRACK: "Track ID column:",
            COL_FRAME: "Frame / time column:",
            COL_X: "X (column / horizontal) coordinate:",
            COL_Y: "Y (row / vertical) coordinate:",
        }
        self.combos = {}
        guesses = io_adapters.default_mapping(self.columns)
        for target in COLUMN_CANDIDATES:
            combo = QComboBox()
            combo.addItems(self.columns)
            if guesses.get(target):
                combo.setCurrentText(guesses[target])
            layout.addRow(labels[target], combo)
            self.combos[target] = combo

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def get_mapping(self):
        return {target: combo.currentText() for target, combo in self.combos.items()}


class TreatmentDialog(QDialog):
    """Define one or more temporal treatments / cycles across the movie."""

    def __init__(self, max_frame, config_dict=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Treatment / phases setup")
        self.setMinimumWidth(520)
        self.max_frame = max(0, int(max_frame))

        layout = QVBoxLayout(self)
        group = QGroupBox("Experiment type")
        gl = QVBoxLayout(group)
        self.radio_control = QRadioButton("Control (whole movie)")
        self.radio_treated = QRadioButton("Treated / multi-phase schedule (1 or more treatments or cycles)")
        self.btn_group = QButtonGroup(self)
        self.btn_group.addButton(self.radio_control)
        self.btn_group.addButton(self.radio_treated)
        gl.addWidget(self.radio_control)
        gl.addWidget(self.radio_treated)
        layout.addWidget(group)

        # Schedule table: Name | Start frame | End frame
        self.schedule_group = QGroupBox("Treatments / phases")
        sl = QVBoxLayout(self.schedule_group)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Treatment / phase name", "Start frame", "End frame"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.setMinimumHeight(140)
        sl.addWidget(self.table)

        row_btns = QHBoxLayout()
        self.btn_add = QPushButton("+ Add treatment / cycle")
        self.btn_add.clicked.connect(self._add_next_phase)
        self.btn_remove = QPushButton("Remove selected")
        self.btn_remove.clicked.connect(self._remove_selected)
        row_btns.addWidget(self.btn_add)
        row_btns.addWidget(self.btn_remove)
        row_btns.addStretch(1)
        sl.addLayout(row_btns)

        labels_form = QFormLayout()
        self.before_edit = QLineEdit(str((config_dict or {}).get("default_label") or TREAT_CONTROL))
        self.between_cb = QComboBox()
        self.between_cb.setEditable(True)
        self.between_cb.addItems([TREAT_WASHOUT, TREAT_CONTROL, "recovery"])
        btw_val = str((config_dict or {}).get("between_label") or TREAT_WASHOUT)
        self.between_cb.setCurrentText(btw_val)
        labels_form.addRow("Label before first treatment:", self.before_edit)
        labels_form.addRow("Label between / after treatments:", self.between_cb)
        sl.addLayout(labels_form)

        hint = QLabel(
            "Examples: starvation (0..20) + TMZ (21..50), or repeated cycles "
            "TMZ (10..25) + TMZ (40..55). Gaps between/after cycles use the "
            "between/after label; overlapping windows combine as 'A + B'."
        )
        hint.setWordWrap(True)
        sl.addWidget(hint)
        layout.addWidget(self.schedule_group)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        # Populate existing phases or a sensible default single row
        existing = treat_mod.phases_from_config(config_dict)
        if existing:
            for p in existing:
                end_v = self.max_frame if p["end"] < 0 else min(p["end"], self.max_frame)
                self.add_phase(p["name"], min(p["start"], self.max_frame), end_v)
            self.radio_treated.setChecked(True)
        else:
            self.add_phase(TREAT_TREATED, 0, self.max_frame)
            self.radio_control.setChecked(True)

        self.radio_treated.toggled.connect(self._sync_enabled)
        self._sync_enabled()

    def add_phase(self, name: str = TREAT_TREATED, start: int = 0, end: int | None = None) -> int:
        """Append one phase row to the schedule table and return its row index."""
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.setItem(r, 0, QTableWidgetItem(str(name)))

        sp_start = QSpinBox()
        sp_start.setRange(0, self.max_frame)
        sp_start.setValue(max(0, min(int(start), self.max_frame)))
        self.table.setCellWidget(r, 1, sp_start)

        sp_end = QSpinBox()
        sp_end.setRange(0, self.max_frame)
        end_val = self.max_frame if end is None or int(end) < 0 else int(end)
        sp_end.setValue(max(0, min(end_val, self.max_frame)))
        self.table.setCellWidget(r, 2, sp_end)
        return r

    def _add_next_phase(self):
        n = self.table.rowCount()
        if n > 0:
            prev_end_w = self.table.cellWidget(n - 1, 2)
            prev_end = int(prev_end_w.value()) if prev_end_w is not None else 0
            start = min(prev_end + 1, self.max_frame)
        else:
            start = 0
        default_name = TREAT_TREATED if n == 0 else f"treatment_{n + 1}"
        self.add_phase(default_name, start, self.max_frame)

    def _remove_selected(self):
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()}, reverse=True)
        if not rows and self.table.currentRow() >= 0:
            rows = [self.table.currentRow()]
        for r in rows:
            self.table.removeRow(r)
        if self.table.rowCount() == 0:
            self.add_phase(TREAT_TREATED, 0, self.max_frame)

    def _sync_enabled(self):
        self.schedule_group.setEnabled(self.radio_treated.isChecked())

    def _read_phases(self) -> list[dict]:
        phases = []
        for r in range(self.table.rowCount()):
            name_item = self.table.item(r, 0)
            sp_s = self.table.cellWidget(r, 1)
            sp_e = self.table.cellWidget(r, 2)
            name = name_item.text().strip() if name_item else ""
            start = int(sp_s.value()) if sp_s is not None else 0
            end = int(sp_e.value()) if sp_e is not None else self.max_frame
            phases.append({"name": name, "start": start, "end": end})
        return phases

    def _validate_and_accept(self):
        if self.radio_treated.isChecked():
            phases = self._read_phases()
            if not phases:
                QMessageBox.warning(self, "Treatment setup",
                                    "Add at least one treatment/phase row or select Control.")
                return
            for i, p in enumerate(phases, start=1):
                if not p["name"]:
                    QMessageBox.warning(self, "Treatment setup",
                                        f"Row {i}: treatment name cannot be empty.")
                    return
                if p["start"] > p["end"]:
                    QMessageBox.warning(
                        self, "Treatment setup",
                        f"Row {i} ('{p['name']}'): start frame ({p['start']}) "
                        f"cannot be greater than end frame ({p['end']}).")
                    return
        self.accept()

    def get_config(self):
        def_lbl = self.before_edit.text().strip() or TREAT_CONTROL
        btw_lbl = self.between_cb.currentText().strip() or TREAT_WASHOUT
        if self.radio_treated.isChecked():
            return treat_mod.make_schedule(
                self._read_phases(),
                default_label=def_lbl,
                between_label=btw_lbl,
            )
        return treat_mod.make_schedule([], default_label=def_lbl, between_label=btw_lbl)


CHANNEL_COLORS = ["green", "red", "blue", "magenta", "cyan", "yellow", "gray"]


def apply_channel_config(layers, config):
    """Apply a list of {name,color,measure} dicts onto ChannelLayer objects."""
    for layer, cfg in zip(layers, config or []):
        if cfg.get("name"):
            layer.name = str(cfg["name"])
        if cfg.get("color"):
            layer.colormap = str(cfg["color"])
            layer.color = str(cfg["color"])
        layer.measure = bool(cfg.get("measure", False))
    return layers


class ChannelConfigDialog(QDialog):
    """One row per extra channel: name, color, and a 'measure' checkbox."""

    def __init__(self, layers, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Fluorescence channels")
        self._layers = layers
        self._rows = []
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Set each extra channel's display color and whether to measure "
            "features from it (intensity + texture per cell)."))
        grid = QGridLayout()
        grid.addWidget(QLabel("<b>Channel</b>"), 0, 0)
        grid.addWidget(QLabel("<b>Color</b>"), 0, 1)
        grid.addWidget(QLabel("<b>Measure</b>"), 0, 2)
        for i, L in enumerate(layers, start=1):
            name = QLineEdit(L.name)
            color = QComboBox(); color.addItems(CHANNEL_COLORS)
            if L.colormap in CHANNEL_COLORS:
                color.setCurrentText(L.colormap)
            measure = QCheckBox()
            measure.setChecked(bool(getattr(L, "measure", False)))
            grid.addWidget(name, i, 0)
            grid.addWidget(color, i, 1)
            grid.addWidget(measure, i, 2)
            self._rows.append((name, color, measure))
        layout.addLayout(grid)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_config(self):
        return [{"name": n.text(), "color": c.currentText(),
                 "measure": m.isChecked()} for n, c, m in self._rows]
