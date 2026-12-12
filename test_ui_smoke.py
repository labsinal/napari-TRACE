"""Headless smoke test of curator.ui (python test_ui_smoke.py).

Synthetic session with a whole-cell mask in the meta: autoload, pairing review,
SAVE ALL (CSV columns, relabelled cell mask, provenance, save twice), then the
painting session (repaint + new cell, refine only those) and the Ctrl+Z timeline pressed through napari's own
key resolution (mask layer active).
"""
import json
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import napari
import numpy as np
import pandas as pd
import tifffile

from curator import app  # noqa: F401  (creates the QApplication first)
from curator import cells, data_io, treatment as treat
from curator.config import Thresholds
from curator.state import CuratorState


def _session(work, T=4, H=64, W=96):
    nuc = np.zeros((T, H, W), np.uint32)
    cel = np.zeros((T, H, W), np.uint32)
    nuc[:, 10:16, 10:16] = 1; cel[:, 4:24, 4:24] = 7          # paired
    nuc[:, 10:16, 40:46] = 2; nuc[:, 10:16, 60:66] = 3       # conflict
    cel[:, 4:24, 34:72] = 9
    nuc[:, 40:46, 80:86] = 4                                  # unpaired
    cel[:, 40:60, 4:20] = 11                                  # orphan
    rows = [{"track_id": t, "frame": f, "pos_x": x, "pos_y": y} for f in range(T)
            for t, x, y in ((1, 13, 13), (2, 43, 13), (3, 63, 13), (4, 83, 43))]
    csv = os.path.join(work, "tracks.csv")
    mask_path = os.path.join(work, "mask.tif")
    pd.DataFrame(rows).to_csv(csv, index=False)
    tifffile.imwrite(mask_path, nuc)
    tifffile.imwrite(os.path.join(work, "wc.tif"), cel)
    with open(os.path.join(work, "curator_meta.json"), "w") as fh:
        json.dump({"source_folder": "x", "cell_mask": {"file": "wc.tif", "min_frac": 0.5}}, fh)
    return csv, mask_path, T


def _click(prefix):
    from qtpy.QtWidgets import QApplication, QPushButton
    for w in QApplication.allWidgets():
        if isinstance(w, QPushButton) and w.text().startswith(prefix):
            w.click()
            return
    raise AssertionError(f"button {prefix!r} not found")


def main():
    from qtpy.QtWidgets import QApplication
    work = tempfile.mkdtemp()
    csv, mask_path, T = _session(work)
    df, masks, images, *_ = data_io.load_data(csv, mask_path, mask_path, None)
    state = CuratorState(df, masks)
    images = images.astype(np.uint16)
    bright = np.zeros(images.shape[1:], bool); bright[50:58, 40:50] = True
    images[0][bright] = 9                               # a cell nobody segmented
    napari.run = lambda *a, **k: None
    from curator import ui
    viewer = ui.build_viewer(state, images, csv, mask_path, work,
                             treat.default_config(), Thresholds(min_valid_frames=1), None)
    assert "whole_cell_mask" in viewer.layers, "cell layer not autoloaded"

    # -- a long status line or channel name must not widen the dock sideways
    from qtpy.QtWidgets import QLabel, QScrollArea
    docks = [sc for sc in viewer.window._qt_window.findChildren(QScrollArea)
             if sc.minimumWidth() == 380]
    width = lambda: [sc.widget().minimumSizeHint().width() for sc in docks]
    w0 = width()
    lab = [w for w in QApplication.allWidgets()
           if isinstance(w, QLabel) and w.text().startswith("Start, paint")][0]
    lab.setText("Frame 12: repaint a bad cell with its own ID (layer picker), " * 4)
    from qtpy.QtWidgets import QComboBox
    for sc in docks:
        for cb in sc.widget().findChildren(QComboBox):
            cb.addItem("x" * 150)
    QApplication.processEvents()
    assert width() == w0, f"panel widened {w0} -> {width()}"

    # -- pairing review
    _click("Pair nuclei <-> cells")
    dlg = [w for w in QApplication.topLevelWidgets()
           if w.windowTitle().startswith("Nucleus <-> cell")][0]
    assert dlg.lst.count() == T * 3, dlg.lst.count()
    C = viewer.layers["whole_cell_mask"]
    raw = tifffile.imread(os.path.join(work, "wc.tif"))
    assert (C.data[:, 10, 10] == 1).all(), "paired cell 7 did not take nucleus ID 1"
    assert (C.data[raw == 0] == 0).all() and (C.data[raw > 0] > 0).all()
    viewer.layers.selection.active = C
    viewer.window._qt_viewer._key_map_handler.press_key("Control-Z")
    assert (C.data == raw).all(), "Ctrl+Z did not restore the cell IDs"
    _click("Pair nuclei <-> cells")

    # -- focus modes carry the cell layer along (same track IDs after pairing)

    for sb in QApplication.allWidgets():
        if type(sb).__name__ == "QLargeIntSpinBox" and sb.maximum() == 2_000_000_000:
            sb.setValue(1)                               # ID [A] (and [B])
    _click("Focus mode: OFF")
    assert C.show_selected_label and C.selected_label == 1, "focus skipped the cell layer"
    _click("Focus mode: ON")
    assert not C.show_selected_label and C.visible
    state.df.loc[state.df["track_id"] == 2, "parent_id"] = 1   # family {1, 2}
    _click("Lineage focus: OFF")
    X = viewer.layers["whole_cell_mask_focus"]
    assert X.visible and not C.visible
    assert set(np.unique(X.data)) == {0, 1}, "cell x-ray must hold only the family"
    _click("Lineage focus: ON")
    assert C.visible and not X.visible
    state.df.loc[state.df["track_id"] == 2, "parent_id"] = -1

    # -- save
    _click("SAVE ALL")
    out = pd.read_csv(csv)
    assert all(c in out.columns for c in cells.CELL_COLS)
    st = out.groupby("track_id")["pair_status"].first().to_dict()
    assert st == {1: "paired", 2: "conflict", 3: "conflict", 4: "unpaired"}, st
    saved = tifffile.imread(os.path.join(work, "wc.tif"))
    assert set(np.unique(saved[0])) == {0, 1, cells.CELL_UNPAIRED_BASE + 1,
                                        cells.CELL_UNPAIRED_BASE + 2}
    feats = [f for f in os.listdir(os.path.join(work, "exports")) if f.endswith("_features.csv")]
    fe = pd.read_csv(os.path.join(work, "exports", feats[0]))
    assert fe["cell_cii"].notna().sum() == T and "cell_cii_rot_crofton" in fe
    prov = json.load(open(os.path.join(work, "exports", "tracks_measurement_provenance.json")))
    assert prov["whole_cell_mask"]["pairing_min_nucleus_fraction"] == 0.5
    _click("SAVE ALL")
    assert (tifffile.imread(os.path.join(work, "wc.tif")) == saved).all()

    # -- backup checkbox off: saves, but no new backup folder
    from qtpy.QtWidgets import QCheckBox
    cb = [w for w in QApplication.allWidgets()
          if isinstance(w, QCheckBox) and w.text().startswith("Keep a backup")][0]
    n_bak = len(os.listdir(os.path.join(work, "backups")))
    cb.setChecked(False)
    _click("SAVE ALL")
    assert len(os.listdir(os.path.join(work, "backups"))) == n_bak
    cb.setChecked(True)

    # -- painting session: repaint nucleus 4, add a new cell, refine only those,
    #    one Ctrl+Z per step, keys resolved by napari with the mask active
    L = viewer.layers["cell_mask"]                      # nucleus layer
    viewer.layers.selection.active = L
    viewer.dims.set_current_step(0, 0)                  # napari 0.5 opens mid-movie
    press = viewer.window._qt_viewer._key_map_handler.press_key
    before = state.mask[0].copy()
    press("m"); press("m")                              # pool IDs, not napari's max+1
    assert L.selected_label == 6, L.selected_label
    _click("Start painting session")
    yy, xx = np.mgrid[36:50, 76:90]
    L.data_setitem((np.zeros(yy.size, int), yy.ravel(), xx.ravel()), 4)   # thick brush
    _click("New cell ID")
    new = int(L.selected_label)
    assert new == 7 and new not in state.mask, new
    yy, xx = np.mgrid[46:62, 36:60]
    L.data_setitem((np.zeros(yy.size, int), yy.ravel(), xx.ravel()), new)
    painted = state.mask[0].copy()
    _click("Finish: refine")
    assert ((state.mask[0] == 4) == (before == 4)).all(), "refine did not shrink nucleus 4"
    assert ((state.mask[0] == new) == bright).all(), "new cell not refined to the signal"
    assert (state.mask[0][before > 0] == before[before > 0]).all(), "untouched cells changed"
    row = (state.df["frame"] == 0) & (state.df["track_id"] == new)
    assert row.sum() == 1, "new cell has no table row"
    press("Control-Z")                                  # undoes refine + sync (curator)
    assert (state.mask[0] == painted).all(), "Ctrl+Z did not undo the refine"
    assert not ((state.df["frame"] == 0) & (state.df["track_id"] == new)).any()
    press("Control-Z"); press("Control-Z")              # then the two brush strokes
    assert (state.mask[0] == before).all(), "Ctrl+Z did not undo the brush"
    print("UI SMOKE OK", work)


if __name__ == "__main__":
    main()
