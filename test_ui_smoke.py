"""Headless smoke test of curator.ui (python test_ui_smoke.py).

Synthetic session with a whole-cell mask in the meta: autoload, pairing review,
SAVE ALL (CSV columns, relabelled cell mask, provenance, save twice), then the
painting session (repaint + new cell, refine only those) and the Ctrl+Z timeline pressed through napari's own
key resolution (mask layer active).
"""
import json
import os
import tempfile
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import napari
import numpy as np
import pandas as pd
import tifffile

from curator import app  # noqa: F401  (creates the QApplication first)
from curator import cells, data_io, treatment as treat
from curator.config import Thresholds
from curator.state import CuratorState


def _session(work, T=4, H=64, W=96, cell=True):
    nuc = np.zeros((T, H, W), np.uint32)
    cel = np.zeros((T, H, W), np.uint32)
    nuc[:, 10:16, 10:16] = 1; cel[:, 4:24, 4:24] = 7          # paired
    nuc[:, 10:16, 40:46] = 2; nuc[:, 10:16, 60:66] = 3       # multinucleated
    cel[:, 4:24, 34:72] = 9
    nuc[:, 40:46, 80:86] = 4                                  # unpaired
    cel[:, 40:60, 4:20] = 11                                  # orphan
    rows = [{"track_id": t, "frame": f, "pos_x": x, "pos_y": y} for f in range(T)
            for t, x, y in ((1, 13, 13), (2, 43, 13), (3, 63, 13), (4, 83, 43))]
    csv = os.path.join(work, "tracks.csv")
    mask_path = os.path.join(work, "mask.tif")
    pd.DataFrame(rows).to_csv(csv, index=False)
    tifffile.imwrite(mask_path, nuc)
    meta = {"source_folder": "x"}
    if cell:
        tifffile.imwrite(os.path.join(work, "wc.tif"), cel)
        meta["cell_mask"] = {"file": "wc.tif", "min_frac": 0.5}
    with open(os.path.join(work, "curator_meta.json"), "w") as fh:
        json.dump(meta, fh)
    return csv, mask_path, T


def _button(prefix):
    from qtpy.QtWidgets import QApplication, QPushButton
    for w in QApplication.allWidgets():
        if isinstance(w, QPushButton) and w.text().startswith(prefix):
            return SimpleNamespace(text=w.text())
    raise AssertionError(f"button {prefix!r} not found")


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

    # -- a notification's buttons must not take focus: on Windows, clicking its X
    # with focus crashed napari 0.5.6 (access violation in _focus_changed)
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QPushButton
    from napari._qt.dialogs.qt_notification import NapariQtNotification
    from napari.utils.notifications import Notification
    note = NapariQtNotification.from_notification(
        Notification("x"), viewer.window._qt_viewer._welcome_widget)
    assert all(b.focusPolicy() == Qt.NoFocus for b in note.findChildren(QPushButton))
    note.deleteLater()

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
    assert "cell_label" not in state.df.columns, "Ctrl+Z did not revert the table"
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
    assert set(np.unique(X.data)) == {0, 1, 2}, "cell x-ray must hold the family's cells"
    _click("Lineage focus: ON")
    assert C.visible and not X.visible
    state.df.loc[state.df["track_id"] == 2, "parent_id"] = -1

    # -- save
    _click("SAVE ALL")
    out = pd.read_csv(csv)
    assert all(c in out.columns for c in cells.CELL_COLS)
    st = out.groupby("track_id")["pair_status"].first().to_dict()
    assert st == {1: "paired", 2: "multinucleated", 3: "multinucleated", 4: "unpaired"}, st
    saved = tifffile.imread(os.path.join(work, "wc.tif"))
    assert set(np.unique(saved[0])) == {0, 1, 2, cells.CELL_UNPAIRED_BASE + 1}
    assert (out["cell_link"] == "auto").all() and (out.loc[out.track_id == 3, "cell_label"] == 2).all()
    feats = [f for f in os.listdir(os.path.join(work, "exports")) if f.endswith("_features.csv")]
    fe = pd.read_csv(os.path.join(work, "exports", feats[0]))
    assert fe["cell_cii"].notna().sum() == 3 * T and "cell_cii_rot_crofton" in fe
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
    # -- cell <-> nuclei window: take nucleus 3 out of cell 2 from frame 1 on,
    #    then undo with one Ctrl+Z
    _click("Pair nuclei <-> cells")
    for sb in QApplication.allWidgets():
        if type(sb).__name__ == "QLargeIntSpinBox" and sb.maximum() == 2_000_000_000:
            sb.setValue(2)
    _click("Edit cell <-> nuclei")
    ed = [w for w in QApplication.topLevelWidgets()
          if w.windowTitle().startswith("Cell <-> nuclei")][0]
    assert sorted(ed.lst.item(i).data(256) for i in range(ed.lst.count())) == [2, 3]
    viewer.dims.set_current_step(0, 1)
    ed.refresh()
    ed.scope.setCurrentText("From this frame on")
    ed.lst.setCurrentRow([ed.lst.item(i).data(256) for i in range(ed.lst.count())].index(3))
    ed._detach()
    d = state.df.set_index(["frame", "track_id"])
    assert d.loc[(0, 3), "cell_label"] == 2 and d.loc[(0, 3), "cell_link"] == "auto"
    assert all(d.loc[(f, 3), "cell_label"] == 0 and d.loc[(f, 3), "cell_link"] == "manual"
               for f in range(1, T))
    assert all(d.loc[(f, 2), "pair_status"] == "paired" for f in range(1, T))
    _click("Pair nuclei <-> cells")                     # manual link survives a re-pair
    assert (state.df.loc[(state.df.track_id == 3) & (state.df.frame >= 1), "cell_label"] == 0).all()
    viewer.layers.selection.active = C
    press("Control-Z"); press("Control-Z")              # undo re-pair, then the edit
    d = state.df.set_index(["frame", "track_id"])
    assert all(d.loc[(f, 3), "cell_label"] == 2 for f in range(T)), "Ctrl+Z did not undo the edit"
    # -- one cell over time: nucleus + cell shape per frame, follows [A] and frame
    for sb in QApplication.allWidgets():
        if type(sb).__name__ == "QLargeIntSpinBox" and sb.maximum() == 2_000_000_000:
            sb.setValue(1)                 # [A] and [B] alike: Qt's order varies
    _click("Cell [A] over time")
    tl = [w for w in QApplication.topLevelWidgets()
          if w.windowTitle() == "Cell 1 over time"][0]
    assert tl.table.rowCount() == T and {"nii", "cell_cii"} <= set(tl.df.columns)
    assert tl.df["cell_cii"].notna().all()
    viewer.dims.set_current_step(0, 2)
    assert tl.frame == 2 and tl.table.currentRow() == 2
    tl._row_clicked(0, 0)
    assert viewer.dims.current_step[0] == 0
    # scrub: the slider and a drag on the plot move the movie; the camera
    # follows the cell (track 1 sits at x=13, y=13)
    viewer.camera.center = (0.0, 50.0, 70.0)
    tl.slider.setValue(3)
    assert viewer.dims.current_step[0] == 3
    assert tuple(np.round(viewer.camera.center[-2:], 3)) == (13.0, 13.0), viewer.camera.center
    from types import SimpleNamespace
    tl._scrub(SimpleNamespace(inaxes=tl.ax, xdata=1.2, name="motion_notify_event", button=1))
    assert viewer.dims.current_step[0] == 1 and tl.slider.value() == 1
    tl._scrub(SimpleNamespace(inaxes=tl.ax, xdata=3.0, name="motion_notify_event", button=None))
    assert viewer.dims.current_step[0] == 1, "moving without the button pressed must not scrub"
    assert list(tl._vline.get_xdata()) == [1, 1]
    # Focus box = the viewer's focus mode on this cell, both ways
    tl.focus.setChecked(True)
    assert _button("Focus mode: ON").text.startswith("Focus mode: ON (ID 1)")
    _click("Focus mode: ON")                            # turned off from the panel
    assert not tl.focus.isChecked()
    # Shift/Ctrl+click on the cytoplasm gives the nucleus linked to that cell
    on_click = [cb for cb in viewer.mouse_drag_callbacks if cb.__name__ == "on_click"][0]
    ida = idb = None
    for sb in QApplication.allWidgets():
        if type(sb).__name__ == "QLargeIntSpinBox" and sb.maximum() == 2_000_000_000:
            ida, idb = (sb, idb) if ida is None else (ida, sb)
    on_click(viewer, SimpleNamespace(modifiers=["Shift"], position=(1, 5, 5)))
    on_click(viewer, SimpleNamespace(modifiers=["Control"], position=(1, 5, 50)))
    assert {ida.value(), idb.value()} == {1, 2}, (ida.value(), idb.value())   # 2 = multinucleated
    on_click(viewer, SimpleNamespace(modifiers=["Shift"], position=(1, 45, 10)))   # orphan cell
    assert 0 in {ida.value(), idb.value()}
    for sb in QApplication.allWidgets():
        if type(sb).__name__ == "QLargeIntSpinBox" and sb.maximum() == 2_000_000_000:
            sb.setValue(4)                 # [A] and [B] alike: Qt's order varies
    assert tl.windowTitle() == "Cell 4 over time" and "cell_cii" not in tl.df   # no cell
    # -- a measured readout shows up in the plot dropdowns right away
    from qtpy.QtWidgets import QComboBox
    def _items_with(suffix):
        return [cb for cb in QApplication.allWidgets() if isinstance(cb, QComboBox)
                and any(cb.itemText(i).endswith(suffix) for i in range(cb.count()))]
    assert not _items_with("_cn_ratio")
    _click("Compute C/N ratio")
    assert len(_items_with("_cn_ratio")) >= 4, "C/N not in gradient, trajectory, custom X and Y"
    assert tl.isVisible() and [c for c in tl.df.columns if c.endswith("_cn_ratio")], \
        "the open cell window did not pick up the new readout"
    # -- the readout is cached per frame: a click, an edit, a save, a reopening
    from curator import readout_cache as rc
    _click("Measure nuclear texture")
    done, orig = [], rc.cn_readout
    tdone, torig = [], rc.texture_readout
    def _spy(*a, **k):
        r = orig(*a, **k)
        done.append(r[1])
        return r
    def _tspy(*a, **k):
        r = torig(*a, **k)
        tdone.append(r[1])
        return r
    rc.cn_readout, rc.texture_readout = _spy, _tspy
    _click("Compute C/N ratio")
    assert done[-1] == 0, f"nothing changed, yet {done[-1]} frames recomputed"
    _click("Measure nuclear texture")
    assert tdone[-1] == 0, f"texture: nothing changed, yet {tdone[-1]} frames recomputed"
    state.mask[1][state.mask[1] == 1] = 0                # erase cell 1 in frame 1
    labels_layer = viewer.layers[[L.name for L in viewer.layers
                                  if L.__class__.__name__ == "Labels"][0]]
    _click("Compute C/N ratio")
    assert done[-1] == 1, f"one frame edited, {done[-1]} recomputed"
    _click("Measure nuclear texture")
    assert tdone[-1] == 1, f"texture: one frame edited, {tdone[-1]} recomputed"
    n_before, tn_before = len(done), len(tdone)
    _click("SAVE ALL")
    assert len(done) == n_before + 1, "save did not refresh the readout"
    assert done[-1] == 0, f"save recomputed {done[-1]} frames already up to date"
    assert len(tdone) == tn_before + 1 and tdone[-1] == 0, "texture not refreshed at save"
    rc.cn_readout, rc.texture_readout = orig, torig
    old_combos = set(map(id, _items_with("_cn_ratio")))
    viewer.close()
    df2, masks2, images2, *_ = data_io.load_data(csv, mask_path, mask_path, None)
    viewer = ui.build_viewer(CuratorState(df2, masks2), images, csv,   # same pixels as before
                             mask_path, work, treat.default_config(),
                             Thresholds(min_valid_frames=1), None)
    fresh = [cb for cb in _items_with("_cn_ratio") if id(cb) not in old_combos]
    assert len(fresh) == 5, f"reopened session offers C/N in {len(fresh)} lists, not 5 (gradient, trajectory, custom X/Y, event-aligned)"
    assert _items_with("_nuc_median"), "reopened session lost the texture columns"
    rc.cn_readout, rc.texture_readout = _spy, _tspy
    _click("SAVE ALL")
    assert done[-1] == 0, f"first save after reopening recomputed {done[-1]} frames"
    assert tdone[-1] == 0, f"texture: first save after reopening recomputed {tdone[-1]}"
    rc.cn_readout, rc.texture_readout = orig, torig
    viewer.close()
    print("UI SMOKE OK", work)


def main_without_cells():
    work = tempfile.mkdtemp()
    csv, mask_path, T = _session(work, cell=False)
    df, masks, images, *_ = data_io.load_data(csv, mask_path, mask_path, None)
    state = CuratorState(df, masks)
    from curator import ui
    viewer = ui.build_viewer(state, images.astype(np.uint16), csv, mask_path, work,
                             treat.default_config(), Thresholds(min_valid_frames=1), None)
    assert "whole_cell_mask" not in viewer.layers
    _click("Edit cell <-> nuclei")                       # only warns
    _click("Focus mode: OFF")                            # no cell layer to touch
    _click("SAVE ALL")
    out = pd.read_csv(csv)
    assert not {"cell_label", "cell_link", "pair_status", "n_nuclei"} & set(out.columns)
    viewer.close()
    print("UI SMOKE (no cell mask) OK", work)


def main_old_session():
    """A table and cell mask saved by 0.11: 'conflict' status, no cell_link, the
    conflict cell parked at CELL_UNPAIRED_BASE. Pressing Pair must upgrade it."""
    from qtpy.QtWidgets import QApplication
    work = tempfile.mkdtemp()
    csv, mask_path, T = _session(work)
    B = cells.CELL_UNPAIRED_BASE
    wc = tifffile.imread(os.path.join(work, "wc.tif"))
    wc[wc == 7], wc[wc == 9], wc[wc == 11] = 1, B + 1, B + 2
    tifffile.imwrite(os.path.join(work, "wc.tif"), wc)
    old = pd.read_csv(csv)
    old["cell_label"] = old["track_id"].map({1: 1}).fillna(0).astype(int)
    old["pair_status"] = old["track_id"].map(
        {1: "paired", 2: "conflict", 3: "conflict", 4: "unpaired"})
    old.to_csv(csv, index=False)
    df, masks, images, *_ = data_io.load_data(csv, mask_path, mask_path, None)
    state = CuratorState(df, masks)
    from curator import ui
    viewer = ui.build_viewer(state, images.astype(np.uint16), csv, mask_path, work,
                             treat.default_config(), Thresholds(min_valid_frames=1), None)
    _click("Pair nuclei <-> cells")
    d = state.df.set_index(["frame", "track_id"])
    for f in range(T):
        for tid in (2, 3):
            assert d.loc[(f, tid), "cell_label"] == 2, d.loc[(f, tid)]
            assert d.loc[(f, tid), "pair_status"] == "multinucleated"
            assert d.loc[(f, tid), "cell_link"] == "auto"
    for sb in QApplication.allWidgets():
        if type(sb).__name__ == "QLargeIntSpinBox" and sb.maximum() == 2_000_000_000:
            sb.setValue(3)
    _click("Edit cell <-> nuclei")
    ed = [w for w in QApplication.topLevelWidgets()
          if w.windowTitle() == "Cell <-> nuclei of 3"][0]
    assert sorted(ed.lst.item(i).data(256) for i in range(ed.lst.count())) == [2, 3]
    # attach nucleus 4 to cell 2 for the whole movie, with the cell erased in
    # the last frame: that frame is skipped and reported
    C = viewer.layers["whole_cell_mask"]
    C.data[T - 1][C.data[T - 1] == 2] = 0
    ed.scope.setCurrentText("Whole movie")
    ed.id_spin.setValue(4)
    ed._attach()
    assert "1 skipped" in ed.status.text(), ed.status.text()
    d = state.df.set_index(["frame", "track_id"])
    assert all(d.loc[(f, 4), "cell_label"] == 2 for f in range(T - 1))
    assert d.loc[(T - 1, 4), "cell_label"] == 0
    ed.lst.setCurrentRow([ed.lst.item(i).data(256) for i in range(ed.lst.count())].index(4))
    ed._auto()                                           # back to automatic
    assert (state.df.loc[state.df.track_id == 4, "cell_link"] == "auto").all()
    assert (state.df.loc[state.df.track_id == 4, "cell_label"] == 0).all()
    viewer.close()
    print("UI SMOKE (0.11 session) OK", work)


if __name__ == "__main__":
    main()
    main_without_cells()
    main_old_session()
