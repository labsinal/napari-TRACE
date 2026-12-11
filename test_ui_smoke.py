"""Headless smoke test of curator.ui (python test_ui_smoke.py).

Synthetic session with a whole-cell mask in the meta: autoload, pairing review,
SAVE ALL (CSV columns, relabelled cell mask, provenance, save twice), then the
CloMA-style refine and the single Ctrl+Z timeline pressed through napari's own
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
    napari.run = lambda *a, **k: None
    from curator import ui
    viewer = ui.build_viewer(state, images.astype(np.uint16), csv, mask_path, work,
                             treat.default_config(), Thresholds(min_valid_frames=1), None)
    assert "whole_cell_mask" in viewer.layers, "cell layer not autoloaded"

    # -- pairing review
    _click("Pair nuclei <-> cells")
    dlg = [w for w in QApplication.topLevelWidgets()
           if w.windowTitle().startswith("Nucleus <-> cell")][0]
    assert dlg.lst.count() == T * 3, dlg.lst.count()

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

    # -- refine + one Ctrl+Z timeline, keys resolved by napari with the mask active
    L = viewer.layers["cell_mask"]                      # nucleus layer
    viewer.layers.selection.active = L
    viewer.dims.set_current_step(0, 0)                  # napari 0.5 opens mid-movie
    press = viewer.window._qt_viewer._key_map_handler.press_key
    before = state.mask[0].copy()
    yy, xx = np.mgrid[36:50, 76:90]
    L.data_setitem((np.zeros(yy.size, int), yy.ravel(), xx.ravel()), 4)   # thick brush
    painted = state.mask[0].copy()
    assert (painted == 4).sum() == 14 * 14
    L.selected_label = 4
    _click("Refine painted label")
    assert ((state.mask[0] == 4) == (before == 4)).all(), "refine did not shrink to the nucleus"
    press("Control-Z")                                  # undoes the refine (curator)
    assert (state.mask[0] == painted).all(), "Ctrl+Z did not undo the refine"
    press("Control-Z")                                  # then the brush stroke (napari)
    assert (state.mask[0] == before).all(), "Ctrl+Z did not undo the brush"
    print("UI SMOKE OK", work)


if __name__ == "__main__":
    main()
