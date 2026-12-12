"""
Runnable checks for the whole-cell mask pairing (curator.cells).

Plain asserts: ``python test_cells.py`` or ``pytest test_cells.py``.
"""

import numpy as np
import pandas as pd

from curator import cells, analysis


def _frame():
    """One frame, four situations side by side.

    nucleus 1 inside cell 10 (paired); nuclei 2 and 3 inside cell 20 (conflict);
    nucleus 4 outside every cell (unpaired); cell 30 holds no nucleus (orphan).
    """
    nuc = np.zeros((40, 80), np.uint32)
    cel = np.zeros((40, 80), np.uint32)
    cel[2:20, 2:20] = 10;  nuc[8:12, 8:12] = 1
    cel[2:20, 25:50] = 20; nuc[8:12, 28:32] = 2; nuc[8:12, 40:44] = 3
    nuc[30:34, 60:64] = 4
    cel[25:38, 2:20] = 30
    return nuc, cel


def test_pair_frame_cases():
    nuc, cel = _frame()
    pairs, orphans = cells.pair_frame(nuc, cel)
    assert pairs[1] == (10, cells.PAIRED)
    assert pairs[2] == (20, cells.CONFLICT) and pairs[3] == (20, cells.CONFLICT)
    assert pairs[4] == (0, cells.UNPAIRED)
    assert orphans == [30]              # a contested cell is not an orphan


def test_min_frac_boundary():
    nuc = np.zeros((10, 10), np.uint32); cel = np.zeros((10, 10), np.uint32)
    nuc[0:4, 0:4] = 1                   # 16 px
    cel[0:2, 0:4] = 5                   # covers exactly 8 px = 0.5
    assert cells.pair_frame(nuc, cel, 0.5)[0][1] == (5, cells.PAIRED)
    assert cells.pair_frame(nuc, cel, 0.6)[0][1] == (0, cells.UNPAIRED)


def test_relabel_round_trip_and_no_loss():
    nuc, cel = _frame()
    ns, cs = nuc[None], cel[None]
    rel = cells.relabel_cells(ns, cs)
    assert set(np.unique(rel[0])) == {0, 1, cells.CELL_UNPAIRED_BASE + 1,
                                      cells.CELL_UNPAIRED_BASE + 2}
    assert ((rel > 0) == (cs > 0)).all()          # no cell pixel lost
    p1, _ = cells.pair_stack(ns, cs)
    p2, _ = cells.pair_stack(ns, rel)
    s1 = p1.set_index("track_id")["pair_status"]
    s2 = p2.set_index("track_id")["pair_status"]
    assert s1.equals(s2)
    assert p2.set_index("track_id").loc[1, "cell_label"] == 1
    # Saving twice is stable.
    assert (cells.relabel_cells(ns, rel) == rel).all()


def test_cell_table_cii_equals_nii_of_same_shape():
    nuc, cel = _frame()
    t = cells.cell_table(nuc[None], cel[None]).set_index("track_id")
    shape = np.where(cel == 10, 1, 0).astype(np.uint32)[None]
    nii = analysis.nuclear_morphometry(shape).iloc[0]["nii"]
    assert np.isclose(t.loc[1, "cell_cii"], nii)
    assert t.loc[1, "cell_area_px"] == 18 * 18
    assert t.loc[1, "cyto_area_px"] == 18 * 18 - 16
    assert np.isnan(t.loc[2, "cell_cii"]) and np.isnan(t.loc[4, "cell_area_px"])


def test_near_division():
    df = pd.DataFrame({"track_id": [5, 6, 7], "frame": [10, 11, 11],
                       "parent_id": [-1, 5, 5]})
    assert cells.near_division(df, [6], 13)
    assert cells.near_division(df, [5], 9)
    assert not cells.near_division(df, [6], 20)




def test_quarantined_nucleus_claims_nothing():
    from curator.config import QUARANTINE_START
    nuc = np.zeros((20, 20), np.uint32); cel = np.zeros_like(nuc)
    cel[2:18, 2:18] = 5
    nuc[4:8, 4:8] = 1
    nuc[10:14, 10:14] = QUARANTINE_START + 3          # would make a conflict
    pairs, orphans = cells.pair_frame(nuc, cel)
    assert pairs == {1: (5, cells.PAIRED)} and orphans == []


def test_centroids_with_huge_ids_and_variants():
    from skimage.measure import regionprops
    from skimage.transform import rotate
    p = np.zeros((40, 40), np.uint32)
    p[2:4, 2:4] = 3_000_000_000
    assert analysis.centroids_for_frame(p) == {3_000_000_000: (2.5, 2.5)}
    m = np.zeros((120, 120), np.uint8); m[50:70, 30:90] = 1
    d0 = analysis.nma_descriptors(regionprops(m)[0])
    r = (rotate(m.astype(float), 30, order=0, preserve_range=True) > .5).astype(np.uint8)
    d30 = analysis.nma_descriptors(regionprops(r)[0])
    assert d0["area_box_rot"] == d0["area_box"] == 1.0
    assert d30["area_box"] < 0.5 < 0.9 < d30["area_box_rot"]     # axis box collapses, rotated does not


def test_cytoplasm_from_cell_mask():
    from curator import fluorescence
    nuc = np.zeros((1, 30, 30), np.uint32); cel = np.zeros_like(nuc)
    nuc[0, 12:18, 12:18] = 7; cel[0, 5:25, 5:25] = 7
    ch = np.where(nuc > 0, 100.0, 0.0) + np.where((cel > 0) & (nuc == 0), 50.0, 0.0)
    df = fluorescence.measure_intensity(ch, nuc, "erk", subtract_background=False,
                                        cell_mask=cel)
    row = df.iloc[0]
    assert row["erk_cytocell_px"] == 400 - 36 and row["erk_cytocell_median"] == 50
    assert row["erk_cn_ratio_cellmask"] == 0.5
    assert "erk_cn_ratio" in df          # ring columns untouched


def test_relabel_round_trip():
    nuc = np.zeros((2, 20, 30), np.uint32)
    cel = np.zeros((2, 20, 30), np.uint32)
    nuc[:, 2:5, 2:5] = 9; cel[0, 0:8, 0:8] = 40; cel[1, 0:8, 0:8] = 55   # paired, ID drifts
    nuc[:, 2:5, 12:15] = 3; nuc[:, 2:5, 16:19] = 4; cel[:, 0:8, 10:20] = 41  # conflict
    cel[:, 12:18, 22:28] = 77                                            # orphan
    new, maps = cells.relabel_cells(nuc, cel, return_maps=True)
    assert (new[:, 0, 0] == 9).all(), "paired cell must carry the nucleus ID in every frame"
    back = new.copy()
    cells.undo_relabel(back, maps)
    assert (back == cel).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
