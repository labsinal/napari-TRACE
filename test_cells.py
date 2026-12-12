"""
Runnable checks for the whole-cell mask pairing (curator.cells).

Plain asserts: ``python test_cells.py`` or ``pytest test_cells.py``.
"""

import numpy as np
import pandas as pd

from curator import cells, analysis


def _frame():
    """One frame, four situations side by side.

    nucleus 1 inside cell 10 (paired); nuclei 2 and 3 inside cell 20 (multinucleated);
    nucleus 4 outside every cell (unpaired); cell 30 holds no nucleus (orphan).
    """
    nuc = np.zeros((40, 80), np.uint32)
    cel = np.zeros((40, 80), np.uint32)
    cel[2:20, 2:20] = 10;  nuc[8:12, 8:12] = 1
    cel[2:20, 25:50] = 20; nuc[8:12, 28:32] = 2; nuc[8:12, 40:44] = 3
    nuc[30:34, 60:64] = 4
    cel[25:38, 2:20] = 30
    return nuc, cel


def test_link_frame_cases():
    nuc, cel = _frame()
    links, orphans, _, _ = cells.link_frame(nuc, cel)
    assert links[1] == (1, cells.PAIRED, 1)
    assert links[2] == (2, cells.MULTI, 2) and links[3] == (2, cells.MULTI, 2)
    assert links[4] == (0, cells.UNPAIRED, 0)
    assert orphans == [cells.CELL_UNPAIRED_BASE + 1]


def test_min_frac_boundary():
    nuc = np.zeros((10, 10), np.uint32); cel = np.zeros((10, 10), np.uint32)
    nuc[0:4, 0:4] = 1                   # 16 px
    cel[0:2, 0:4] = 5                   # covers exactly 8 px = 0.5
    assert cells.link_frame(nuc, cel, 0.5)[0][1] == (1, cells.PAIRED, 1)
    assert cells.link_frame(nuc, cel, 0.6)[0][1] == (0, cells.UNPAIRED, 0)


def test_relabel_round_trip_and_no_loss():
    nuc, cel = _frame()
    ns, cs = nuc[None], cel[None]
    rel = cells.relabel_cells(ns, cs)
    assert set(np.unique(rel[0])) == {0, 1, 2, cells.CELL_UNPAIRED_BASE + 1}
    assert ((rel > 0) == (cs > 0)).all()          # no cell pixel lost
    _, l1, _, _ = cells.link_cells(ns, cs)
    _, l2, _, _ = cells.link_cells(ns, rel)
    assert l1.equals(l2)
    assert (cells.relabel_cells(ns, rel) == rel).all()   # pairing twice is stable


def test_cell_table_cii_equals_nii_of_same_shape():
    nuc, cel = _frame()
    relab, links, _, _ = cells.link_cells(nuc[None], cel[None])
    t = cells.cell_table(relab, links, nuc[None]).set_index("track_id")
    shape = np.where(cel == 10, 1, 0).astype(np.uint32)[None]
    nii = analysis.nuclear_morphometry(shape).iloc[0]["nii"]
    assert np.isclose(t.loc[1, "cell_cii"], nii)
    assert t.loc[1, "cell_area_px"] == 18 * 18
    assert t.loc[1, "cyto_area_px"] == 18 * 18 - 16
    assert np.isnan(t.loc[4, "cell_area_px"])


def test_multinucleated_rows_share_the_cell():
    nuc, cel = _frame()
    relab, links, _, _ = cells.link_cells(nuc[None], cel[None])
    t = cells.cell_table(relab, links, nuc[None]).set_index("track_id")
    assert t.loc[2, "cell_label"] == t.loc[3, "cell_label"] == 2
    assert t.loc[2, "n_nuclei"] == t.loc[3, "n_nuclei"] == 2
    assert t.loc[2, "cell_area_px"] == t.loc[3, "cell_area_px"] == 18 * 25
    assert t.loc[2, "cyto_area_px"] == 18 * 25 - 2 * 16     # minus BOTH nuclei


def test_manual_link_survives_and_renames():
    nuc, cel = _frame()
    # nucleus 1 forced out of its cell; nucleus 4 forced into cell 20 (raw label)
    manual = {(0, 1): 0, (0, 4): 20}
    relab, links, _, _ = cells.link_cells(nuc[None], cel[None], manual=manual)
    l = links.set_index("track_id")
    assert l.loc[1, "pair_status"] == cells.UNPAIRED
    assert l.loc[4, "cell_label"] == 2 and l.loc[4, "n_nuclei"] == 3
    # the cell got relabelled to 2; feeding the stored labels back is stable
    again = {(0, 1): 0, (0, 4): int(l.loc[4, "cell_label"])}
    relab2, links2, _, _ = cells.link_cells(nuc[None], relab, manual=again)
    assert links2.equals(links) and (relab2 == relab).all()


def test_manual_and_apply_links_on_a_table():
    df = pd.DataFrame({"frame": [0, 0], "track_id": [1, 4],
                       "cell_label": [0, 20], "cell_link": ["manual", "auto"]})
    assert cells.manual_links(df) == {(0, 1): 0}
    links = pd.DataFrame({"frame": [0], "track_id": [1], "cell_label": [0],
                          "pair_status": [cells.UNPAIRED], "n_nuclei": [0]})
    out = cells.apply_links(df, links)
    assert list(out["cell_link"]) == ["manual", "auto"]
    assert out.set_index("track_id").loc[4, "cell_label"] == 0     # no link row -> 0
    assert cells.manual_links(pd.DataFrame({"frame": [0], "track_id": [1]})) == {}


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
    nuc[10:14, 10:14] = QUARANTINE_START + 3          # would make it multinucleated
    links, orphans, _, _ = cells.link_frame(nuc, cel)
    assert links == {1: (1, cells.PAIRED, 1)} and orphans == []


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
    nuc[:, 2:5, 12:15] = 3; nuc[:, 2:5, 16:19] = 4; cel[:, 0:8, 10:20] = 41  # multinucleated
    cel[:, 12:18, 22:28] = 77                                            # orphan
    new, maps = cells.relabel_cells(nuc, cel, return_maps=True)
    assert (new[:, 0, 0] == 9).all(), "paired cell must carry the nucleus ID in every frame"
    back = new.copy()
    cells.undo_relabel(back, maps)
    assert (back == cel).all()


def test_cytoplasm_of_a_multinucleated_cell():
    from curator import fluorescence
    nuc = np.zeros((1, 30, 40), np.uint32); cel = np.zeros_like(nuc)
    nuc[0, 10:16, 6:12] = 3; nuc[0, 10:16, 26:32] = 8; cel[0, 2:28, 2:38] = 55
    relab, links, _, _ = cells.link_cells(nuc, cel)
    ch = np.where(nuc > 0, 100.0, 0.0) + np.where((cel > 0) & (nuc == 0), 50.0, 0.0)
    df = fluorescence.measure_intensity(ch, nuc, "erk", subtract_background=False,
                                        cell_mask=relab,
                                        cell_links=cells.links_dict(links)).set_index("track_id")
    cyto_px = 26 * 36 - 2 * 36
    assert df.loc[3, "erk_cytocell_px"] == df.loc[8, "erk_cytocell_px"] == cyto_px
    assert df.loc[8, "erk_cn_ratio_cellmask"] == 0.5


def test_nucleus_of_a_clicked_cell():
    df = pd.DataFrame({"frame": [0, 0, 0, 1], "track_id": [2, 3, 4, 2],
                       "cell_label": [2, 2, 0, 0], "cell_link": "auto"})
    assert cells.nucleus_of_cell(df, 0, 2) == 2          # multinucleated: smallest
    assert cells.nucleus_of_cell(df, 1, 2) == 0          # not linked in frame 1
    assert cells.nucleus_of_cell(df, 0, cells.CELL_UNPAIRED_BASE + 1) == 0
    old = df.drop(columns=["cell_label", "cell_link"])   # no pairing stored yet
    assert cells.nucleus_of_cell(old, 0, 3) == 3          # cell named after its nucleus
    assert cells.nucleus_of_cell(old, 0, 77) == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
