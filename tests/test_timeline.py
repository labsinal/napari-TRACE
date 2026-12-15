"""One cell over time (python test_timeline.py)."""
import numpy as np
import pandas as pd

from curator import analysis


def _movie():
    T = 4
    nuc = np.zeros((T, 40, 40), np.uint32); cel = np.zeros_like(nuc)
    for f in range(3):                     # frame 3 is gap-filled: no mask
        nuc[f, 10:16, 10:16 + f] = 5       # grows one column per frame
        nuc[f, 25:30, 25:30] = 9
    cel[:, 5:22, 5:24] = 5                 # raw label 5 holds nucleus 5
    df = pd.DataFrame([{"track_id": t, "frame": f, "pos_x": 0.0, "pos_y": 0.0,
                        "interpolated": f == 3 and t == 5}
                       for f in range(T) for t in (5, 9)])
    return df, nuc, cel


def test_nucleus_cell_and_extra_tables_per_frame():
    df, nuc, cel = _movie()
    erk = pd.DataFrame({"track_id": [5, 5, 9], "frame": [0, 1, 0], "erk_cn_ratio": [1.5, 1.7, 9.0]})
    t = analysis.track_timeline(df, nuc, 5, extra_tables=[erk], cell_stack=cel).set_index("frame")
    assert list(t.index) == [0, 1, 2, 3]
    assert list(t["area_px"].iloc[:3]) == [36, 42, 48] and np.isnan(t.loc[3, "area_px"])
    assert "nii" in t and t["nii"].iloc[:3].notna().all()
    assert t.loc[0, "cell_area_px"] == 17 * 19 and "cell_cii" in t and "cell_nii" not in t
    assert t.loc[1, "erk_cn_ratio"] == 1.7 and np.isnan(t.loc[2, "erk_cn_ratio"])
    assert bool(t.loc[3, "interpolated"])


def test_stored_link_wins_and_no_cell_columns_without_a_cell_mask():
    df, nuc, cel = _movie()
    # after pairing, nucleus 9 is linked by hand to cell 5 in frame 0 only
    df["cell_label"] = np.where(df.track_id == 5, 5, 0)
    df.loc[(df.track_id == 9) & (df.frame == 0), "cell_label"] = 5
    df["cell_link"] = "auto"
    t = analysis.track_timeline(df, nuc, 9, cell_stack=cel).set_index("frame")
    assert t.loc[0, "cell_area_px"] == 17 * 19 and np.isnan(t.loc[1, "cell_area_px"])
    t2 = analysis.track_timeline(df.drop(columns=["cell_label", "cell_link"]), nuc, 9)
    assert not [c for c in t2 if c.startswith("cell_")]


if __name__ == "__main__":
    test_nucleus_cell_and_extra_tables_per_frame(); print("ok test_nucleus_cell_and_extra_tables_per_frame")
    test_stored_link_wins_and_no_cell_columns_without_a_cell_mask(); print("ok test_stored_link_wins_and_no_cell_columns_without_a_cell_mask")
