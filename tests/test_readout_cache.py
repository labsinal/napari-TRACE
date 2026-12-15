"""Fluorescence cache: only changed frames are recomputed, and give the same numbers."""
import os
import tempfile

import numpy as np
import pandas as pd

from curator import readout_cache as rc

P = dict(channel="ch", dilation=3, gap=1, background_mode="non_cell_median",
         ellipse=False, neighbor_gap=0, roi_layer=None)


def _movie(T=4):
    rng = np.random.default_rng(1)
    mask = np.zeros((T, 64, 64), np.uint32)
    for f in range(T):
        mask[f, 10:20, 10:20] = 1
        mask[f, 30:42, 30 + f:42 + f] = 2
    stack = rng.integers(50, 3000, (T, 64, 64)).astype(np.uint16)
    return stack, mask


def _paths():
    d = tempfile.mkdtemp()
    return os.path.join(d, "a_ch_cn_ratio.csv"), os.path.join(d, "b_ch_cn_ratio.csv")


def test_cn_only_changed_frames_and_same_as_full():
    stack, mask = _movie()
    a, b = _paths()
    t, n = rc.cn_readout(a, P, stack, mask)
    assert n == 4 and len(t) == 8
    assert rc.cn_readout(a, P, stack, mask)[1] == 0, "nothing changed: nothing recomputed"
    mask[2, 10:20, 20:24] = 1                       # grow cell 1 in frame 2
    t, n = rc.cn_readout(a, P, stack, mask)
    assert n == 1
    full, _ = rc.cn_readout(b, P, stack, mask)
    pd.testing.assert_frame_equal(t, full, check_dtype=False)
    assert rc.cn_readout(a, dict(P, gap=2), stack, mask)[1] == 4, "new parameter: all"


def test_links_and_cell_mask_change_one_frame():
    stack, mask = _movie()
    cell = mask.copy()
    cell[:, 8:22, 8:22] = np.where(mask[:, 8:22, 8:22] == 0, 1, mask[:, 8:22, 8:22])
    links = {(f, t): t for f in range(4) for t in (1, 2)}
    a, b = _paths()
    rc.cn_readout(a, P, stack, mask, cell_mask=cell, links=links)
    links[(3, 2)] = 1                                # relinked by hand in frame 3
    t, n = rc.cn_readout(a, P, stack, mask, cell_mask=cell, links=links)
    assert n == 1
    full, _ = rc.cn_readout(b, P, stack, mask, cell_mask=cell, links=links)
    pd.testing.assert_frame_equal(t, full, check_dtype=False)


def test_texture_keeps_its_range_and_drift_covers_the_movie():
    stack, mask = _movie()
    a, b = _paths()
    t0, _ = rc.texture_readout(a, P, stack, mask)
    rng = t0.attrs["texture"]
    mask[1, 10:20, 20:26] = 1
    t1, n = rc.texture_readout(a, P, stack, mask)
    assert n == 1 and t1.attrs["texture"] == rng
    keep = t0["frame"] != 1
    pd.testing.assert_frame_equal(
        t1[t1["frame"] != 1].drop(columns="ch_signal_drift").reset_index(drop=True),
        t0[keep].drop(columns="ch_signal_drift").reset_index(drop=True), check_dtype=False)
    assert t1["ch_signal_drift"].notna().all() and len(t1) == len(t0)


def test_reopen_drops_frames_whose_mask_changed():
    stack, mask = _movie()
    a, _ = _paths()
    rc.cn_readout(a, P, stack, mask)
    t, meta, stale = rc.load_at_open(a, mask)
    assert stale == [] and len(t) == 8 and meta["params"]["channel"] == "ch"
    mask[3, 10:20, 10:20] = 0                        # edited and saved, never recomputed
    t, meta, stale = rc.load_at_open(a, mask)
    assert stale == [3] and 3 not in set(t["frame"])
    assert rc.load_at_open(a + "x", mask)[0] is None


def test_export_cache_matches_a_fresh_measure():
    from curator import exports
    stack, mask = _movie()
    T = mask.shape[0]
    df = pd.DataFrame([(t, f, 15.0, 15.0) for f in range(T) for t in (1, 2)],
                      columns=["track_id", "frame", "pos_x", "pos_y"])
    d = tempfile.mkdtemp()
    ring = dict(dilation=3, gap=1, background_mode="non_cell_median", neighbor_gap=0)
    kw = dict(channels={"ch": stack}, ring_opts=ring)
    fresh = exports.features_table(df, mask, **kw)
    cached = exports.features_table(df, mask, cache_prefix=os.path.join(d, "b"), **kw)
    ch = [c for c in fresh.columns if c.startswith("ch_")]
    assert len(ch) > 30 and set(ch) <= set(cached.columns)
    pd.testing.assert_frame_equal(fresh[ch], cached[ch], check_dtype=False)
    assert cached.attrs["texture"]["ch"] == fresh.attrs["texture"]["ch"]
    mask[2, 10:20, 20:24] = 1                                # edit frame 2
    fresh = exports.features_table(df, mask, **kw)
    cached = exports.features_table(df, mask, cache_prefix=os.path.join(d, "b"), **kw)
    meta = rc._load(os.path.join(d, "b_ch_measure_cache.csv"))[1]
    assert meta is not None
    not_hara = [c for c in ch if "_hara_" not in c]          # texture keeps its range
    pd.testing.assert_frame_equal(fresh[not_hara], cached[not_hara], check_dtype=False)


if __name__ == "__main__":
    for fn in (test_cn_only_changed_frames_and_same_as_full,
               test_links_and_cell_mask_change_one_frame,
               test_texture_keeps_its_range_and_drift_covers_the_movie,
               test_reopen_drops_frames_whose_mask_changed,
               test_export_cache_matches_a_fresh_measure):
        fn(); print("ok", fn.__name__)
