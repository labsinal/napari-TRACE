"""Regressions from the 2026-12-12 audit (Vault _ia/auditoria-trace/).

One test per finding, numbered as in the audit report. Every array is tiny on
purpose: item 1 is a memory blow-up, and its test spies on regionprops instead
of feeding it a 1e9 label.
"""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
import skimage.measure

from curator import analysis, config, stats, track_plots


def _row(t, f, x, y, oc="", par=-1, fase="control", **kw):
    return dict(track_id=t, frame=f, pos_x=float(x), pos_y=float(y), outcome=oc,
                parent_id=par, fase=fase, **kw)


# 1 -------------------------------------------------------------------------
def test_01_regionprops_never_sees_reserved_labels(monkeypatch):
    """regionprops allocates by the LARGEST label value: a quarantine ID
    (>= 1e9) costs ~8 GB per frame. Every whole-plane call must drop them."""
    seen = []

    def spy(plane, *a, **k):
        seen.append(int(np.asarray(plane).max()))
        return [] if spy.kind == "props" else {"label": [], "area": [], "perimeter": [],
                                                "solidity": [], "eccentricity": []}
    mask = np.zeros((1, 20, 20), np.uint32)
    mask[0, 2:6, 2:6] = 5
    mask[0, 10:15, 10:15] = config.QUARANTINE_START + 1

    spy.kind = "props"
    monkeypatch.setattr(skimage.measure, "regionprops", spy)
    analysis.nuclear_morphometry(mask)
    spy.kind = "table"
    monkeypatch.setattr(analysis, "regionprops_table", spy)
    monkeypatch.setattr(skimage.measure, "regionprops_table", spy)
    analysis.morphology_timeseries(mask)
    analysis.detect_morphology_errors(mask, config.Thresholds())
    df = pd.DataFrame([_row(5, 0, 4, 4)])
    track_plots.annotate_morphology(df, mask)
    assert seen and max(seen) < config.NORMAL_ID_MAX, seen


def _one_division():
    rows = [_row(1, f, 10, 10, "Mitosis") for f in range(5)]
    rows += [_row(2, 5, 8, 10, par=1)] + [_row(2, f, 8, 10) for f in range(6, 9)]
    rows += [_row(3, 5, 12, 10, par=1)] + [_row(3, f, 12, 10) for f in range(6, 9)]
    return pd.DataFrame(rows)


# 2 -------------------------------------------------------------------------
def test_02_division_counts_mothers_not_daughters():
    fig, total = stats.division_figure(_one_division(), None, 8)
    assert total == 1
    bars = fig.axes[0].patches
    assert [b.get_height() for b in bars] == [1] and bars[0].get_x() + bars[0].get_width() / 2 == 5


# 3 -------------------------------------------------------------------------
_GAP = np.array([0, 1, 2, 3, 4, 20, 21, 22, 23, 24], float)   # straight, 1 px/frame


def test_03_motility_uses_real_frame_lags():
    m = analysis.motility_metrics(_GAP, _GAP.copy(), np.zeros_like(_GAP), 1.0)
    assert m["anomalous_exponent"] == pytest.approx(2.0, abs=1e-6)   # ballistic
    # MSD(lag) = lag^2 exactly, at lags 1..4 (no pair spans 5..10 frames here)
    lags = np.arange(1, 5.0)
    assert m["diffusion_coeff"] == pytest.approx(np.polyfit(lags, lags ** 2, 1)[0] / 4)
    assert m["mean_turning_angle"] == pytest.approx(0.0)
    assert m["persistence_time"] != m["persistence_time"]   # straight line: never decays


def test_03_contiguous_tracks_unchanged():
    """A track with no hole must give exactly the pre-audit numbers."""
    import subprocess, os
    try:   # the 0.13.5 release, i.e. the code the audit measured
        src = subprocess.run(["git", "show", "a198832:curator/analysis.py"], capture_output=True,
                             text=True, encoding="utf-8", check=True,
                             cwd=os.path.dirname(os.path.abspath(__file__))).stdout
    except Exception:
        pytest.skip("git / commit a198832 not available")
    old = "a198832:curator/analysis.py"
    rng = np.random.default_rng(1)
    f = np.arange(30.0)
    x, y = np.cumsum(rng.normal(size=30)), np.cumsum(rng.normal(size=30))
    new = analysis.motility_metrics(f, x, y, 2.0)
    src = src.replace("from . import config", "from curator import config") \
        .replace("from .config import", "from curator.config import")
    import sys, types
    mod = types.ModuleType("old_analysis")
    sys.modules["old_analysis"] = mod          # dataclasses look the module up
    try:
        exec(compile(src, old, "exec"), mod.__dict__)
    finally:
        sys.modules.pop("old_analysis", None)
    ref = mod.motility_metrics(f, x, y, 2.0)
    for k in ref:
        assert new[k] == pytest.approx(ref[k], nan_ok=True), k


def test_03_msd_figure_and_window_speed_respect_holes():
    d = pd.DataFrame([_row(9, int(f), f, 0) for f in _GAP])
    fig = stats.msd_figure(d, 1.0, 1.0)
    xs, ys = fig.axes[0].lines[0].get_data()
    assert np.allclose(ys, xs ** 2)
    fig = stats.trajectories(d, mode="window", y_col="speed_mean", window=3)
    assert np.nanmax(fig.axes[0].lines[0].get_ydata()) == pytest.approx(1.0)


def test_03_export_windows_are_frame_windows():
    from curator import exports
    d = pd.DataFrame([_row(9, int(f), f, 0) for f in _GAP])
    w = exports.windows_table(d, None, window=3)
    r = w[w.frame_center == 4].iloc[0]
    assert (r.frame_start, r.frame_end, r.n_frames) == (3, 4, 2)
    assert w.speed_mean.max() == pytest.approx(1.0)


# 4 -------------------------------------------------------------------------
def test_04_summary_and_features_share_the_time_unit():
    from curator import exports, timeaxis
    import tempfile, json
    tt = timeaxis.build_time_table(n_frames=9, frame_interval=0.5)   # hours
    df = _one_division()
    feat = exports.features_table(df, None, frame_interval=30.0, time_table=tt)
    summ = analysis.compute_track_summary(df, None, frame_interval=30.0, time_table=tt)
    f_life = feat.loc[feat.track_id == 1, "lifetime"].dropna().iloc[0]
    assert summ.loc[summ.track_id == 1, "lifetime"].iloc[0] == pytest.approx(f_life) == 2.5
    d = tempfile.mkdtemp()
    res = exports.write_all(d, df, None, set(), set(), "x", frame_interval=30.0,
                            time_table=tt, provenance={"a": 1})
    s = pd.read_csv(res["files"]["summary"])
    assert s.loc[s.track_id == 1, "lifetime"].iloc[0] == pytest.approx(2.5)
    with open(res["files"]["provenance"], encoding="utf-8") as fh:
        prov = json.load(fh)
    assert prov["time_unit"] == "h"


# 5 -------------------------------------------------------------------------
def test_05_trajectory_axis_and_smoothing():
    d = pd.DataFrame([dict(_row(7, f, 50, 50), area_px=100.0) for f in range(12)])
    fig = stats.trajectories(d, mode="timeseries", y_col="area_px", smooth=5,
                             frame_interval=10.0)
    ax = fig.axes[0]
    assert np.allclose(ax.lines[0].get_ydata(), 100.0)        # no zero-padded edges
    assert "frame" in ax.get_xlabel() and "min" not in ax.get_xlabel()
    assert ax.lines[0].get_xdata().max() == 11                 # drawn in frames
    for mode, y in (("cumulative", None), ("window", "persistence")):
        lab = stats.trajectories(d, mode=mode, y_col=y, frame_interval=10.0,
                                 window=3).axes[0].get_xlabel()
        assert "frame" in lab and "min" not in lab, lab


# 6 -------------------------------------------------------------------------
def _mask_with_strangers():
    mask = np.zeros((2, 40, 40), np.uint32)
    mask[:, 5:10, 5:10] = 5          # the tracked cell, area 25
    mask[:, 20:30, 20:30] = 9        # blob with no table row
    mask[:, 32:38, 2:8] = 7          # another one
    return mask, pd.DataFrame([_row(5, f, 7, 7) for f in range(2)])


def test_06_mask_plots_only_use_table_rows():
    mask, d = _mask_with_strangers()
    s = analysis.compute_track_summary(d, mask)
    fig = stats.area_figure(s, d, mask, 1.0, None, 1)
    assert np.allclose(fig.axes[1].lines[0].get_ydata(), 25.0)
    fig = stats.nma_scatter(d, mask)
    assert len(fig.axes[0].collections[0].get_offsets()) == 2
    fig = stats.gradient_over_time(d, mask, value="area", group_by="time", n_time_bins=1)
    assert np.allclose(fig.axes[0].collections[0].get_offsets()[:, 1], 25.0)
    # a filtered-out row (e.g. border) leaves the mask plots too
    fig = stats.area_figure(s, d[d.frame == 0], mask, 1.0, None, 1)
    assert list(fig.axes[1].lines[0].get_xdata()) == [0]


# 7 -------------------------------------------------------------------------
def test_07_relabel_never_merges_a_stray_blob():
    from skimage.measure import label as cc
    plane = np.zeros((1, 20, 20), np.uint32)
    plane[0, 2:6, 2:6] = 1        # blob under the row of track 2
    plane[0, 12:16, 12:16] = 2    # blob with no row, original label 2
    new, n = analysis.relabel_mask_to_track_ids(pd.DataFrame([_row(2, 0, 3.5, 3.5)]), plane)
    assert cc(new[0] == 2).max() == 1 and new[0, 3, 3] == 2
    stray = int(new[0, 13, 13])
    assert stray not in (0, 1, 2) and config.is_normal_id(stray)


# 8 -------------------------------------------------------------------------
def test_08_one_phase_per_track_everywhere():
    rows = [_row(4, f, 0, f, fase="control") for f in range(2)]
    rows += [_row(4, f, 0, f, fase="treated") for f in range(2, 6)]
    rows += [_row(6, f, 5, f, fase="control") for f in range(6)]
    d = pd.DataFrame(rows)
    s = analysis.compute_track_summary(d, None)
    g = stats._compare_groups(s, d)
    tracks = s.track_id.to_numpy()
    assert s.set_index("track_id").loc[4, "fase"] == "treated"
    assert list(tracks[g["Treated"]]) == [4] and list(tracks[g["Control"]]) == [6]


# 9 -------------------------------------------------------------------------
def test_09_background_default_matches_docstring():
    import inspect
    from curator import fluorescence
    p = inspect.signature(fluorescence.measure_intensity).parameters
    assert p["background_mode"].default == "far_from_cells"


# 10 ------------------------------------------------------------------------
def test_10_window_area_slope_is_per_time_unit():
    from curator import exports
    d = pd.DataFrame([_row(3, f, 0, 0) for f in range(6)])
    mask = np.zeros((6, 30, 30), np.uint32)
    for f in range(6):
        mask[f, 0:2, 0:10 + f] = 3            # area grows 2 px per frame
    w = exports.windows_table(d, mask, window=3, frame_interval=2.0)
    assert np.allclose(w.area_slope.dropna(), 1.0)      # 2 px / 2 min
    assert "non-overlapping" not in exports.__doc__


# 11 ------------------------------------------------------------------------
def test_11_track_plots_follow_stats_rules():
    d = pd.DataFrame([_row(9, int(f), f, 0) for f in _GAP])
    fig = track_plots.track_series(d, "speed")
    assert np.nanmax(fig.axes[0].lines[0].get_ydata()) == pytest.approx(1.0)
    fig = track_plots.windowed_metric(d, "mean_speed", window=3)
    assert np.nanmax(fig.axes[0].lines[0].get_ydata()) == pytest.approx(1.0)
    one = _one_division()
    one["outcome"] = ""                               # mother not flagged
    assert track_plots._final_outcome_per_track(one) == stats._final_outcome_per_track(one)


# 12 ------------------------------------------------------------------------
def test_12_outcome_bars_keep_their_colour():
    from matplotlib.colors import to_hex
    s = pd.DataFrame({"final_outcome": ["Exit"] * 3 + ["Mitosis"]})
    fig, _ = stats.outcomes_figure(s)
    cols = {p.get_x(): to_hex(p.get_facecolor()) for p in fig.axes[0].patches}
    by_name = dict(zip(["Exit", "Mitosis"], [cols[k] for k in sorted(cols)]))
    assert by_name["Mitosis"].lower() == stats.TRAJ_OUTCOME_COLORS["Mitosis"].lower()


# 13 ------------------------------------------------------------------------
def test_13_final_outcome_is_first_non_empty_everywhere():
    rows = [_row(1, f, 0, 0) for f in range(30)]
    rows[0]["outcome"] = "Mitosis"                    # flag on the first row only
    d = pd.DataFrame(rows)
    d2 = pd.concat([d, pd.DataFrame([_row(t, f, 50 + t, 0, "Mitosis") for t in (2, 3, 4, 5)
                                     for f in range(8 + t)])])   # lives 9..12
    rep = analysis.detect_anomalies(d2, config.Thresholds(mitosis_life_mad_k=1.0))
    assert any("ID 1 " in m for m in rep.mitosis_anomalies)   # its lifetime was checked


def test_14_timeline_dialog_with_pandas_string_columns():
    """pandas 3 stores text as StringDtype by default; np.issubdtype cannot read
    it and "Cell [A] over time" crashed on any text column (cito_status, 0.13.6).
    astype("string") reproduces it on pandas 2 too."""
    from curator import app  # noqa: F401  (creates the QApplication, as the UI tests do)
    from curator.ui_panels import CellTimelineDialog
    df = pd.DataFrame({"track_id": [1, 1, 1], "frame": [0, 1, 2],
                       "nii": [3.1, 3.2, 3.0],
                       "area_px": pd.array([10, 11, None], dtype="Int64"),
                       "cito_status": pd.array(["a", None, "b"], dtype="string"),
                       "interpolated": [False, True, False]})
    dlg = CellTimelineDialog(None, 1, lambda t: df, lambda f: None)
    items = [dlg.col.itemText(i) for i in range(dlg.col.count())]
    assert items == ["nii", "area_px"]          # text and bool columns stay out
    assert dlg.col.currentText() == "nii"
    dlg.col.setCurrentText("area_px")           # draws a column holding pd.NA
    assert len(dlg.ax.lines) >= 2
    dlg.close()


def test_15_integer_positions_load_as_float(tmp_path):
    """A CSV with integer pos_x/pos_y loaded as int64, and pandas 3 refuses to
    write a centroid (12.5) into it: sync/refine crashed (0.13.6)."""
    from test_ui_smoke import _session
    from curator import data_io
    csv, mask_path, _ = _session(str(tmp_path))
    df = data_io.load_data(csv, mask_path, mask_path, None)[0]
    assert df["pos_x"].dtype == float and df["pos_y"].dtype == float
    df.loc[df.index[0], "pos_x"] = 12.5          # what sync_masks does
