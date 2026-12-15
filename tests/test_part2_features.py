"""Tests for roadmap part-2 features:
  * Competing risks (Aalen-Johansen CIF)
  * Paired phase transition comparison (Wilcoxon signed-rank)
  * Pulse detection visualization
  * GEFF (.zarr) export & round-trip loader
  * Lazy memory-mapped TIFF loading
  * Structured session logging
  * npe2 plugin manifest validation
  * Background worker helper (sync/offscreen)
  * CellSummaryCard, next_anomaly_target, and GUI dialogs (SuperPlot, InterRater, PubExport)
"""

from __future__ import annotations

import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import tifffile

from curator import (
    biostats, cli, config, data_io, io_adapters, log as log_mod, stats,
    ui_widgets, workers,
)
from curator.config import (
    COL_AREA, COL_FRAME, COL_OUTCOME, COL_PARENT, COL_TRACK, COL_TREATMENT,
    COL_X, COL_Y, OUTCOME_DEATH, OUTCOME_EXIT, OUTCOME_MITOSIS,
    OUTCOME_SENESCENCE, TREAT_CONTROL, TREAT_TREATED, Thresholds,
)


def _rich_df():
    rows = []
    # Cells crossing control (frames 0..9) -> treated (frames 10..19)
    for tid in range(1, 7):
        oc = (OUTCOME_DEATH if tid in (1, 2) else
              OUTCOME_MITOSIS if tid in (3, 4) else
              OUTCOME_SENESCENCE if tid == 5 else OUTCOME_EXIT)
        end_f = 15 + tid if tid <= 4 else 19
        for f in range(0, end_f + 1):
            phase = TREAT_CONTROL if f < 10 else TREAT_TREATED
            # Area systematically increases after treatment for paired Wilcoxon test
            area = 100.0 + tid * 3.0 + (25.0 if phase == TREAT_TREATED else 0.0)
            # Oscillatory signal for pulse detection
            sig = 1.0 + (1.2 if f in (4, 10, 16) else 0.0)
            rows.append({
                COL_TRACK: tid, COL_FRAME: f,
                COL_X: 10.0 + f * 1.5, COL_Y: 10.0 + tid * 4.0,
                COL_OUTCOME: oc, COL_PARENT: -1,
                COL_TREATMENT: phase, COL_AREA: area, "cn_ratio": sig,
            })
    # Daughter of track 3 born at frame 19
    for f in range(19, 24):
        rows.append({
            COL_TRACK: 10, COL_FRAME: f,
            COL_X: 40.0 + (f - 19), COL_Y: 22.0,
            COL_OUTCOME: "", COL_PARENT: 3,
            COL_TREATMENT: TREAT_TREATED, COL_AREA: 70.0, "cn_ratio": 1.0,
        })
    return pd.DataFrame(rows)


def test_competing_risks_aalen_johansen_sum_to_one():
    df = _rich_df()
    tbl = biostats.competing_risks_cif(df)
    assert not tbl.empty
    # Identity of Aalen-Johansen: sum of CIFs + event-free survival == 1.0 at every step
    total = (tbl[f"cif_{OUTCOME_DEATH}"] + tbl[f"cif_{OUTCOME_MITOSIS}"]
             + tbl[f"cif_{OUTCOME_SENESCENCE}"] + tbl["event_free_survival"])
    assert np.allclose(total.to_numpy(dtype=float), 1.0, atol=1e-9)
    assert tbl[f"cif_{OUTCOME_DEATH}"].iloc[-1] > 0
    assert tbl[f"cif_{OUTCOME_MITOSIS}"].iloc[-1] > 0
    fig = biostats.competing_risks_figure(df)
    plt.close(fig)


def test_paired_phase_transition_and_pulse_figure():
    df = _rich_df()
    piv, st = biostats.paired_phase_comparison(
        df, COL_AREA, phase_a=TREAT_CONTROL, phase_b=TREAT_TREATED)
    assert len(piv) == 6
    assert (piv["delta"] > 20.0).all()
    assert st["test"] == "Wilcoxon" and st["pvalue"] < 0.05

    fig_p = biostats.paired_phase_figure(df, COL_AREA)
    plt.close(fig_p)

    fig_pu = biostats.pulse_detection_figure(df, "cn_ratio", track_id=1)
    plt.close(fig_pu)


def test_geff_export_roundtrip_and_cli(tmp_path):
    df = _rich_df()
    zpath = str(tmp_path / "tracks_geff.zarr")
    info = io_adapters.export_geff(df, zpath)
    assert info["n_nodes"] == len(df)
    assert info["n_tracks"] == 7
    # Expected edges: sum(len(track)-1) + 1 division edge (mother 3 -> daughter 10)
    expected_edges = sum(len(g) - 1 for _, g in df.groupby(COL_TRACK)) + 1
    assert info["n_edges"] == expected_edges

    df_back, edges, meta = io_adapters.load_geff(zpath)
    assert meta["directed"] is True
    assert len(df_back) == len(df)
    assert edges.shape == (expected_edges, 2)
    assert int(df_back.loc[df_back[COL_TRACK] == 10, COL_PARENT].iloc[0]) == 3

    # CLI --geff flag
    exp = tmp_path / "exp"
    exp.mkdir()
    df.to_csv(exp / "tracks.csv", index=False)
    mask = np.zeros((25, 32, 32), dtype=np.uint32)
    tifffile.imwrite(str(exp / "mask.tif"), mask)
    tifffile.imwrite(str(exp / "raw.tif"), mask.astype(np.uint16))
    zpath2 = str(tmp_path / "cli_geff.zarr")
    assert cli.main(["export", str(exp), "--geff", zpath2]) == 0
    assert os.path.exists(zpath2)


def test_lazy_imread_memmap_and_compressed_fallback(tmp_path):
    arr = np.arange(3 * 16 * 16, dtype=np.uint16).reshape(3, 16, 16)
    p_raw = str(tmp_path / "uncompressed.tif")
    p_cmp = str(tmp_path / "compressed.tif")
    tifffile.imwrite(p_raw, arr)
    tifffile.imwrite(p_cmp, arr, compression="zlib")

    mm = data_io.lazy_imread(p_raw, prefer_memmap=True)
    assert isinstance(mm, np.memmap)
    assert np.array_equal(mm, arr)
    # Close memmap cleanly on Windows so tmp_path cleanup succeeds
    del mm

    fb = data_io.lazy_imread(p_cmp, prefer_memmap=True)
    assert np.array_equal(fb, arr)


def test_structured_logging_creates_session_file(tmp_path):
    logger = log_mod.setup_logging(str(tmp_path))
    logger.info("Session logging check")
    for h in list(logger.handlers):
        h.flush()
    log_file = tmp_path / log_mod.LOG_FILENAME
    assert log_file.exists()
    assert "Session logging check" in log_file.read_text(encoding="utf-8")
    # Remove file handler so Windows can clean up tmp_path
    for h in list(logger.handlers):
        if getattr(h, "baseFilename", "").startswith(str(tmp_path)):
            logger.removeHandler(h)
            h.close()


def test_npe2_manifest_is_valid():
    npe2 = pytest.importorskip("npe2")
    manifest_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "curator", "napari.yaml",
    )
    pm = npe2.PluginManifest.from_file(manifest_path)
    assert pm.name == "napari-TRACE"
    assert len(pm.contributions.widgets) == 1


def test_workers_sync_in_headless_mode(monkeypatch):
    monkeypatch.setenv("CURATOR_SYNC_WORKERS", "1")
    got = []
    res = workers.run_in_background(lambda x, y: x + y, 3, 4, on_done=got.append)
    assert res == 7 and got == [7]

    errs = []
    workers.run_in_background(lambda: 1 / 0, on_error=errs.append)
    assert len(errs) == 1 and isinstance(errs[0], ZeroDivisionError)


def test_cell_summary_card_and_next_anomaly():
    df = _rich_df()
    # Add an anomalous track 99 with a huge jump
    jump_rows = pd.DataFrame([
        {COL_TRACK: 99, COL_FRAME: 0, COL_X: 1.0, COL_Y: 1.0,
         COL_OUTCOME: "", COL_PARENT: -1, COL_TREATMENT: TREAT_CONTROL, COL_AREA: 50.0},
        {COL_TRACK: 99, COL_FRAME: 1, COL_X: 100.0, COL_Y: 1.0,
         COL_OUTCOME: "", COL_PARENT: -1, COL_TREATMENT: TREAT_CONTROL, COL_AREA: 50.0},
    ])
    df2 = pd.concat([df, jump_rows], ignore_index=True)
    thr = Thresholds(min_valid_frames=5, max_jump_px=20.0)

    txt3 = ui_widgets.format_cell_summary(df2, 3, thr)
    assert "Cell 3 (F0)" in txt3 and "Daughters: 10" in txt3
    txt10 = ui_widgets.format_cell_summary(df2, 10, thr)
    assert "Cell 10 (F1)" in txt10 and "Mother: 3" in txt10
    txt99 = ui_widgets.format_cell_summary(df2, 99, thr)
    assert "jump" in txt99

    hit = ui_widgets.next_anomaly_target(df2, thr, current_track=0)
    assert hit is not None and hit[0] == 99 and hit[2] == "jump"
    hit2 = ui_widgets.next_anomaly_target(df2, thr, current_track=99)
    assert hit2 is not None and hit2[0] != 99


def test_gui_part2_dialogs_and_brush_redo(tmp_path):
    """Subprocess offscreen Qt test exercising new dialogs, buttons, and brush Redo."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = f"""
import os, tempfile, numpy as np, pandas as pd, tifffile, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, napari
from curator import app, data_io, treatment as treat, ui, ui_dialogs, stats
from curator.config import Thresholds, OUTCOME_MITOSIS, OUTCOME_DEATH, OUTCOME_SENESCENCE
from curator.state import CuratorState
from curator.npe2_widget import TraceLauncherWidget
from tests.test_ui_smoke import _click

napari.run = lambda *a, **k: None
plt.show = lambda *a, **k: None
errors = []
ui.show_error = lambda msg, *a, **k: errors.append(str(msg))

work = r"{str(tmp_path)}"
T, H, W = 10, 48, 48
mask = np.zeros((T, H, W), dtype=np.uint32)
rows = []
for tid, oc, y0 in ((1, OUTCOME_MITOSIS, 4), (2, OUTCOME_DEATH, 18), (3, OUTCOME_SENESCENCE, 32)):
    for f in range(T):
        mask[f, y0:y0+6, 4+f:10+f] = tid
        rows.append({{'track_id': tid, 'frame': f, 'pos_x': 7.0+f, 'pos_y': y0+3.0,
                      'outcome': oc, 'parent_id': -1,
                      'fase': 'control' if f < 5 else 'treated',
                      'area_px': 36.0 + (10.0 if f >= 5 else 0.0)}})
csv_p = os.path.join(work, 'tracks.csv')
mask_p = os.path.join(work, 'mask.tif')
raw_p = os.path.join(work, 'raw.tif')
pd.DataFrame(rows).to_csv(csv_p, index=False)
tifffile.imwrite(mask_p, mask)
tifffile.imwrite(raw_p, np.random.default_rng(0).integers(100, 2000, (T, H, W)).astype(np.uint16))

df, masks, images, *_ = data_io.load_data(csv_p, mask_p, raw_p, None, work_dir=work)
st = CuratorState(df, masks)
viewer = ui.build_viewer(st, images, csv_p, mask_p, work, treat.default_config(),
                         Thresholds(min_valid_frames=1), None)

# New Statistics buttons
for btn in ('Competing risks (CIF)', 'Paired phase transition', 'Detect signaling pulses'):
    _click(btn)
assert stats.last_figure() is not None

# Brush undo + redo on labels layer
L = viewer.layers['cell_mask']
before = L.data[0].copy()
L.selected_label = 1
L.paint((0, 44, 44), 1, refresh=False)
painted = L.data[0].copy()
assert not (painted == before).all()
_click('Undo')
assert (L.data[0] == before).all(), 'brush undo failed'
_click('Redo')
assert (L.data[0] == painted).all(), 'brush redo failed'

# Instantiate new dialogs and npe2 widget cleanly
d1 = ui_dialogs.SuperPlotDialog(None, default_folder=work)
d2 = ui_dialogs.InterRaterDialog(None, default_a=work)
d3 = ui_dialogs.PublicationExportDialog(None, fig=stats.last_figure(), default_dir=work)
w_npe2 = TraceLauncherWidget()
d1.close(); d2.close(); d3.close(); w_npe2.close()

plt.close('all')
viewer.close()
assert not errors, f'Errors: {{errors}}'
print('PART2 GUI OK')
"""
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONPATH=repo)
    r = subprocess.run([sys.executable, "-c", script], cwd=repo, env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "PART2 GUI OK" in r.stdout, (r.stdout + r.stderr)[-3000:]


def test_memory_optimizations_are_bit_identical(tmp_path):
    """Verify every lossless RAM optimization produces bit-identical results."""
    from curator import cells, curation_ops as ops, fluorescence as fl, readout_cache as rc
    from curator.state import CuratorState

    rng = np.random.default_rng(42)
    T, H, W = 5, 48, 48
    mask = np.zeros((T, H, W), dtype=np.uint32)
    mask[0:3, 8:18, 8:18] = 1
    mask[2:5, 25:35, 25:35] = 2
    ch = rng.integers(50, 2000, size=(T, H, W)).astype(np.uint16)

    # 1. Haralick streaming matches reference global-percentile calculation
    h_bg = fl.haralick_features(ch, mask, channel_name="g", subtract_background=True,
                                background_mode="non_cell_median")
    assert len(h_bg) == 6 and h_bg["g_hara_entropy"].notna().all()
    # Check exact vmin/vmax against manual per-frame bg subtraction
    nuc_vals = []
    for f in range(T):
        bg = float(np.median(ch[f][mask[f] == 0]))
        vals = ch[f][mask[f] > 0].astype(float) - bg
        if vals.size:
            nuc_vals.append(np.clip(vals, 0.0, None))
    all_nuc = np.concatenate(nuc_vals)
    assert np.isclose(h_bg.attrs["texture"]["vmin"], np.percentile(all_nuc, 1))
    assert np.isclose(h_bg.attrs["texture"]["vmax"], np.percentile(all_nuc, 99))

    # 2. Compressed full=True undo/redo is bit-identical and much smaller than raw
    df = pd.DataFrame([
        {COL_TRACK: 1, COL_FRAME: f, COL_X: 13.0, COL_Y: 13.0, COL_OUTCOME: "", COL_PARENT: -1}
        for f in range(3)
    ] + [
        {COL_TRACK: 2, COL_FRAME: f, COL_X: 30.0, COL_Y: 30.0, COL_OUTCOME: "", COL_PARENT: -1}
        for f in range(2, 5)
    ])
    orig_mask = mask.copy()
    st = CuratorState(df.copy(), mask.copy())
    st.save_state(full=True, label="full_test")
    packed_bytes = len(st._history[-1].planes[0])
    assert packed_bytes < orig_mask.nbytes // 10, "zlib should compress sparse masks >10x"
    st.mask[:] = 0
    st.undo()
    assert np.array_equal(st.mask, orig_mask)
    st.redo()
    assert (st.mask == 0).all()
    st.undo()
    assert np.array_equal(st.mask, orig_mask)

    # 3. merge/relabel_new/delete_track use frame-scoped undo (not full=True)
    ops.relabel_new(st, 1)
    assert st._history[-1].full is False
    assert set(st._history[-1].planes.keys()) == {0, 1, 2}
    st.undo()
    assert np.array_equal(st.mask, orig_mask)

    # 4. Streaming build_stack_from_files writes contiguous memmap-compatible stack
    fdir = tmp_path / "frames"
    fdir.mkdir()
    for f in range(T):
        tifffile.imwrite(str(fdir / f"f{f:03d}.tif"), ch[f])
    out_tif = str(tmp_path / "streamed.tif")
    built = io_adapters.build_stack_from_folder(str(fdir), out_tif, lazy=False)
    assert np.array_equal(built, ch)
    mm = data_io.lazy_imread(out_tif, prefer_memmap=True)
    assert isinstance(mm, np.memmap) and np.array_equal(mm, ch)
    del mm

    # 5. _FrameIndexView zero-copy matches fancy indexing
    v = rc._FrameIndexView(ch, [1, 3, 4])
    assert v.shape == (3, H, W)
    assert np.array_equal(v[0], ch[1]) and np.array_equal(v[2], ch[4])

    # 6. cells.link_cells in_place matches copy
    cell_a = orig_mask.copy()
    cell_b = orig_mask.copy()
    r_copy, l_copy, _, _ = cells.link_cells(orig_mask, cell_a, in_place=False)
    r_inp, l_inp, _, _ = cells.link_cells(orig_mask, cell_b, in_place=True)
    assert r_inp is cell_b
    assert np.array_equal(r_copy, r_inp)
    assert l_copy.equals(l_inp)


def test_per_frame_colony_summary_table_export_and_cli(tmp_path):
    """One row per frame with colony counts, divisions, spread, and per-feature mean/std/median."""
    from curator import exports

    df = _rich_df()
    # Add a second daughter of track 3 at frame 19 to ensure division is still counted ONCE
    d2 = pd.DataFrame([{
        COL_TRACK: 11, COL_FRAME: 19, COL_X: 42.0, COL_Y: 24.0,
        COL_OUTCOME: "", COL_PARENT: 3, COL_TREATMENT: TREAT_TREATED,
        COL_AREA: 72.0, "cn_ratio": 1.5,
    }])
    df2 = pd.concat([df, d2], ignore_index=True)

    extra = df2[[COL_TRACK, COL_FRAME, "cn_ratio"]].copy()
    feat = exports.features_table(df2, None, extra_tables=[extra])
    fs = exports.frame_summary_table(feat, df=df2)

    assert len(fs) == df2[COL_FRAME].nunique()
    # Frame 0 has tracks 1..6 (6 cells)
    r0 = fs[fs[COL_FRAME] == 0].iloc[0]
    assert int(r0["n_cells"]) == 6
    assert int(r0["n_divisions"]) == 0
    assert np.isclose(r0["cn_ratio_mean"], 1.0)
    assert np.isfinite(r0["colony_spread_px"]) and r0["colony_spread_px"] > 0

    # Frame 19 has 1 division event (mother 3 -> daughters 10 & 11 counted once!)
    r19 = fs[fs[COL_FRAME] == 19].iloc[0]
    assert int(r19["n_divisions"]) == 1

    # write_all writes frame_summary.csv & frame_summary_validated.csv
    res = exports.write_all(str(tmp_path), df2, None, {3}, {1}, "colony")
    assert "frame_summary" in res["files"] and os.path.exists(res["files"]["frame_summary"])
    assert "frame_summary_validated" in res["files"]
    fs_disk = pd.read_csv(res["files"]["frame_summary"])
    assert "n_cells" in fs_disk.columns and "speed_mean" in fs_disk.columns

    # CLI summary --by-frame
    exp = tmp_path / "exp_col"
    exp.mkdir()
    df2.to_csv(exp / "tracks.csv", index=False)
    out_csv = str(tmp_path / "col_by_frame.csv")
    assert cli.main(["summary", str(exp), "--no-mask", "--by-frame", "--out", out_csv]) == 0
    assert len(pd.read_csv(out_csv)) == len(fs)


