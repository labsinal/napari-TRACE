"""Comprehensive tests for roadmap features AND opening previously curated folders.

Covers:
  1. Fluorescence bbox-crop exactness (regular ring, ellipse, neighbor_gap,
     whole-cell mask, Haralick, LBP) + quarantined IDs safety.
  2. Export morphometry deduplication and per-frame morphometry cache.
  3. Gap-aware thresholds, jump detection, and triage mobility.
  4. Biostats: inferential tests, Kaplan-Meier + log-rank, IMT, generations,
     sister-cell correlation, event-aligned trajectories, pulse detection,
     explicit nuclear foci counting, and publication vector figure saving.
  5. CuratorState Redo stack and crash-recovery autosave.
  6. Multi-experiment aggregator & SuperPlots.
  7. Inter-rater agreement (Cohen's kappa, division F1, lineage concordance).
  8. CTC export round-trip and headless CLI subcommands (without Qt).
  9. Reopening folders curated by EVERY previous era (pre-0.10 legacy sibling
     _curated, 0.10-0.11 in-place with treatment/Death-Senescence/Portuguese,
     and 0.12-0.13.8 in-place with whole-cell mask, channels, .frames.txt, and
     cached readouts).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import tifffile

from curator import (
    aggregator, analysis, autosave, biostats, cli, config, curation_ops as ops,
    data_io, exports, fluorescence as fl, inter_rater, io_adapters,
    readout_cache as rc, review as review_mod, stats, triage as triage_mod,
    validated as validated_mod,
)
from curator.config import (
    COL_AREA, COL_BORDER, COL_FRAME, COL_OUTCOME, COL_PARENT, COL_TRACK,
    COL_TREATMENT, COL_X, COL_Y, OUTCOME_DEATH, OUTCOME_DEATH_OR_SENESCENCE,
    OUTCOME_EXIT, OUTCOME_MITOSIS, OUTCOME_SENESCENCE, QUARANTINE_START,
    TREAT_CONTROL, TREAT_TREATED, Thresholds,
)
from curator.state import CuratorState


# ---------------------------------------------------------------------------
# 1. Fluorescence bbox-crop exactness & quarantine safety
# ---------------------------------------------------------------------------
def test_fluorescence_bbox_crop_matches_full_frame_and_handles_quarantine():
    rng = np.random.default_rng(7)
    T, H, W = 3, 64, 64
    mask = np.zeros((T, H, W), dtype=np.uint32)
    cell_mask = np.zeros((T, H, W), dtype=np.uint32)
    for f in range(T):
        mask[f, 10:18, 10:18] = 1
        mask[f, 10:18, 22:30] = 2       # close neighbour
        mask[f, 45:55, 45:55] = 3
        cell_mask[f, 6:22, 6:21] = 1
        cell_mask[f, 6:22, 21:35] = 2
        cell_mask[f, 40:60, 40:60] = 3
    ch = rng.integers(50, 500, size=(T, H, W)).astype(np.float64)

    # Regular ring with neighbor_gap > 0 and cell_mask
    df = fl.measure_intensity(ch, mask, channel_name="g", dilation=3, gap=1,
                              neighbor_gap=2, subtract_background=False,
                              use_ellipse=False, cell_mask=cell_mask)
    assert len(df) == T * 3
    # Compare frame 0 cell 1 directly against full-frame compartment_masks
    m_full = fl.compartment_masks(mask[0], 1, dilation=3, gap=1, neighbor_gap=2)
    row = df[(df["frame"] == 0) & (df["track_id"] == 1)].iloc[0]
    assert np.isclose(row["g_nuc_median"], np.median(ch[0][m_full["nuc"]]))
    assert np.isclose(row["g_ring_median"], np.median(ch[0][m_full["ring"]]))
    assert row["g_ring_px"] == float(m_full["ring"].sum())
    cyto_full = (cell_mask[0] == 1) & (mask[0] == 0)
    assert np.isclose(row["g_cytocell_median"], np.median(ch[0][cyto_full]))

    # Ellipse ring exact match against full-frame compartment_masks_ellipse
    df_el = fl.measure_intensity(ch, mask, channel_name="g", dilation=3, gap=1,
                                 neighbor_gap=1, subtract_background=False,
                                 use_ellipse=True)
    m_el = fl.compartment_masks_ellipse(mask[0], 2, dilation=3, gap=1, neighbor_gap=1)
    row_el = df_el[(df_el["frame"] == 0) & (df_el["track_id"] == 2)].iloc[0]
    assert np.isclose(row_el["g_ring_median"], np.median(ch[0][m_el["ring"]]))
    assert row_el["g_ring_px"] == float(m_el["ring"].sum())

    # Haralick & LBP
    hara = fl.haralick_features(ch, mask, channel_name="g")
    lbp = fl.lbp_features(ch, mask, channel_name="g")
    assert len(hara) == T * 3 and hara["g_hara_entropy"].notna().all()
    assert len(lbp) == T * 3 and lbp["g_lbp_entropy"].notna().all()

    # Quarantined ID (>= 1e9) must not cause huge allocation in label_bboxes
    mask[0, 2:5, 2:5] = QUARANTINE_START + 42
    boxes = fl.label_bboxes(mask[0])
    assert QUARANTINE_START + 42 in boxes and boxes[QUARANTINE_START + 42] == (2, 5, 2, 5)


# ---------------------------------------------------------------------------
# 2. Morphometry deduplication & per-frame cache
# ---------------------------------------------------------------------------
def test_write_all_runs_morphometry_once_and_caches_frames(tmp_path, monkeypatch):
    T, H, W = 4, 40, 40
    mask = np.zeros((T, H, W), dtype=np.uint32)
    rows = []
    for f in range(T):
        mask[f, 10:18, 10:18] = 1
        rows.append({COL_TRACK: 1, COL_FRAME: f, COL_X: 14.0, COL_Y: 14.0,
                     COL_OUTCOME: "", COL_PARENT: -1, COL_TREATMENT: TREAT_CONTROL})
    df = pd.DataFrame(rows)

    calls = []
    orig = analysis.nuclear_morphometry

    def spy(m):
        calls.append(m.shape[0])
        return orig(m)

    monkeypatch.setattr(analysis, "nuclear_morphometry", spy)

    # Without cache: nuclear_morphometry must run ONCE (not 3x)
    exports.write_all(str(tmp_path), df, mask, set(), set(), "exp", cache=False)
    assert calls == [T], f"expected 1 call of {T} frames, got {calls}"

    # With cache: 1st run computes all T frames; 2nd run computes 0; edit 1 frame -> 1
    calls.clear()
    exports.write_all(str(tmp_path), df, mask, set(), set(), "exp_c", cache=True)
    assert calls == [T]
    calls.clear()
    exports.write_all(str(tmp_path), df, mask, set(), set(), "exp_c", cache=True)
    assert calls == []
    mask[2, 10:20, 10:20] = 1
    calls.clear()
    exports.write_all(str(tmp_path), df, mask, set(), set(), "exp_c", cache=True)
    assert calls == [1]


# ---------------------------------------------------------------------------
# 3. Gap-aware thresholds, jump detection, and triage mobility
# ---------------------------------------------------------------------------
def test_gap_aware_thresholds_jumps_and_triage():
    # Track 1 moves smoothly at 2 px/frame across frames 0..30, with a 10-frame hole
    # between frame 10 and frame 20 (displacement across hole = 20 px, still 2 px/frame).
    rows = []
    for tid in range(1, 7):
        for f in range(30):
            if tid == 1 and 11 <= f <= 19:
                continue
            rows.append({
                COL_TRACK: tid, COL_FRAME: f,
                COL_X: 10.0 + 2.0 * f, COL_Y: 10.0 + tid * 5.0,
                COL_OUTCOME: "", COL_PARENT: -1, COL_AREA: 100.0,
            })
    df = pd.DataFrame(rows)
    thr = config.thresholds_from_dataset(df)
    # Consecutive steps are all 2.0 px, so 99.5th pct * 1.5 == 3.0 px (not inflated by the 20 px gap)
    assert np.isclose(thr.max_jump_px, 3.0)

    # Track 1's 20 px step across 10 frames is 2 px/frame <= 3 px/frame -> NOT a jump (only a gap!)
    rep = analysis.detect_anomalies(df, thr)
    assert 1 in rep.gaps
    assert 1 not in rep.jumps

    # Triage mobility per frame must match the other tracks (2.0 px/frame, not inflated!)
    m = triage_mod._per_track_metrics(df.sort_values([COL_TRACK, COL_FRAME]))
    assert np.isclose(m["mobility"].loc[1], 2.0)


# ---------------------------------------------------------------------------
# 4. Biostats (tests, survival, IMT, generations, sisters, event-aligned, pulses, foci)
# ---------------------------------------------------------------------------
def _lineage_df():
    """Synthetic movie with 2 phases, 2 generations, sister pairs, and outcomes."""
    rows = []
    # Root 1 (F0, control) divides at frame 10 -> daughters 2, 3 (F1)
    for f in range(0, 11):
        rows.append({COL_TRACK: 1, COL_FRAME: f, COL_X: float(f), COL_Y: 10.0,
                     COL_OUTCOME: OUTCOME_MITOSIS, COL_PARENT: -1,
                     COL_TREATMENT: TREAT_CONTROL, COL_AREA: 100.0 + f})
    # Daughter 2 (F1, control): born frame 11, divides at frame 20 -> IMT = 10 frames
    for f in range(11, 21):
        rows.append({COL_TRACK: 2, COL_FRAME: f, COL_X: float(f), COL_Y: 20.0,
                     COL_OUTCOME: OUTCOME_MITOSIS, COL_PARENT: 1,
                     COL_TREATMENT: TREAT_CONTROL, COL_AREA: 80.0 + (f - 11)})
    # Daughter 3 (F1, control): born frame 11, divides at frame 22 -> IMT = 12 frames
    for f in range(11, 23):
        rows.append({COL_TRACK: 3, COL_FRAME: f, COL_X: float(f), COL_Y: 30.0,
                     COL_OUTCOME: OUTCOME_MITOSIS, COL_PARENT: 1,
                     COL_TREATMENT: TREAT_CONTROL, COL_AREA: 82.0 + (f - 11)})
    # Granddaughters 4, 5 (F2, treated) born at frame 21; both die
    for tid, end_f in ((4, 28), (5, 30)):
        for f in range(21, end_f + 1):
            rows.append({COL_TRACK: tid, COL_FRAME: f, COL_X: float(f), COL_Y: 40.0 + tid,
                         COL_OUTCOME: OUTCOME_DEATH, COL_PARENT: 2,
                         COL_TREATMENT: TREAT_TREATED, COL_AREA: 90.0 - 2 * (f - 21)})
    # Extra control and treated tracks for survival & group tests
    for tid, tr, oc, end_f in (
        (6, TREAT_CONTROL, OUTCOME_EXIT, 25),
        (7, TREAT_CONTROL, "", 30),
        (8, TREAT_TREATED, OUTCOME_DEATH, 14),
        (9, TREAT_TREATED, OUTCOME_DEATH, 16),
        (10, TREAT_TREATED, OUTCOME_SENESCENCE, 30),
    ):
        for f in range(0, end_f + 1):
            rows.append({COL_TRACK: tid, COL_FRAME: f, COL_X: float(f), COL_Y: 50.0 + tid,
                         COL_OUTCOME: oc, COL_PARENT: -1,
                         COL_TREATMENT: tr, COL_AREA: 95.0})
    return pd.DataFrame(rows)


def test_biostats_inferential_survival_genealogy_and_events(tmp_path):
    # Inferential stats
    a = np.array([1.0, 2.0, 3.0, 2.5, 1.8])
    b = np.array([10.0, 12.0, 11.5, 13.0, 10.5])
    c = np.array([5.0, 6.0, 5.5, 6.2, 5.8])
    assert biostats.cliffs_delta(b, a) == 1.0
    r2 = biostats.compare_groups({"a": a, "b": b})
    assert r2["test"] == "Mann-Whitney U" and r2["pvalue"] < 0.02
    r3 = biostats.compare_groups({"a": a, "b": b, "c": c})
    assert r3["test"] == "Kruskal-Wallis" and r3["pvalue"] < 0.01
    assert len(r3["pairwise"]) == 3
    assert all("pvalue_adj" in p for p in r3["pairwise"])

    df = _lineage_df()

    # Survival analysis (right-censored)
    st = biostats.survival_table(df, event_outcomes=(OUTCOME_DEATH,))
    assert int(st["event"].sum()) == 4               # tracks 4, 5, 8, 9
    assert st.loc[st[COL_TRACK] == 6, "event"].iloc[0] == 0  # Exit is censored
    km = biostats.kaplan_meier(st["duration"], st["event"])
    assert km["survival"].iloc[0] == 1.0 and (km["survival"].diff().dropna() <= 1e-12).all()
    lr = biostats.logrank_test(
        st.loc[st["group"] == TREAT_CONTROL, "duration"],
        st.loc[st["group"] == TREAT_CONTROL, "event"],
        st.loc[st["group"] == TREAT_TREATED, "duration"],
        st.loc[st["group"] == TREAT_TREATED, "event"],
    )
    assert np.isfinite(lr["pvalue"]) and lr["pvalue"] < 0.05
    fig_km = biostats.kaplan_meier_figure(df)
    svg_path = str(tmp_path / "km.svg")
    stats.save_publication_figure(fig_km, svg_path)
    assert os.path.exists(svg_path) and os.path.getsize(svg_path) > 500
    plt.close(fig_km)

    # IMT, generations & sister pairs
    imt = biostats.inter_mitotic_times(df)
    assert set(imt[COL_TRACK]) == {2, 3}
    assert sorted(imt["imt"].tolist()) == [10.0, 12.0]
    gt = biostats.generation_table(df)
    assert int(gt.loc[gt[COL_TRACK] == 1, "generation"].iloc[0]) == 0
    assert int(gt.loc[gt[COL_TRACK] == 2, "generation"].iloc[0]) == 1
    assert int(gt.loc[gt[COL_TRACK] == 4, "generation"].iloc[0]) == 2
    sp = biostats.sister_pairs(df)
    assert len(sp) == 2                              # (2, 3) and (4, 5)
    assert sp["same_outcome"].all()

    fig_imt = biostats.imt_and_generation_figure(df)
    fig_sis = biostats.sister_correlation_figure(df)
    plt.close(fig_imt)
    plt.close(fig_sis)

    # Event-aligned trajectory
    al = biostats.align_to_event(df, COL_AREA, event="mitosis")
    assert not al.empty and (al["rel_frame"] <= 0).all()
    assert (al.groupby(COL_TRACK)["rel_frame"].max() == 0).all()
    fig_ev = biostats.event_aligned_figure(df, COL_AREA, event="mitosis")
    plt.close(fig_ev)


def test_pulse_detection_and_nuclear_foci_counting():
    # Synthetic oscillating signal with 3 clear peaks on track 1
    t = np.arange(40)
    sig = 1.0 + np.exp(-((t - 8) ** 2) / 2.0) + 1.2 * np.exp(-((t - 20) ** 2) / 2.0) + 0.9 * np.exp(-((t - 32) ** 2) / 2.0)
    df = pd.DataFrame({COL_TRACK: 1, COL_FRAME: t, "cn_ratio": sig})
    peaks, summ = biostats.detect_pulses(df, "cn_ratio", prominence=0.4, min_distance=4)
    assert len(peaks) == 3
    assert int(summ["n_pulses"].iloc[0]) == 3

    # Synthetic nucleus with 3 bright Gaussian foci
    mask = np.zeros((1, 80, 80), dtype=np.uint32)
    mask[0, 15:65, 15:65] = 1
    yy, xx = np.indices((80, 80), dtype=float)
    img = np.full((1, 80, 80), 100.0, dtype=float)
    img[0][mask[0] == 1] = 200.0
    for fy, fx in ((28.0, 28.0), (40.0, 48.0), (52.0, 32.0)):
        img[0] += 800.0 * np.exp(-((yy - fy) ** 2 + (xx - fx) ** 2) / (2 * 1.6 ** 2))
    foci = biostats.count_nuclear_foci(img, mask, channel_name="53bp1")
    assert len(foci) == 1
    assert int(foci["53bp1_foci_count"].iloc[0]) == 3


# ---------------------------------------------------------------------------
# 5. Redo stack & Crash-recovery autosave
# ---------------------------------------------------------------------------
def test_state_redo_delta_and_full():
    df = pd.DataFrame({COL_TRACK: [1, 1], COL_FRAME: [0, 1],
                       COL_X: [5.0, 6.0], COL_Y: [5.0, 6.0], COL_OUTCOME: ["", ""]})
    mask = np.zeros((2, 10, 10), dtype=np.uint32)
    mask[0, 2:4, 2:4] = 1
    mask[1, 2:4, 2:4] = 1
    st = CuratorState(df, mask)

    # Delta op: flag outcome
    ops.apply_flag(st, 1, OUTCOME_DEATH)
    assert st.can_undo() and not st.can_redo()
    assert st.undo() == f"flag {OUTCOME_DEATH}"
    assert (st.df[COL_OUTCOME] == "").all() and st.can_redo()
    assert st.redo() == f"flag {OUTCOME_DEATH}"
    assert (st.df[COL_OUTCOME] == OUTCOME_DEATH).all()

    # Full op: relabel
    ops.relabel_new(st, 1)
    new_id = int(st.df[COL_TRACK].iloc[0])
    assert new_id != 1 and not st.can_redo()
    st.undo()
    assert int(st.df[COL_TRACK].iloc[0]) == 1 and int(st.mask[0, 2, 2]) == 1
    st.redo()
    assert int(st.df[COL_TRACK].iloc[0]) == new_id and int(st.mask[0, 2, 2]) == new_id

    # New action clears redo
    st.undo()
    assert st.can_redo()
    ops.apply_flag(st, 1, OUTCOME_EXIT)
    assert not st.can_redo()


def test_autosave_recovery_lifecycle(tmp_path):
    cur_csv = str(tmp_path / "tracks_curated.csv")
    df_saved = pd.DataFrame({COL_TRACK: [1], COL_FRAME: [0], COL_X: [1.0], COL_Y: [1.0]})
    df_saved.to_csv(cur_csv, index=False)
    assert autosave.recovery_info(str(tmp_path), curated_csv=cur_csv) is None

    time.sleep(0.05)
    df_unsaved = pd.DataFrame({COL_TRACK: [1, 2], COL_FRAME: [0, 0],
                               COL_X: [1.0, 5.0], COL_Y: [1.0, 5.0]})
    autosave.write_autosave(str(tmp_path), df_unsaved, cur_csv)
    info = autosave.recovery_info(str(tmp_path), curated_csv=cur_csv)
    assert info is not None and info["rows"] == 2
    rec = autosave.load_autosave(str(tmp_path))
    assert len(rec) == 2

    autosave.clear_autosave(str(tmp_path))
    assert autosave.recovery_info(str(tmp_path), curated_csv=cur_csv) is None


# ---------------------------------------------------------------------------
# 6. Multi-experiment Aggregator & SuperPlots
# ---------------------------------------------------------------------------
def test_aggregator_pool_and_superplot(tmp_path):
    rng = np.random.default_rng(123)
    folders, conds = [], []
    for cond, base in (("Control", 10.0), ("TMZ", 22.0)):
        for rep in range(3):
            d = tmp_path / f"{cond}_rep{rep}"
            (d / "exports").mkdir(parents=True)
            vals = rng.normal(base + rep * 0.5, 2.0, size=15)
            pd.DataFrame({
                "track_id": np.arange(1, 16),
                "lifetime": vals,
                "mean_speed": rng.uniform(0.5, 3.0, size=15),
            }).to_csv(d / "exports" / "tracks_summary.csv", index=False)
            folders.append(str(d))
            conds.append(cond)

    pooled = aggregator.pool_experiments(folders, conditions=conds, kind="summary")
    assert len(pooled) == 90
    assert pooled["replicate_id"].nunique() == 6
    reps = aggregator.replicate_summary(pooled, "lifetime")
    assert len(reps) == 6
    fig = aggregator.superplot_figure(pooled, "lifetime")
    out_png = str(tmp_path / "superplot.png")
    stats.save_publication_figure(fig, out_png, dpi=150)
    assert os.path.exists(out_png) and os.path.getsize(out_png) > 1000
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Inter-rater agreement
# ---------------------------------------------------------------------------
def test_inter_rater_agreement():
    df_a = _lineage_df()
    # Perfect self-agreement
    same = inter_rater.compare_curations(df_a, df_a)
    assert np.isclose(same["outcome_kappa"], 1.0)
    assert np.isclose(same["division_f1"], 1.0)
    assert np.isclose(same["parent_concordance"], 1.0)
    assert len(same["disagreements"]) == 0

    # Perturb 1 outcome and 1 parent link
    df_b = df_a.copy()
    df_b.loc[df_b[COL_TRACK] == 8, COL_OUTCOME] = OUTCOME_SENESCENCE
    df_b.loc[df_b[COL_TRACK] == 5, COL_PARENT] = -1
    diff = inter_rater.compare_curations(df_a, df_b)
    assert 0.5 < diff["outcome_kappa"] < 1.0
    assert diff["parent_concordance"] < 1.0
    assert len(diff["disagreements"]) == 2
    rep_txt = inter_rater.format_report(diff)
    assert "Cohen's kappa" in rep_txt and "F1=" in rep_txt


# ---------------------------------------------------------------------------
# 8. CTC export round-trip & Headless CLI (no Qt)
# ---------------------------------------------------------------------------
def test_ctc_export_roundtrip_and_headless_cli(tmp_path):
    exp_dir = tmp_path / "exp_cli"
    exp_dir.mkdir()
    df = _lineage_df()
    T = int(df[COL_FRAME].max()) + 1
    mask = np.zeros((T, 64, 64), dtype=np.uint32)
    for row in df.itertuples():
        y, x = int(min(60, max(2, row.pos_y))), int(min(60, max(2, row.pos_x)))
        mask[int(row.frame), y - 2:y + 3, x - 2:x + 3] = int(row.track_id)
    mask[0, 0:2, 0:2] = QUARANTINE_START + 5
    df.to_csv(exp_dir / "tracks.csv", index=False)
    tifffile.imwrite(str(exp_dir / "mask.tif"), mask)
    tifffile.imwrite(str(exp_dir / "raw.tif"), (mask > 0).astype(np.uint16) * 100)

    # CTC export roundtrip
    ctc_dir = tmp_path / "ctc_out"
    res_ctc = io_adapters.export_ctc(df, str(ctc_dir), mask=mask)
    assert res_ctc["n_tracks"] == 10 and res_ctc["n_masks"] == T
    reloaded_ctc = io_adapters.adapt_ctc(res_ctc["res_track"])
    assert set(reloaded_ctc[COL_TRACK].unique()) == set(range(1, 11))
    assert int(reloaded_ctc.loc[reloaded_ctc[COL_TRACK] == 2, COL_PARENT].iloc[0]) == 1
    # Quarantined pixels must be zeroed in CTC masks
    m0 = tifffile.imread(str(ctc_dir / "mask000.tif"))
    assert int(m0[0, 0]) == 0

    # Headless CLI subcommands
    assert cli.main(["export", str(exp_dir), "--ctc", str(tmp_path / "ctc2")]) == 0
    assert (exp_dir / "exports" / "tracks_summary.csv").exists()
    triage_csv = str(tmp_path / "triage.csv")
    assert cli.main(["triage", str(exp_dir), "--out", triage_csv]) == 0
    assert os.path.exists(triage_csv)
    summ_csv = str(tmp_path / "summ.csv")
    assert cli.main(["summary", str(exp_dir), "--out", summ_csv]) == 0
    assert os.path.exists(summ_csv)
    cmp_json = str(tmp_path / "cmp.json")
    assert cli.main(["compare", str(exp_dir), str(exp_dir), "--out", cmp_json]) == 0
    assert json.loads(open(cmp_json).read())["outcome_kappa"] == pytest.approx(1.0)
    agg_png = str(tmp_path / "agg.png")
    assert cli.main(["aggregate", str(exp_dir), str(exp_dir),
                     "--condition", "A", "--condition", "B",
                     "--metric", "lifetime", "--plot", agg_png]) == 0
    assert os.path.exists(agg_png)

    # Verify CLI runs in a fresh Python subprocess WITHOUT importing Qt!
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.argv = ['napari-trace', 'triage', r'" + str(exp_dir) + "']; "
         "import curator.app as a; assert 'qtpy' not in sys.modules; "
         "from curator import cli; raise SystemExit(cli.main(sys.argv[1:]))"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


# ---------------------------------------------------------------------------
# 9. BACKWARD COMPATIBILITY: Opening folders curated by previous versions
# ---------------------------------------------------------------------------
def _make_stack(T=6, H=32, W=32, ids=(1, 2)):
    mask = np.zeros((T, H, W), dtype=np.uint32)
    for f in range(T):
        for k, tid in enumerate(ids):
            y0 = 4 + k * 12
            mask[f, y0:y0 + 6, 4 + f:10 + f] = tid
    img = (mask > 0).astype(np.uint16) * 500 + 50
    return mask, img


def test_reopen_era1_pre_010_legacy_curated_sibling_folder(tmp_path):
    """Pre-0.10 layout: sibling <exp>_curated/ with Portuguese outcomes & 'treatment'."""
    src = tmp_path / "exp_old"
    src.mkdir()
    cur = tmp_path / "exp_old_curated"
    cur.mkdir()

    mask, img = _make_stack()
    # Old schema: Desfecho (Portuguese!), Parent_ID, treatment (not fase)
    rows = []
    for f in range(6):
        rows.append({"track_id": 1, "frame": f, "pos_x": 7.0 + f, "pos_y": 7.0,
                     "Desfecho": "Início" if f == 0 else "Mitose",
                     "Parent_ID": -1, "treatment": "control"})
        rows.append({"track_id": 2, "frame": f, "pos_x": 7.0 + f, "pos_y": 19.0,
                     "Desfecho": "Saída", "Parent_ID": 1, "treatment": "treated"})
    pd.DataFrame(rows).to_csv(cur / "tracks.csv", index=False)
    tifffile.imwrite(str(cur / "mask.tif"), mask)
    tifffile.imwrite(str(cur / "raw.tif"), img)
    (cur / "curator_meta.json").write_text(json.dumps({
        "source_folder": str(src), "version": 6,
    }))
    (cur / "lineage_review.json").write_text(json.dumps({"reviewed": {"1": "2025-05-01T10:00:00"}}))
    (cur / "cell_validation.json").write_text(json.dumps({"validated": {"2": "2025-05-01T10:05:00"}}))

    # setup_working_directory MUST reuse the legacy sibling folder
    work_dir, is_first = data_io.setup_working_directory(str(src))
    assert os.path.abspath(work_dir) == os.path.abspath(str(cur)) and not is_first

    csv_p, mask_p, img_p, mf, imf = io_adapters.resolve_paths(work_dir)
    df, masks, images, *_ = data_io.load_data(csv_p, mask_p, img_p, None, work_dir=work_dir)
    assert COL_TREATMENT in df.columns and "treatment" not in df.columns
    assert set(df.loc[df[COL_TRACK] == 1, COL_OUTCOME].unique()) >= {OUTCOME_MITOSIS}
    assert set(df.loc[df[COL_TRACK] == 2, COL_OUTCOME].unique()) == {OUTCOME_EXIT}
    assert autosave.recovery_info(work_dir, curated_csv=csv_p) is None

    # Headless CLI export also finds and exports the legacy sibling folder
    assert cli.main(["export", str(src)]) == 0
    assert (cur / "exports" / "tracks_summary.csv").exists()
    assert (cur / "exports" / "tracks_summary_validated.csv").exists()


def test_reopen_era2_010_011_inplace_death_senescence_and_resequenced_ids(tmp_path):
    """0.10-0.11 in-place folder with Death/Senescence, 7-digit IDs, and quarantine."""
    work = tmp_path / "exp_v011"
    work.mkdir()
    mask, img = _make_stack(ids=(1112111, 1112112))
    mask[0, 26:30, 26:30] = QUARANTINE_START + 7

    # Untouched originals + *_curated files
    pd.DataFrame({"track_id": [1], "frame": [0], "pos_x": [1.0], "pos_y": [1.0]}).to_csv(
        work / "orig.csv", index=False)
    tifffile.imwrite(str(work / "orig_mask.tif"), np.zeros_like(mask))
    tifffile.imwrite(str(work / "raw.tif"), img)

    rows = []
    for f in range(6):
        rows.append({COL_TRACK: 1112111, COL_FRAME: f, COL_X: 7.0 + f, COL_Y: 7.0,
                     COL_OUTCOME: OUTCOME_DEATH_OR_SENESCENCE, COL_PARENT: -1,
                     "treatment": "treated"})
        rows.append({COL_TRACK: 1112112, COL_FRAME: f, COL_X: 7.0 + f, COL_Y: 19.0,
                     COL_OUTCOME: OUTCOME_MITOSIS, COL_PARENT: -1,
                     "treatment": "control"})
    pd.DataFrame(rows).to_csv(work / "orig_curated.csv", index=False)
    tifffile.imwrite(str(work / "orig_mask_curated.tif"), mask)
    (work / "curator_meta.json").write_text(json.dumps({
        "source_folder": str(work), "version": 6, "in_place": True,
        "curated": {
            "orig_csv": "orig.csv", "orig_mask": "orig_mask.tif",
            "csv": "orig_curated.csv", "mask": "orig_mask_curated.tif",
        },
    }))

    cur_csv, cur_mask = data_io.existing_curated(str(work))
    assert os.path.basename(cur_csv) == "orig_curated.csv"
    assert os.path.basename(cur_mask) == "orig_mask_curated.tif"

    df, masks, images, *_ = data_io.load_data(cur_csv, cur_mask, str(work / "raw.tif"),
                                              None, work_dir=str(work))
    # Death/Senescence must be preserved (not dropped), and 7-digit IDs kept as normal
    assert (df.loc[df[COL_TRACK] == 1112111, COL_OUTCOME] == OUTCOME_DEATH_OR_SENESCENCE).all()
    assert config.is_normal_id(1112111)

    # New survival & export pipelines handle it cleanly without touching originals
    st = biostats.survival_table(df, event_outcomes=(OUTCOME_DEATH, OUTCOME_DEATH_OR_SENESCENCE))
    assert int(st.loc[st[COL_TRACK] == 1112111, "event"].iloc[0]) == 1
    exports.write_all(str(work), df, masks, set(), set(), "orig_curated", cache=True)
    feat = pd.read_csv(work / "exports" / "orig_curated_features.csv")
    assert set(feat[COL_TRACK].unique()) == {1112111, 1112112}
    # Original untouched
    assert len(pd.read_csv(work / "orig.csv")) == 1


def test_reopen_era3_013_full_session_with_cache_channels_and_frames_sidecar(tmp_path):
    """0.13.x in-place folder with fase, whole_cell_mask, channel, .frames.txt & cache."""
    work = tmp_path / "exp_v013"
    work.mkdir()
    mask, img = _make_stack(T=4, ids=(1, 2))
    cell_m = mask.copy()
    ch_g = img.copy()

    rows = []
    for f in range(4):
        rows.append({COL_TRACK: 1, COL_FRAME: f, COL_X: 7.0 + f, COL_Y: 7.0,
                     COL_OUTCOME: OUTCOME_MITOSIS, COL_PARENT: -1,
                     COL_TREATMENT: TREAT_CONTROL, "interpolated": False})
        rows.append({COL_TRACK: 2, COL_FRAME: f, COL_X: 7.0 + f, COL_Y: 19.0,
                     COL_OUTCOME: OUTCOME_DEATH, COL_PARENT: 1,
                     COL_TREATMENT: TREAT_TREATED, "interpolated": False})
    cur_csv = str(work / "tracks_curated.csv")
    cur_mask = str(work / "mask_curated.tif")
    pd.DataFrame(rows).to_csv(cur_csv, index=False)
    tifffile.imwrite(cur_mask, mask)
    tifffile.imwrite(str(work / "raw_stack.tif"), img)
    tifffile.imwrite(str(work / "wholecell.tif"), cell_m)
    tifffile.imwrite(str(work / "erk_ktr.tif"), ch_g)
    # 0.13.8 sidecar file that must NOT be misidentified as tracking table
    (work / "raw_stack.tif.frames.txt").write_text("f0.tif\nf1.tif\nf2.tif\nf3.tif\n")
    (work / "curator_meta.json").write_text(json.dumps({
        "source_folder": str(work), "version": 6, "in_place": True,
        "curated": {"orig_csv": "tracks.csv", "orig_mask": "mask.tif",
                    "csv": "tracks_curated.csv", "mask": "mask_curated.tif"},
        "cell_mask": {"file": "wholecell.tif", "min_frac": 0.5},
        "channels": [{"name": "ERK", "file": "erk_ktr.tif", "color": "green", "measure": True}],
    }))

    # Write an existing v1 C/N cache from 0.13.x and verify load_at_open still loads it
    (work / "exports").mkdir()
    cn_csv = str(work / "exports" / "tracks_curated_ERK_cn_ratio.csv")
    rc.cn_readout(cn_csv, dict(channel="ERK", source=None, dilation=2, gap=1,
                               background_mode="far_from_cells", ellipse=False,
                               neighbor_gap=0, roi_layer="(auto: far from cells)"),
                  ch_g, mask)
    tbl, meta, stale = rc.load_at_open(cn_csv, mask)
    assert tbl is not None and not tbl.empty and stale == []

    # Verify resolve_paths ignores .frames.txt and existing_curated picks curated files
    c, m, i, *_ = io_adapters.resolve_paths(str(work))
    assert not str(c).endswith(".frames.txt")
    ec, em = data_io.existing_curated(str(work))
    assert ec == cur_csv and em == cur_mask
    assert len(data_io.meta_channels(str(work))) == 1

    # Verify headless CLI export + summary work cleanly on this 0.13.x folder
    assert cli.main(["export", str(work)]) == 0
    assert (work / "exports" / "tracks_curated_features.csv").exists()
    assert (work / "exports" / "tracks_curated_morphometry_cache.csv").exists()
