"""Tests for multi-treatment / multi-cycle phase schedules, dialog UI, shading, and backward compatibility."""

from __future__ import annotations

import os
import json
import numpy as np
import pandas as pd
import pytest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from curator import treatment as treat
from curator import stats, track_plots, biostats, data_io
from curator.config import (
    COL_TRACK, COL_FRAME, COL_X, COL_Y, COL_OUTCOME, COL_PARENT, COL_TREATMENT,
    TREAT_CONTROL, TREAT_TREATED, TREAT_WASHOUT,
)


def _sample_df(n_frames: int = 35, n_tracks: int = 8) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(7)
    for tid in range(1, n_tracks + 1):
        x, y = 10.0 * tid, 12.0 * tid
        start_f = 18 if tid == n_tracks else 0
        for f in range(start_f, n_frames):
            x += float(rng.normal(0.5, 0.2))
            y += float(rng.normal(0.3, 0.2))
            rows.append({
                COL_TRACK: tid,
                COL_FRAME: f,
                COL_X: x,
                COL_Y: y,
                COL_OUTCOME: "Mitosis" if (tid == 1 and f == 17) else "",
                COL_PARENT: 1 if (tid == n_tracks and f == start_f) else -1,
                "area_px": 100.0 + tid * 5.0 + (20.0 if f >= 15 else 0.0),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. Core schedule logic & backward compatibility
# ---------------------------------------------------------------------------

def test_legacy_single_window_config_backward_compat():
    cfg = {"mode": TREAT_TREATED, "start": 6, "end": 11}
    assert treat.phases_from_config(cfg) == [{"name": TREAT_TREATED, "start": 6, "end": 11}]
    labels = [treat.treatment_for_frame(f, cfg) for f in range(15)]
    assert labels[:6] == [TREAT_CONTROL] * 6
    assert labels[6:12] == [TREAT_TREATED] * 6
    assert labels[12:] == [TREAT_WASHOUT] * 3

    df = _sample_df(n_frames=15, n_tracks=2)
    treat.apply_treatment(df, cfg)
    assert list(df.loc[df[COL_TRACK] == 1, COL_TREATMENT]) == labels


def test_legacy_open_ended_and_control_configs():
    open_cfg = {"mode": TREAT_TREATED, "start": 5, "end": -1}
    assert treat.treatment_for_frame(4, open_cfg) == TREAT_CONTROL
    assert treat.treatment_for_frame(5, open_cfg) == TREAT_TREATED
    assert treat.treatment_for_frame(999, open_cfg) == TREAT_TREATED

    ctrl_cfg = {"mode": TREAT_CONTROL, "start": 0, "end": -1}
    assert treat.phases_from_config(ctrl_cfg) == []
    assert treat.treatment_for_frame(10, ctrl_cfg) == TREAT_CONTROL
    assert "control" in treat.describe_config(ctrl_cfg).lower()


def test_sequential_starvation_then_drug_then_washout():
    cfg = treat.make_schedule([
        {"name": "starvation", "start": 5, "end": 12},
        {"name": "TMZ", "start": 13, "end": 25},
    ])
    assert cfg["mode"] == TREAT_TREATED
    assert cfg["start"] == 5
    assert cfg["end"] == 25
    assert len(cfg["phases"]) == 2

    df = _sample_df(n_frames=30, n_tracks=2)
    treat.apply_treatment(df, cfg)
    sub = df[df[COL_TRACK] == 1].set_index(COL_FRAME)[COL_TREATMENT]
    assert all(sub.loc[f] == TREAT_CONTROL for f in range(0, 5))
    assert all(sub.loc[f] == "starvation" for f in range(5, 13))
    assert all(sub.loc[f] == "TMZ" for f in range(13, 26))
    assert all(sub.loc[f] == TREAT_WASHOUT for f in range(26, 30))


def test_repeated_cycles_with_custom_recovery_label():
    cfg = treat.make_schedule(
        [
            {"name": "TMZ", "start": 5, "end": 10},
            {"name": "TMZ", "start": 20, "end": 25},
        ],
        default_label="baseline",
        between_label="recovery",
    )
    assert treat.treatment_for_frame(0, cfg) == "baseline"
    assert treat.treatment_for_frame(4, cfg) == "baseline"
    assert treat.treatment_for_frame(5, cfg) == "TMZ"
    assert treat.treatment_for_frame(10, cfg) == "TMZ"
    assert treat.treatment_for_frame(11, cfg) == "recovery"
    assert treat.treatment_for_frame(19, cfg) == "recovery"
    assert treat.treatment_for_frame(20, cfg) == "TMZ"
    assert treat.treatment_for_frame(25, cfg) == "TMZ"
    assert treat.treatment_for_frame(26, cfg) == "recovery"


def test_overlapping_cotreatment_combines_labels_and_deduplicates():
    cfg = treat.make_schedule([
        {"name": "starvation", "start": 0, "end": 15},
        {"name": "TMZ", "start": 10, "end": 25},
        {"name": "TMZ", "start": 12, "end": 14},  # duplicate same-name overlap
    ])
    assert treat.treatment_for_frame(5, cfg) == "starvation"
    assert treat.treatment_for_frame(10, cfg) == "starvation + TMZ"
    assert treat.treatment_for_frame(13, cfg) == "starvation + TMZ"
    assert treat.treatment_for_frame(20, cfg) == "TMZ"
    assert treat.treatment_for_frame(30, cfg) == TREAT_WASHOUT


def test_unsorted_phases_are_sorted_and_described():
    cfg = treat.make_schedule([
        {"name": "TMZ", "start": 20, "end": 30},
        {"name": "starvation", "start": 5, "end": 15},
    ])
    assert [p["name"] for p in cfg["phases"]] == ["starvation", "TMZ"]
    desc = treat.describe_config(cfg)
    assert "starvation [5..15]" in desc and "TMZ [20..30]" in desc


# ---------------------------------------------------------------------------
# 2. TreatmentDialog Qt widget (offscreen) & curator_meta.json round-trip
# ---------------------------------------------------------------------------

def test_treatment_dialog_multi_phase_and_meta_roundtrip(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy.QtWidgets import QApplication
    from curator.dialogs import TreatmentDialog

    app = QApplication.instance() or QApplication([])

    # Fresh dialog starts in control mode
    dlg = TreatmentDialog(max_frame=60)
    assert dlg.radio_control.isChecked()
    assert not dlg.schedule_group.isEnabled()
    assert dlg.get_config()["mode"] == TREAT_CONTROL

    # Switch to multi-phase schedule: starvation (0..15) + TMZ (16..30) + TMZ (40..55)
    dlg.radio_treated.setChecked(True)
    assert dlg.schedule_group.isEnabled()
    dlg.table.item(0, 0).setText("starvation")
    dlg.table.cellWidget(0, 1).setValue(0)
    dlg.table.cellWidget(0, 2).setValue(15)

    dlg._add_next_phase()
    assert dlg.table.rowCount() == 2
    assert dlg.table.cellWidget(1, 1).value() == 16  # auto-starts right after previous end
    dlg.table.item(1, 0).setText("TMZ")
    dlg.table.cellWidget(1, 2).setValue(30)

    dlg.add_phase("TMZ", 40, 55)
    dlg.between_cb.setCurrentText("recovery")

    cfg = dlg.get_config()
    assert cfg["mode"] == TREAT_TREATED
    assert cfg["between_label"] == "recovery"
    assert cfg["phases"] == [
        {"name": "starvation", "start": 0, "end": 15},
        {"name": "TMZ", "start": 16, "end": 30},
        {"name": "TMZ", "start": 40, "end": 55},
    ]

    # Persist into curator_meta.json and reopen TreatmentDialog from saved config
    meta = data_io.read_meta(str(tmp_path))
    meta["treatment_config"] = cfg
    data_io.write_meta(str(tmp_path), meta)

    reloaded = data_io.read_meta(str(tmp_path))["treatment_config"]
    dlg2 = TreatmentDialog(max_frame=60, config_dict=reloaded)
    assert dlg2.radio_treated.isChecked()
    assert dlg2.table.rowCount() == 3
    assert dlg2.between_cb.currentText() == "recovery"
    assert dlg2.get_config() == cfg

    # Opening from a legacy single-window dict works seamlessly
    legacy = {"mode": TREAT_TREATED, "start": 10, "end": 25}
    dlg3 = TreatmentDialog(max_frame=60, config_dict=legacy)
    assert dlg3.radio_treated.isChecked()
    assert dlg3.table.rowCount() == 1
    assert dlg3.get_config()["phases"] == [{"name": TREAT_TREATED, "start": 10, "end": 25}]

    # Removing selected rows never leaves table empty
    dlg2.table.selectRow(2)
    dlg2._remove_selected()
    assert dlg2.table.rowCount() == 2

    # Validation rejects start > end without accepting
    dlg3.table.cellWidget(0, 1).setValue(30)
    dlg3.table.cellWidget(0, 2).setValue(10)
    orig_warn = __import__("qtpy.QtWidgets", fromlist=["QMessageBox"]).QMessageBox.warning
    warns = []
    __import__("qtpy.QtWidgets", fromlist=["QMessageBox"]).QMessageBox.warning = (
        lambda *a, **kw: warns.append(a)
    )
    try:
        dlg3._validate_and_accept()
    finally:
        __import__("qtpy.QtWidgets", fromlist=["QMessageBox"]).QMessageBox.warning = orig_warn
    assert len(warns) == 1
    assert dlg3.result() == 0  # not accepted

    for d in (dlg, dlg2, dlg3):
        d.close()
    app.processEvents()


# ---------------------------------------------------------------------------
# 3. Plotting, shading, and biostatistics with multi-phase schedules
# ---------------------------------------------------------------------------

def test_plots_and_biostats_with_multi_phase_schedule():
    df = _sample_df(n_frames=35, n_tracks=8)
    cfg = treat.make_schedule([
        {"name": "starvation", "start": 5, "end": 14},
        {"name": "TMZ", "start": 15, "end": 24},
        {"name": "TMZ", "start": 28, "end": 34},
    ])
    treat.apply_treatment(df, cfg)

    # stats.shade_treatment shades every phase and deduplicates repeated cycle names in legend
    fig, ax = plt.subplots()
    stats.shade_treatment(ax, cfg, max_frame=34)
    _, labels = ax.get_legend_handles_labels()
    assert labels.count("starvation") == 1
    assert labels.count("TMZ") == 1
    assert labels.count(TREAT_WASHOUT) == 1
    plt.close(fig)

    # stats figures using treatment_config
    div_fig, n_div = stats.division_figure(df, treatment_config=cfg, max_frame=34)
    assert n_div == 1 and div_fig is not None
    plt.close(div_fig)

    for fig in (
        stats.growth_figure(df, treatment_config=cfg, max_frame=34),
        stats.trajectories(df, mode="timeseries", y_col="area_px", treatment_config=cfg),
        stats.gradient_over_time(df, None, value="area_px", group_by=COL_TREATMENT),
    ):
        assert fig is not None
        plt.close(fig)

    # compare_cell_pages includes custom phases
    pages = stats.compare_cell_pages(df, mask=None, target_id=1)
    assert len(pages) >= 1
    for _, pfig in pages:
        plt.close(pfig)

    # track_plots shading with multi-phase schedule
    fig_tp, ax_tp = plt.subplots()
    track_plots._shade_treatment(ax_tp, cfg, max_frame=34)
    assert len(ax_tp.patches) >= 3
    plt.close(fig_tp)

    # biostats.align_to_event supports both treatment_start (earliest phase) and phase:<name>
    al_first = biostats.align_to_event(df, "area_px", event="treatment_start", treatment_config=cfg)
    assert not al_first.empty
    assert int(al_first.loc[al_first["rel_frame"] == 0, COL_FRAME].iloc[0]) == 5

    al_tmz = biostats.align_to_event(df, "area_px", event="phase:TMZ", treatment_config=cfg)
    assert not al_tmz.empty
    assert int(al_tmz.loc[al_tmz["rel_frame"] == 0, COL_FRAME].iloc[0]) == 15

    # biostats.paired_phase_figure between custom phases starvation -> TMZ
    fig_paired = biostats.paired_phase_figure(df, "area_px", phase_a="starvation", phase_b="TMZ")
    assert fig_paired is not None
    plt.close(fig_paired)
