"""
Multi-experiment / multi-well aggregator and SuperPlots (Lord et al. 2020).

Pools per-track summary (or per-frame feature) tables exported from multiple
curated movies / wells while preserving the biological replicate identity
(``experiment``) and experimental arm (``condition``), preventing
pseudoreplication in downstream plots and statistical comparisons.

Pure pandas / numpy / matplotlib (no Qt imports).
"""

from __future__ import annotations

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import biostats


def _find_export_csv(folder: str, kind: str = "summary", validated: bool = False) -> str | None:
    """Locate the exported CSV inside a curated folder (or accept a direct CSV path)."""
    if os.path.isfile(folder):
        return folder
    exp_dir = os.path.join(folder, "exports")
    suffix = f"_{kind}_validated.csv" if validated else f"_{kind}.csv"

    def _filter(paths):
        # ``*_frame_summary.csv`` also ends with ``_summary.csv``: keep them distinct.
        if kind == "summary":
            return [p for p in paths if not os.path.basename(p).endswith(
                ("_frame_summary.csv", "_frame_summary_validated.csv"))]
        return paths

    candidates = _filter(sorted(glob.glob(os.path.join(exp_dir, f"*{suffix}"))))
    if not candidates and validated:
        # Fallback if validated subset wasn't requested/present
        candidates = _filter(sorted(glob.glob(os.path.join(exp_dir, f"*_{kind}.csv"))))
    if not candidates:
        # Also search the folder root directly
        candidates = _filter(sorted(glob.glob(os.path.join(folder, f"*{suffix}"))))
    return candidates[0] if candidates else None


def pool_experiments(sources: list[str] | dict[str, list[str]],
                     conditions: list[str] | None = None,
                     kind: str = "summary",
                     validated: bool = False) -> pd.DataFrame:
    """Pool exported tables from multiple curated experiment folders.

    Parameters
    ----------
    sources :
        Either a list of folder/CSV paths (paired with ``conditions``) OR a dict
        mapping ``condition_name -> [folder_or_csv, ...]``.
    conditions :
        Optional condition label per entry in ``sources`` (when ``sources`` is a
        list). Defaults to each folder's parent/name.
    kind :
        ``"summary"`` (default) or ``"features"`` or ``"windows"``.
    validated :
        If True, prefer ``*_validated.csv`` tables.
    """
    pairs: list[tuple[str, str]] = []
    if isinstance(sources, dict):
        for cond, paths in sources.items():
            for p in paths:
                pairs.append((str(cond), str(p)))
    else:
        for i, p in enumerate(sources):
            cond = (conditions[i] if conditions and i < len(conditions)
                    else os.path.basename(os.path.abspath(p)))
            pairs.append((str(cond), str(p)))

    frames = []
    for idx, (cond, src) in enumerate(pairs):
        csv_path = _find_export_csv(src, kind=kind, validated=validated)
        if csv_path is None:
            raise FileNotFoundError(
                f"No exported '*_{kind}.csv' found in '{src}'. "
                f"Run SAVE ALL or `napari-trace export` first.")
        df = pd.read_csv(csv_path)
        exp_name = (os.path.basename(os.path.abspath(src))
                    if os.path.isdir(src)
                    else os.path.splitext(os.path.basename(src))[0])
        df = df.copy()
        df["condition"] = cond
        df["experiment"] = exp_name
        df["replicate_id"] = f"{cond}::{exp_name}#{idx + 1}"
        frames.append(df)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def replicate_summary(pooled: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Compute per-replicate (experiment) summary stats for ``metric``."""
    if pooled is None or pooled.empty or metric not in pooled.columns:
        return pd.DataFrame(columns=["condition", "experiment", "replicate_id",
                                     "n_cells", "median", "mean", "std"])
    d = pooled.dropna(subset=[metric]).copy()
    d[metric] = pd.to_numeric(d[metric], errors="coerce")
    d = d.dropna(subset=[metric])
    if d.empty:
        return pd.DataFrame(columns=["condition", "experiment", "replicate_id",
                                     "n_cells", "median", "mean", "std"])
    agg = (d.groupby(["condition", "experiment", "replicate_id"], sort=False)[metric]
           .agg(n_cells="count", median="median", mean="mean", std="std")
           .reset_index())
    return agg


def superplot_figure(pooled: pd.DataFrame,
                     metric: str,
                     ylabel: str | None = None,
                     title: str | None = None,
                     stat_level: str = "auto"):
    """Lord et al. (2020) SuperPlot: transparent cells + opaque replicate medians.

    ``stat_level``:
      - ``"replicate"``: run statistical test across biological replicate medians
        (gold standard, avoids pseudoreplication).
      - ``"cell"``: run across all cells (clearly labelled as cell-level).
      - ``"auto"``: use replicate medians when every condition has >= 3
        replicates, otherwise fall back to cell-level with an explicit note.
    """
    if pooled is None or pooled.empty:
        raise ValueError("Pooled dataframe is empty.")
    if metric not in pooled.columns:
        raise ValueError(f"Metric '{metric}' not found in pooled table.")
    d = pooled.copy()
    d[metric] = pd.to_numeric(d[metric], errors="coerce")
    d = d.dropna(subset=[metric])
    if d.empty:
        raise ValueError(f"No finite values for metric '{metric}'.")

    rep_tbl = replicate_summary(d, metric)
    conditions = list(dict.fromkeys(d["condition"].tolist()))
    replicates = list(dict.fromkeys(d["experiment"].tolist()))
    cmap = plt.get_cmap("tab10")
    rep_color = {r: cmap(i % 10) for i, r in enumerate(replicates)}

    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(max(6.5, 2.2 * len(conditions) + 2.0), 5.5))
    positions = list(range(1, len(conditions) + 1))

    rep_groups = {}
    cell_groups = {}
    for pos, cond in zip(positions, conditions):
        sub_c = d[d["condition"] == cond]
        sub_r = rep_tbl[rep_tbl["condition"] == cond]
        cell_groups[cond] = sub_c[metric].to_numpy(dtype=float)
        rep_groups[cond] = sub_r["median"].to_numpy(dtype=float)

        # 1. Transparent single-cell swarm colored by biological replicate
        for _, rrow in sub_r.iterrows():
            rid = rrow["replicate_id"]
            exp = rrow["experiment"]
            vals = sub_c.loc[sub_c["replicate_id"] == rid, metric].to_numpy(dtype=float)
            jit = rng.normal(0.0, 0.11, size=vals.size)
            ax.scatter(np.full(vals.size, pos) + jit, vals,
                       s=16, color=rep_color[exp], alpha=0.28,
                       edgecolors="none", zorder=2)

        # 2. Bold replicate medians
        rmeds = sub_r["median"].to_numpy(dtype=float)
        r_jit = np.linspace(-0.12, 0.12, len(rmeds)) if len(rmeds) > 1 else np.array([0.0])
        for xoff, (_, rrow) in zip(r_jit, sub_r.iterrows()):
            exp = rrow["experiment"]
            ax.scatter(pos + xoff, float(rrow["median"]), s=90,
                       color=rep_color[exp], edgecolors="black",
                       linewidths=1.2, zorder=4)

        # 3. Mean +/- SD across replicate medians (or cell median if 1 rep)
        mean_r = float(np.mean(rmeds))
        ax.hlines(mean_r, pos - 0.24, pos + 0.24, colors="black",
                  linewidth=2.2, zorder=5)
        if len(rmeds) >= 2:
            sd_r = float(np.std(rmeds, ddof=1))
            ax.errorbar(pos, mean_r, yerr=sd_r, fmt="none", ecolor="black",
                        elinewidth=1.5, capsize=5, zorder=5)

    # Legend for replicates
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", linestyle="", markersize=7,
                      markerfacecolor=rep_color[r], markeredgecolor="black",
                      label=r) for r in replicates[:12]]
    if handles:
        ax.legend(handles=handles, title="Replicate", loc="upper right",
                  fontsize=8, framealpha=0.9)

    # Statistical annotation
    use_rep = (stat_level == "replicate" or
               (stat_level == "auto" and all(len(v) >= 3 for v in rep_groups.values())))
    cmp = biostats.compare_groups(rep_groups if use_rep else cell_groups)
    if cmp.get("test") and np.isfinite(cmp.get("pvalue", np.nan)):
        lvl = "replicate medians" if use_rep else "cells (n_rep < 3)"
        pstr = biostats.format_pvalue(cmp["pvalue"])
        note = f"{cmp['test']} ({lvl}): {pstr}"
        if np.isfinite(cmp.get("effect_size", np.nan)):
            note += f", δ={cmp['effect_size']:+.2f}"
        ax.text(0.02, 0.97, note, transform=ax.transAxes, va="top", fontsize=8.5,
                bbox=dict(boxstyle="round", fc="white", ec="#cccccc", alpha=0.9))

    ax.set_xticks(positions)
    ax.set_xticklabels([
        f"{c}\n(N={len(rep_groups[c])} rep, n={len(cell_groups[c])} cells)"
        for c in conditions
    ])
    ax.set_ylabel(ylabel or metric)
    ax.set_title(title or f"SuperPlot — {metric}", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    return fig
