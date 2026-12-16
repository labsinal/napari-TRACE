"""
Inferential statistics, survival analysis, quantitative genealogy,
event-aligned trajectories, and fluorescence dynamics (pulses & nuclear foci).

Pure numpy / scipy / pandas / scikit-image / matplotlib (no Qt imports),
so every analysis works identically from the GUI, the headless CLI, and tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as sp_stats
from scipy.signal import find_peaks, peak_widths
from skimage.feature import blob_log

from . import analysis, config, fluorescence, lineage
from .config import (
    COL_FRAME, COL_OUTCOME, COL_PARENT, COL_TRACK, COL_TREATMENT,
    GROUP_COLORS, OUTCOME_DEATH, OUTCOME_DEATH_OR_SENESCENCE, OUTCOME_EXIT,
    OUTCOME_MITOSIS, OUTCOME_SENESCENCE, TREAT_CONTROL, TREAT_TREATED,
    is_quarantined_id,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _clean_tracks(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    d = df.dropna(subset=[COL_TRACK, COL_FRAME]).copy()
    if d.empty:
        return d
    d[COL_TRACK] = d[COL_TRACK].astype(int)
    d = d[(d[COL_TRACK] > 0) & (~d[COL_TRACK].map(is_quarantined_id))]
    d[COL_FRAME] = d[COL_FRAME].astype(int)
    return d.sort_values([COL_TRACK, COL_FRAME])


def _final_outcome_map(df: pd.DataFrame) -> dict[int, str]:
    out: dict[int, str] = {}
    if df is None or df.empty or COL_OUTCOME not in df.columns:
        return out
    d = _clean_tracks(df)
    for tid, g in d.groupby(COL_TRACK):
        vals = [str(v) for v in g[COL_OUTCOME]
                if str(v) not in ("", "nan", "None", "Unknown")]
        out[int(tid)] = vals[0] if vals else "none"
    return out


def _time_lookup(time_table: pd.DataFrame | None) -> tuple[dict[int, float] | None, float | None]:
    if time_table is None or time_table.empty:
        return None, None
    t_of = dict(zip(time_table["frame"].astype(int),
                    time_table["tempo_h"].astype(float)))
    modal_h = float(time_table.attrs.get("modal_interval_h", 0.0))
    return t_of, modal_h


def _finite(arr) -> np.ndarray:
    a = np.asarray(arr, dtype=float).ravel()
    return a[np.isfinite(a)]


# ---------------------------------------------------------------------------
# Inferential statistics & effect sizes
# ---------------------------------------------------------------------------
def cliffs_delta(a, b) -> float:
    """Non-parametric effect size Cliff's delta in [-1, 1].

    Positive values mean ``a`` tends to be larger than ``b``.
    """
    x, y = _finite(a), _finite(b)
    if x.size == 0 or y.size == 0:
        return float("nan")
    # Vectorized exact dominance count; for huge samples fall back to rank formula.
    if x.size * y.size <= 2_000_000:
        diff = x[:, None] - y[None, :]
        return float((np.sum(diff > 0) - np.sum(diff < 0)) / (x.size * y.size))
    u = float(sp_stats.mannwhitneyu(x, y, alternative="two-sided").statistic)
    return float(2.0 * u / (x.size * y.size) - 1.0)


def format_pvalue(p: float) -> str:
    """Human-readable p-value string with significance stars."""
    if p is None or not np.isfinite(p):
        return "p = n/a"
    stars = ("****" if p < 1e-4 else
             "***" if p < 1e-3 else
             "**" if p < 1e-2 else
             "*" if p < 0.05 else "ns")
    if p < 1e-4:
        return f"p < 0.0001 ({stars})"
    return f"p = {p:.4g} ({stars})"


def compare_two_groups(a, b, paired: bool = False) -> dict:
    """Non-parametric two-group comparison (Mann-Whitney U or Wilcoxon)."""
    x, y = _finite(a), _finite(b)
    res = {
        "test": "Wilcoxon" if paired else "Mann-Whitney U",
        "stat": float("nan"),
        "pvalue": float("nan"),
        "effect_size": cliffs_delta(x, y),
        "n_a": int(x.size),
        "n_b": int(y.size),
        "median_a": float(np.median(x)) if x.size else float("nan"),
        "median_b": float(np.median(y)) if y.size else float("nan"),
    }
    if x.size < 2 or y.size < 2:
        return res
    try:
        if paired:
            n = min(x.size, y.size)
            diff = x[:n] - y[:n]
            if np.all(diff == 0):
                res["stat"], res["pvalue"] = 0.0, 1.0
            else:
                st = sp_stats.wilcoxon(x[:n], y[:n], alternative="two-sided")
                res["stat"], res["pvalue"] = float(st.statistic), float(st.pvalue)
        else:
            st = sp_stats.mannwhitneyu(x, y, alternative="two-sided")
            res["stat"], res["pvalue"] = float(st.statistic), float(st.pvalue)
    except ValueError:
        pass
    return res


def _holm_adjust(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down p-value adjustment."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort([p if np.isfinite(p) else 1.0 for p in pvals])
    adj = [float("nan")] * m
    running = 0.0
    for rank, idx in enumerate(order):
        p = pvals[idx]
        if not np.isfinite(p):
            adj[idx] = float("nan")
            continue
        val = min(1.0, p * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def compare_groups(groups: dict[str, object]) -> dict:
    """Compare 2+ groups: Mann-Whitney U (k=2) or Kruskal-Wallis + Holm pairwise (k>=3)."""
    clean = []
    for name, vals in groups.items():
        arr = _finite(vals)
        if arr.size >= 2:
            clean.append((str(name), arr))
    if len(clean) < 2:
        return {"test": None, "stat": float("nan"), "pvalue": float("nan"),
                "effect_size": float("nan"), "pairwise": []}
    if len(clean) == 2:
        (la, xa), (lb, xb) = clean
        r = compare_two_groups(xa, xb, paired=False)
        r["pairwise"] = [{
            "group_a": la, "group_b": lb, "pvalue": r["pvalue"],
            "pvalue_adj": r["pvalue"], "effect_size": r["effect_size"],
        }]
        return r
    try:
        kw = sp_stats.kruskal(*(arr for _, arr in clean))
        stat, pval = float(kw.statistic), float(kw.pvalue)
    except ValueError:
        stat, pval = float("nan"), float("nan")
    pairs = []
    for i in range(len(clean)):
        for j in range(i + 1, len(clean)):
            la, xa = clean[i]
            lb, xb = clean[j]
            r = compare_two_groups(xa, xb, paired=False)
            pairs.append({
                "group_a": la, "group_b": lb,
                "pvalue": r["pvalue"], "effect_size": r["effect_size"],
            })
    adj = _holm_adjust([p["pvalue"] for p in pairs])
    for p, pa in zip(pairs, adj):
        p["pvalue_adj"] = pa
    return {
        "test": "Kruskal-Wallis",
        "stat": stat,
        "pvalue": pval,
        "effect_size": float("nan"),
        "pairwise": pairs,
    }


# ---------------------------------------------------------------------------
# Survival / Time-to-Event Analysis (Kaplan-Meier + Mantel-Cox log-rank)
# ---------------------------------------------------------------------------
def survival_table(df: pd.DataFrame,
                   event_outcomes: tuple[str, ...] = (OUTCOME_DEATH, OUTCOME_DEATH_OR_SENESCENCE),
                   frame_interval: float = 1.0,
                   time_table: pd.DataFrame | None = None,
                   group_col: str = COL_TREATMENT) -> pd.DataFrame:
    """One row per track with duration and right-censored event indicator.

    ``event = 1`` if the track's final outcome is in ``event_outcomes``;
    ``event = 0`` (right-censored) for cells that exit the field, divide
    (unless Mitosis is the target event), stay alive to the end of the movie,
    or have no outcome.
    """
    d = _clean_tracks(df)
    cols = [COL_TRACK, "duration", "event", "group", "final_outcome",
            "first_frame", "last_frame"]
    if d.empty:
        return pd.DataFrame(columns=cols)
    t_of, modal_h = _time_lookup(time_table)
    target = {str(o).lower() for o in event_outcomes}
    rows = []
    for tid, g in d.groupby(COL_TRACK):
        fr = g[COL_FRAME].to_numpy(dtype=float)
        first, last = int(fr.min()), int(fr.max())
        if t_of is not None:
            span = t_of.get(last, np.nan) - t_of.get(first, np.nan)
            dur = span + (modal_h if np.isfinite(modal_h) else 0.0)
        else:
            dur = (last - first + 1) * float(frame_interval)
        outs = [str(v) for v in g[COL_OUTCOME]
                if str(v) not in ("", "nan", "None", "Unknown")] if COL_OUTCOME in g else []
        oc = outs[0] if outs else "none"
        ev = 1 if oc.lower() in target else 0
        if group_col in g.columns:
            m = g[group_col].dropna().mode()
            grp = str(m.iloc[0]) if not m.empty else TREAT_CONTROL
        else:
            grp = "all"
        rows.append({
            COL_TRACK: int(tid), "duration": float(dur), "event": int(ev),
            "group": grp, "final_outcome": oc,
            "first_frame": first, "last_frame": last,
        })
    return pd.DataFrame(rows, columns=cols)


def kaplan_meier(durations, events) -> pd.DataFrame:
    """Exact Kaplan-Meier curve with Greenwood 95% confidence intervals."""
    t = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    ok = np.isfinite(t) & (t >= 0)
    t, e = t[ok], e[ok]
    cols = ["time", "survival", "ci_low", "ci_high", "n_risk", "n_events", "n_censored"]
    if t.size == 0:
        return pd.DataFrame(columns=cols)
    uniq = np.sort(np.unique(t))
    s = 1.0
    var_sum = 0.0
    rows = [{"time": 0.0, "survival": 1.0, "ci_low": 1.0, "ci_high": 1.0,
             "n_risk": int(t.size), "n_events": 0, "n_censored": 0}]
    for ti in uniq:
        at_risk = int(np.sum(t >= ti))
        at_t = (t == ti)
        d_i = int(np.sum(at_t & (e == 1)))
        c_i = int(np.sum(at_t & (e == 0)))
        if d_i > 0 and at_risk > 0:
            s *= (1.0 - d_i / at_risk)
            if at_risk > d_i:
                var_sum += d_i / (at_risk * (at_risk - d_i))
        se = s * np.sqrt(var_sum) if s > 0 else 0.0
        rows.append({
            "time": float(ti), "survival": float(s),
            "ci_low": float(max(0.0, s - 1.96 * se)),
            "ci_high": float(min(1.0, s + 1.96 * se)),
            "n_risk": at_risk, "n_events": d_i, "n_censored": c_i,
        })
    return pd.DataFrame(rows, columns=cols)


def logrank_test(dur_a, ev_a, dur_b, ev_b) -> dict:
    """Two-sample Mantel-Cox log-rank test (exact hypergeometric variance)."""
    ta, ea = np.asarray(dur_a, dtype=float), np.asarray(ev_a, dtype=int)
    tb, eb = np.asarray(dur_b, dtype=float), np.asarray(ev_b, dtype=int)
    oka, okb = np.isfinite(ta) & (ta >= 0), np.isfinite(tb) & (tb >= 0)
    ta, ea, tb, eb = ta[oka], ea[oka], tb[okb], eb[okb]
    times = np.unique(np.concatenate([ta[ea == 1], tb[eb == 1]]))
    if ta.size == 0 or tb.size == 0 or times.size == 0:
        return {"chi2": float("nan"), "pvalue": float("nan"),
                "n_a": int(ta.size), "n_b": int(tb.size),
                "events_a": int(ea.sum()), "events_b": int(eb.sum())}
    obs_a = 0.0
    exp_a = 0.0
    var = 0.0
    for ti in times:
        n1 = float(np.sum(ta >= ti))
        n2 = float(np.sum(tb >= ti))
        n = n1 + n2
        if n <= 1:
            continue
        d1 = float(np.sum((ta == ti) & (ea == 1)))
        d2 = float(np.sum((tb == ti) & (eb == 1)))
        d = d1 + d2
        obs_a += d1
        exp_a += d * (n1 / n)
        var += (n1 * n2 * d * (n - d)) / (n * n * (n - 1.0))
    if var <= 1e-15:
        return {"chi2": 0.0, "pvalue": 1.0,
                "n_a": int(ta.size), "n_b": int(tb.size),
                "events_a": int(ea.sum()), "events_b": int(eb.sum())}
    chi2 = float((obs_a - exp_a) ** 2 / var)
    pval = float(sp_stats.chi2.sf(chi2, df=1))
    return {"chi2": chi2, "pvalue": pval,
            "n_a": int(ta.size), "n_b": int(tb.size),
            "events_a": int(ea.sum()), "events_b": int(eb.sum())}


def kaplan_meier_figure(df: pd.DataFrame,
                        event_outcomes: tuple[str, ...] = (OUTCOME_DEATH, OUTCOME_DEATH_OR_SENESCENCE),
                        frame_interval: float = 1.0,
                        time_table: pd.DataFrame | None = None,
                        group_col: str = COL_TREATMENT,
                        title: str | None = None):
    """Kaplan-Meier survival plot (right-censored) with 95% CI and log-rank p."""
    st = survival_table(df, event_outcomes=event_outcomes,
                        frame_interval=frame_interval, time_table=time_table,
                        group_col=group_col)
    if st.empty:
        raise ValueError("No valid tracks for survival analysis.")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    groups = sorted(st["group"].unique())
    palette = plt.get_cmap("tab10")
    per_group = {}
    for idx, grp in enumerate(groups):
        sub = st[st["group"] == grp]
        per_group[grp] = (sub["duration"].to_numpy(), sub["event"].to_numpy())
        km = kaplan_meier(sub["duration"], sub["event"])
        col = GROUP_COLORS.get(grp, palette(idx % 10))
        lbl = f"{grp} (n={len(sub)}, events={int(sub['event'].sum())})"
        ax.step(km["time"], km["survival"], where="post", color=col,
                linewidth=2.2, label=lbl)
        ax.fill_between(km["time"], km["ci_low"], km["ci_high"], step="post",
                        color=col, alpha=0.16)
        # Censoring ticks (+)
        cens = km[km["n_censored"] > 0]
        if not cens.empty:
            ax.scatter(cens["time"], cens["survival"], marker="|", s=45,
                       color=col, linewidths=1.3, zorder=4)

    if len(groups) == 2:
        g0, g1 = groups
        lr = logrank_test(*per_group[g0], *per_group[g1])
        ax.text(0.02, 0.04, f"Log-rank ({g0} vs {g1}): {format_pvalue(lr['pvalue'])}",
                transform=ax.transAxes, fontsize=9,
                bbox=dict(boxstyle="round", fc="white", ec="#cccccc", alpha=0.9))
    elif len(groups) > 2:
        # Show pairwise log-rank p-values (Holm-adjusted)
        pairs, pvals = [], []
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                lr = logrank_test(*per_group[groups[i]], *per_group[groups[j]])
                pairs.append((groups[i], groups[j]))
                pvals.append(lr["pvalue"])
        adj = _holm_adjust(pvals)
        lines = [f"{a} vs {b}: {format_pvalue(pa)}" for (a, b), pa in zip(pairs, adj)]
        ax.text(0.02, 0.04, "Log-rank (Holm adj.):\n" + "\n".join(lines[:4]),
                transform=ax.transAxes, fontsize=8.5,
                bbox=dict(boxstyle="round", fc="white", ec="#cccccc", alpha=0.9))

    unit = "h" if (time_table is not None and not time_table.empty) else (
        "min" if frame_interval != 1.0 else "frames")
    ev_label = " / ".join(event_outcomes[:1])
    ax.set_title(title or f"Kaplan-Meier survival (event: {ev_label}, right-censored)",
                 fontweight="bold")
    ax.set_xlabel(f"Time ({unit})")
    ax.set_ylabel("Event-free probability")
    ax.set_ylim(-0.03, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8.5, framealpha=0.9)
    return fig


# ---------------------------------------------------------------------------
# Quantitative Genealogy: Inter-Mitotic Time (IMT), Generations, Sister Pairs
# ---------------------------------------------------------------------------
def _generation_map(p_of: dict[int, int]) -> dict[int, int]:
    """Generation depth per track: 0 for roots (F0), 1 for F1, ..."""
    memo: dict[int, int] = {}

    def depth(tid: int) -> int:
        if tid in memo:
            return memo[tid]
        seen = set()
        cur, d = tid, 0
        while cur in p_of and p_of[cur] > 0 and p_of[cur] != cur and cur not in seen:
            seen.add(cur)
            cur = p_of[cur]
            d += 1
        memo[tid] = d
        return d

    for t in p_of:
        depth(t)
    return memo


def generation_table(df: pd.DataFrame,
                     summary: pd.DataFrame | None = None,
                     frame_interval: float = 1.0,
                     time_table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-track table with generation depth (0=F0, 1=F1...), root_id, parent_id."""
    d = _clean_tracks(df)
    if d.empty:
        return pd.DataFrame()
    if summary is None or summary.empty:
        summary = analysis.compute_track_summary(
            d, None, pixel_size=1.0, frame_interval=frame_interval,
            time_table=time_table)
    if summary.empty:
        return pd.DataFrame()
    p_of = lineage.parent_of(d) if COL_PARENT in d.columns else {}
    gen_of = _generation_map(p_of)
    cache: dict[int, int] = {}
    out = summary.copy()
    tids = out[COL_TRACK].astype(int)
    out["parent_id"] = tids.map(lambda t: int(p_of.get(t, -1)))
    out["root_id"] = tids.map(lambda t: int(lineage._root_in_map(p_of, t, cache)))
    out["generation"] = tids.map(lambda t: int(gen_of.get(t, 0)))
    out["gen_label"] = out["generation"].map(lambda g: f"F{int(g)}")
    out["born_in_movie"] = out["parent_id"] > 0
    return out


def inter_mitotic_times(df: pd.DataFrame,
                        summary: pd.DataFrame | None = None,
                        frame_interval: float = 1.0,
                        time_table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Uncensored cell-cycle durations (IMT): tracks BOTH born AND dividing in movie."""
    gt = generation_table(df, summary=summary, frame_interval=frame_interval,
                          time_table=time_table)
    if gt.empty:
        return gt
    imt = gt[gt["born_in_movie"] & gt["is_mitotic"]].copy()
    imt["imt"] = imt["lifetime"]
    return imt.reset_index(drop=True)


def sister_pairs(df: pd.DataFrame,
                 summary: pd.DataFrame | None = None,
                 frame_interval: float = 1.0,
                 time_table: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per sister pair sharing a mother (parent_id > 0)."""
    gt = generation_table(df, summary=summary, frame_interval=frame_interval,
                          time_table=time_table)
    cols = ["mother_id", "sister_a", "sister_b", "generation",
            "lifetime_a", "lifetime_b", "outcome_a", "outcome_b", "same_outcome"]
    if gt.empty:
        return pd.DataFrame(columns=cols)
    extra_metrics = [c for c in ("mean_area", "mean_speed", "mean_nii") if c in gt.columns]
    rows = []
    daughters = gt[gt["parent_id"] > 0]
    for mother, g in daughters.groupby("parent_id"):
        g = g.sort_values(COL_TRACK)
        if len(g) < 2:
            continue
        recs = g.to_dict("records")
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                a, b = recs[i], recs[j]
                row = {
                    "mother_id": int(mother),
                    "sister_a": int(a[COL_TRACK]),
                    "sister_b": int(b[COL_TRACK]),
                    "generation": int(a["generation"]),
                    "lifetime_a": float(a["lifetime"]),
                    "lifetime_b": float(b["lifetime"]),
                    "outcome_a": str(a["final_outcome"]),
                    "outcome_b": str(b["final_outcome"]),
                    "same_outcome": bool(
                        a["final_outcome"] == b["final_outcome"]
                        and str(a["final_outcome"]) not in ("", "none")
                    ),
                }
                for m in extra_metrics:
                    row[f"{m}_a"] = float(a[m]) if pd.notna(a[m]) else np.nan
                    row[f"{m}_b"] = float(b[m]) if pd.notna(b[m]) else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


def sister_correlation_figure(df: pd.DataFrame,
                              summary: pd.DataFrame | None = None,
                              metric: str = "lifetime",
                              frame_interval: float = 1.0,
                              time_table: pd.DataFrame | None = None):
    """Sister A vs Sister B scatter with Spearman correlation and fate concordance."""
    sp = sister_pairs(df, summary=summary, frame_interval=frame_interval,
                      time_table=time_table)
    if sp.empty:
        raise ValueError("No sister pairs available (need at least one division with two daughters).")
    ca, cb = f"{metric}_a", f"{metric}_b"
    if ca not in sp.columns or cb not in sp.columns:
        ca, cb = "lifetime_a", "lifetime_b"
        metric = "lifetime"
    ok = sp[[ca, cb]].apply(np.isfinite).all(axis=1)
    sub = sp[ok]
    if sub.empty:
        raise ValueError(f"No finite sister-pair values for '{metric}'.")

    xa = sub[ca].to_numpy(dtype=float)
    xb = sub[cb].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    same = sub["same_outcome"].to_numpy(dtype=bool)
    pts_same = ax.scatter(xa[same], xb[same], c="#4C72B0", s=45, alpha=0.8,
                          label=f"Same outcome (n={int(same.sum())})", zorder=3)
    pts_diff = ax.scatter(xa[~same], xb[~same], c="#DD8452", s=45, alpha=0.8,
                          marker="^", label=f"Different/none (n={int((~same).sum())})", zorder=3)
    # Tag points for hover tooltips
    if same.any():
        pts_same.point_labels = [
            f"mother {int(r.mother_id)}: {int(r.sister_a)} vs {int(r.sister_b)}"
            for r in sub[same].itertuples()]
    if (~same).any():
        pts_diff.point_labels = [
            f"mother {int(r.mother_id)}: {int(r.sister_a)} vs {int(r.sister_b)}"
            for r in sub[~same].itertuples()]

    lo = float(min(xa.min(), xb.min()))
    hi = float(max(xa.max(), xb.max()))
    pad = max((hi - lo) * 0.08, 1.0)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--", color="#888888",
            linewidth=1.2, label="y = x")
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)

    note_lines = [f"n = {len(sub)} sister pairs"]
    if len(sub) >= 3 and np.ptp(xa) > 0 and np.ptp(xb) > 0:
        rho, pval = sp_stats.spearmanr(xa, xb)
        note_lines.append(f"Spearman ρ = {rho:.3f}, {format_pvalue(float(pval))}")
    decided = sub[(sub["outcome_a"] != "none") & (sub["outcome_b"] != "none")]
    if len(decided):
        conc = 100.0 * decided["same_outcome"].mean()
        note_lines.append(f"Fate concordance: {conc:.1f}% ({int(decided['same_outcome'].sum())}/{len(decided)})")
    ax.text(0.03, 0.97, "\n".join(note_lines), transform=ax.transAxes,
            va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="#cccccc", alpha=0.92))

    ax.set_xlabel(f"Sister A — {metric}")
    ax.set_ylabel(f"Sister B — {metric}")
    ax.set_title(f"Sister-cell correlation ({metric})", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.9)
    return fig


def imt_and_generation_figure(df: pd.DataFrame,
                              summary: pd.DataFrame | None = None,
                              frame_interval: float = 1.0,
                              time_table: pd.DataFrame | None = None):
    """2-panel genealogy summary: Inter-Mitotic Time (left) & Lifetime by generation (right)."""
    from . import stats as stats_mod

    gt = generation_table(df, summary=summary, frame_interval=frame_interval,
                          time_table=time_table)
    if gt.empty:
        raise ValueError("No valid tracks for genealogy analysis.")
    imt = gt[gt["born_in_movie"] & gt["is_mitotic"]].copy()
    unit = "h" if (time_table is not None and not time_table.empty) else (
        "min" if frame_interval != 1.0 else "frames")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    # Panel 1: Inter-mitotic time (birth -> division) by phase
    if imt.empty:
        axes[0].text(0.5, 0.5, "No complete cell cycles\n(need born-in-movie mitotic cells)",
                     ha="center", va="center", color="#666666")
        axes[0].set_title("Inter-mitotic time (birth -> division)", fontweight="bold")
    else:
        imt_idx = imt.set_index(COL_TRACK, drop=False)
        groups = {p: imt_idx.loc[imt_idx[COL_TREATMENT] == p, "lifetime"]
                  for p in sorted(imt_idx[COL_TREATMENT].unique())}
        stats_mod.box_with_points(
            axes[0], groups,
            "Inter-mitotic time (uncensored birth -> division)",
            f"Cycle duration ({unit})")

    # Panel 2: Lifetime by generation (F0, F1, F2...)
    gt_idx = gt.set_index(COL_TRACK, drop=False)
    gen_groups = {f"F{g}": gt_idx.loc[gt_idx["generation"] == g, "lifetime"]
                  for g in sorted(gt_idx["generation"].unique())}
    stats_mod.box_with_points(
        axes[1], gen_groups, "Track lifetime by generation", f"Lifetime ({unit})")
    return fig


# ---------------------------------------------------------------------------
# Event-Aligned Trajectories (t = 0 at mitosis, death, birth, or treatment)
# ---------------------------------------------------------------------------
EVENT_CHOICES = ("mitosis", "death", "senescence", "exit", "birth", "treatment_start")


def align_to_event(df: pd.DataFrame,
                   value_col: str,
                   event: str = "mitosis",
                   treatment_config: dict | None = None,
                   frame_interval: float = 1.0,
                   time_table: pd.DataFrame | None = None,
                   mask: np.ndarray | None = None) -> pd.DataFrame:
    """Align per-frame trajectories so ``rel_frame = 0`` sits on ``event``."""
    d = _clean_tracks(df)
    if d.empty:
        return pd.DataFrame()
    if value_col not in d.columns:
        if value_col in analysis.MORPHOMETRY_COLS and mask is not None:
            nm = analysis.nuclear_morphometry(mask)
            if not nm.empty:
                nm = nm.rename(columns={"track_id": COL_TRACK, "frame": COL_FRAME})
                d = d.merge(nm[[COL_TRACK, COL_FRAME, value_col]],
                            on=[COL_TRACK, COL_FRAME], how="left")
        if value_col not in d.columns:
            raise ValueError(f"Column '{value_col}' not found in table.")

    t_of, _ = _time_lookup(time_table)
    outcomes = _final_outcome_map(d)
    ev = str(event).lower().strip()
    outcome_for = {
        "mitosis": {OUTCOME_MITOSIS.lower()},
        "death": {OUTCOME_DEATH.lower(), OUTCOME_DEATH_OR_SENESCENCE.lower()},
        "senescence": {OUTCOME_SENESCENCE.lower(), OUTCOME_DEATH_OR_SENESCENCE.lower()},
        "exit": {OUTCOME_EXIT.lower()},
    }

    parts = []
    treat_start = None
    if ev == "treatment_start" or ev.startswith("phase:"):
        from . import treatment as treat_mod
        phases = treat_mod.phases_from_config(treatment_config)
        if ev.startswith("phase:"):
            target_phase = ev.split(":", 1)[1].strip().lower()
            hits = [p["start"] for p in phases if p["name"].lower() == target_phase]
            if hits:
                treat_start = int(min(hits))
            else:
                raise ValueError(f"Phase '{target_phase}' not found in treatment schedule.")
        elif phases:
            treat_start = int(min(p["start"] for p in phases))
        else:
            raise ValueError("No treatment start frame configured.")

    for tid, g in d.groupby(COL_TRACK):
        t0 = None
        if ev in outcome_for:
            if outcomes.get(int(tid), "none").lower() in outcome_for[ev]:
                t0 = int(g[COL_FRAME].max())
        elif ev == "birth":
            if COL_PARENT in g.columns and (g[COL_PARENT] > 0).any():
                t0 = int(g[COL_FRAME].min())
        elif ev == "treatment_start" or ev.startswith("phase:"):
            t0 = treat_start
        else:
            raise ValueError(f"Unknown event '{event}'. Choose from {EVENT_CHOICES}.")

        if t0 is None:
            continue
        sub = g[[COL_TRACK, COL_FRAME, value_col]].copy()
        sub["rel_frame"] = sub[COL_FRAME] - t0
        if t_of is not None and t0 in t_of:
            sub["rel_time"] = sub[COL_FRAME].map(t_of) - t_of[t0]
        else:
            sub["rel_time"] = sub["rel_frame"] * float(frame_interval)
        parts.append(sub)

    if not parts:
        return pd.DataFrame(columns=[COL_TRACK, COL_FRAME, value_col, "rel_frame", "rel_time"])
    return pd.concat(parts, ignore_index=True)


def event_aligned_figure(df: pd.DataFrame,
                         value_col: str,
                         event: str = "mitosis",
                         treatment_config: dict | None = None,
                         frame_interval: float = 1.0,
                         time_table: pd.DataFrame | None = None,
                         mask: np.ndarray | None = None,
                         max_tracks: int = 80):
    """Plot individual trajectories + median & IQR aligned at ``t = 0`` for an event."""
    aligned = align_to_event(df, value_col, event=event,
                             treatment_config=treatment_config,
                             frame_interval=frame_interval,
                             time_table=time_table, mask=mask)
    aligned = aligned.dropna(subset=[value_col, "rel_time"])
    if aligned.empty:
        raise ValueError(f"No tracks match event '{event}' with finite '{value_col}'.")

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    tids = aligned[COL_TRACK].unique()
    shown = tids[:max_tracks] if max_tracks else tids
    for tid in shown:
        g = aligned[aligned[COL_TRACK] == tid].sort_values("rel_time")
        ln, = ax.plot(g["rel_time"], g[value_col], color="#4C72B0",
                      alpha=0.22, linewidth=0.9)
        ln.set_gid(f"track {int(tid)}")

    # Population median & IQR by relative frame
    agg = aligned.groupby("rel_frame").agg(
        rel_time=("rel_time", "median"),
        med=(value_col, "median"),
        q25=(value_col, lambda s: float(np.nanpercentile(s, 25))),
        q75=(value_col, lambda s: float(np.nanpercentile(s, 75))),
        n=(value_col, "count"),
    ).sort_values("rel_time")
    ax.fill_between(agg["rel_time"], agg["q25"], agg["q75"],
                    color="#C44E52", alpha=0.22, label="IQR (25th-75th pct)")
    ax.plot(agg["rel_time"], agg["med"], color="#C44E52", linewidth=2.5,
            label=f"Median (n={len(tids)} tracks)")
    ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.3,
               label=f"t = 0 ({event})")

    unit = "h" if (time_table is not None and not time_table.empty) else (
        "min" if frame_interval != 1.0 else "frames")
    ax.set_xlabel(f"Time relative to {event} ({unit})")
    ax.set_ylabel(value_col)
    ax.set_title(f"Event-aligned trajectory: {value_col} around {event}",
                 fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8.5, framealpha=0.9)
    return fig


# ---------------------------------------------------------------------------
# Fluorescence Dynamics: Pulse Detection & Explicit Nuclear Foci Counting
# ---------------------------------------------------------------------------
def detect_pulses(df: pd.DataFrame,
                  value_col: str,
                  prominence: float | None = None,
                  min_distance: int = 2,
                  frame_interval: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Detect signaling pulses/peaks per track (e.g. ERK-KTR C/N bursts).

    When ``prominence`` is None, uses a robust global threshold of
    ``1.0 * MAD`` of finite values across the dataset (minimum 1e-6).

    Returns ``(peaks_df, summary_df)``.
    """
    d = _clean_tracks(df)
    peak_cols = [COL_TRACK, "peak_frame", "peak_value", "prominence", "width_frames"]
    sum_cols = [COL_TRACK, "n_pulses", "pulse_freq", "mean_amplitude",
                "mean_prominence", "mean_width"]
    if d.empty or value_col not in d.columns:
        return pd.DataFrame(columns=peak_cols), pd.DataFrame(columns=sum_cols)

    all_v = _finite(d[value_col])
    if all_v.size < 3:
        return pd.DataFrame(columns=peak_cols), pd.DataFrame(columns=sum_cols)
    if prominence is None:
        med = float(np.median(all_v))
        mad = 1.4826 * float(np.median(np.abs(all_v - med)))
        prominence = max(mad if mad > 1e-9 else float(np.std(all_v)) * 0.5, 1e-6)

    peak_rows = []
    sum_rows = []
    for tid, g in d.groupby(COL_TRACK):
        sub = g.dropna(subset=[value_col]).sort_values(COL_FRAME)
        vals = sub[value_col].to_numpy(dtype=float)
        frs = sub[COL_FRAME].to_numpy(dtype=int)
        span = ((frs[-1] - frs[0] + 1) * float(frame_interval)) if frs.size else 0.0
        if vals.size < 3:
            sum_rows.append({
                COL_TRACK: int(tid), "n_pulses": 0, "pulse_freq": 0.0,
                "mean_amplitude": np.nan, "mean_prominence": np.nan, "mean_width": np.nan,
            })
            continue
        idx, props = find_peaks(vals, prominence=float(prominence),
                                distance=max(1, int(min_distance)))
        widths = peak_widths(vals, idx, rel_height=0.5)[0] if idx.size else np.array([])
        proms = props.get("prominences", np.zeros(idx.size))
        for k, pi in enumerate(idx):
            peak_rows.append({
                COL_TRACK: int(tid),
                "peak_frame": int(frs[pi]),
                "peak_value": float(vals[pi]),
                "prominence": float(proms[k]),
                "width_frames": float(widths[k]) if k < widths.size else np.nan,
            })
        sum_rows.append({
            COL_TRACK: int(tid),
            "n_pulses": int(idx.size),
            "pulse_freq": float(idx.size / span) if span > 0 else 0.0,
            "mean_amplitude": float(np.mean(vals[idx])) if idx.size else np.nan,
            "mean_prominence": float(np.mean(proms)) if idx.size else np.nan,
            "mean_width": float(np.mean(widths)) if widths.size else np.nan,
        })
    return (pd.DataFrame(peak_rows, columns=peak_cols),
            pd.DataFrame(sum_rows, columns=sum_cols))


def count_nuclear_foci(channel_stack: np.ndarray,
                       mask: np.ndarray,
                       channel_name: str = "ch",
                       min_sigma: float = 1.0,
                       max_sigma: float = 3.0,
                       num_sigma: int = 4,
                       threshold_sigma: float = 3.0,
                       subtract_background: bool = True,
                       background_mode: str = "far_from_cells") -> pd.DataFrame:
    """Count explicit bright nuclear foci (e.g. 53BP1 / gamma-H2AX) via LoG.

    Runs inside each nucleus's bounding box (via ``fluorescence.label_bboxes``)
    and keeps only blobs whose centre falls inside the nuclear mask AND whose
    peak intensity exceeds ``nucleus_median + threshold_sigma * nucleus_MAD``.
    """
    cols = ["frame", "track_id", f"{channel_name}_foci_count",
            f"{channel_name}_foci_mean_intensity", f"{channel_name}_foci_area_frac"]
    if channel_stack is None or mask is None:
        return pd.DataFrame(columns=cols)

    rows = []
    T = mask.shape[0]
    for f in range(T):
        lab = np.asarray(mask[f])
        ch = np.asarray(channel_stack[f], dtype=float)
        if subtract_background:
            if background_mode == "image_min":
                bg = fluorescence.background_image_min(ch)
            elif background_mode == "non_cell_median":
                bg = fluorescence.background_per_frame(ch, lab)
            else:
                bg, _ = fluorescence.background_far_from_cells(ch, lab)
            ch = np.clip(ch - bg, 0.0, None)
        H, W = lab.shape
        for tid, (y0, y1, x0, x1) in fluorescence.label_bboxes(lab).items():
            if is_quarantined_id(tid):
                continue
            pad = int(np.ceil(max_sigma * 2)) + 1
            sy = slice(max(0, y0 - pad), min(H, y1 + pad))
            sx = slice(max(0, x0 - pad), min(W, x1 + pad))
            nuc = (lab[sy, sx] == int(tid))
            area = int(nuc.sum())
            if area < 9:
                rows.append({
                    "frame": int(f), "track_id": int(tid),
                    f"{channel_name}_foci_count": 0,
                    f"{channel_name}_foci_mean_intensity": np.nan,
                    f"{channel_name}_foci_area_frac": 0.0,
                })
                continue
            vals = ch[sy, sx][nuc]
            med = float(np.median(vals))
            mad = 1.4826 * float(np.median(np.abs(vals - med)))
            noise = mad if mad > 1e-9 else float(np.std(vals))
            # Zero outside nucleus and subtract nuclear diffuse baseline so LoG
            # fires on puncta rather than the nucleus border.
            patch = np.where(nuc, np.clip(ch[sy, sx] - med, 0.0, None), 0.0)
            pmax = float(patch.max())
            if pmax <= 0 or noise <= 0:
                blobs = np.empty((0, 3))
            else:
                norm = patch / pmax
                rel_thr = max(0.05, min(0.95, (threshold_sigma * noise) / pmax * 0.35))
                blobs = blob_log(norm, min_sigma=min_sigma, max_sigma=max_sigma,
                                 num_sigma=num_sigma, threshold=rel_thr)
            kept_int = []
            foci_px = 0.0
            peak_floor = med + threshold_sigma * noise
            for by, bx, sig in blobs:
                iy, ix = int(round(by)), int(round(bx))
                if 0 <= iy < nuc.shape[0] and 0 <= ix < nuc.shape[1] and nuc[iy, ix]:
                    val = float(ch[sy, sx][iy, ix])
                    if val >= peak_floor:
                        kept_int.append(val)
                        foci_px += float(np.pi * (np.sqrt(2.0) * sig) ** 2)
            rows.append({
                "frame": int(f),
                "track_id": int(tid),
                f"{channel_name}_foci_count": int(len(kept_int)),
                f"{channel_name}_foci_mean_intensity": (
                    float(np.mean(kept_int)) if kept_int else np.nan),
                f"{channel_name}_foci_area_frac": float(min(1.0, foci_px / area)),
            })
    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------------------
# Competing Risks: Aalen-Johansen Cumulative Incidence Functions (CIF)
# ---------------------------------------------------------------------------
_CIF_COLORS = {
    OUTCOME_MITOSIS: "#C44E52",
    OUTCOME_DEATH: "#2b2b2b",
    OUTCOME_SENESCENCE: "#8172B3",
    OUTCOME_EXIT: "#4C72B0",
}


def competing_risks_cif(df: pd.DataFrame,
                        events: tuple[str, ...] = (OUTCOME_DEATH, OUTCOME_MITOSIS, OUTCOME_SENESCENCE),
                        frame_interval: float = 1.0,
                        time_table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Aalen-Johansen Cumulative Incidence Functions (CIF) for competing fates.

    Unlike single-event Kaplan-Meier (which treats competing terminal fates as
    right-censored and therefore overestimates cumulative probability), Aalen-
    Johansen tracks the overall event-free survival ``S(t-)`` across ALL
    competing events and accumulates each cause ``k`` as:
        ``CIF_k(t) = sum_{t_i <= t} S(t_i-) * (d_{k,i} / n_i)``
    where ``Exit`` / ``none`` / ``Ambiguous`` remain true right-censoring.
    Legacy ``Death/Senescence`` rows are mapped to ``Death`` when present.
    """
    d = _clean_tracks(df)
    ev_list = list(events)
    cols = ["time", "n_risk", "event_free_survival"] + [f"cif_{e}" for e in ev_list]
    if d.empty:
        return pd.DataFrame(columns=cols)

    t_of, modal_h = _time_lookup(time_table)
    lower_to_canon = {e.lower(): e for e in ev_list}
    if OUTCOME_DEATH.lower() in lower_to_canon:
        lower_to_canon[OUTCOME_DEATH_OR_SENESCENCE.lower()] = lower_to_canon[OUTCOME_DEATH.lower()]

    durations, causes = [], []
    for _tid, g in d.groupby(COL_TRACK):
        fr = g[COL_FRAME].to_numpy(dtype=float)
        first, last = int(fr.min()), int(fr.max())
        if t_of is not None:
            span = t_of.get(last, np.nan) - t_of.get(first, np.nan)
            dur = span + (modal_h if np.isfinite(modal_h) else 0.0)
        else:
            dur = (last - first + 1) * float(frame_interval)
        outs = [str(v) for v in g[COL_OUTCOME]
                if str(v) not in ("", "nan", "None", "Unknown")] if COL_OUTCOME in g else []
        oc = outs[0] if outs else "none"
        cause = lower_to_canon.get(oc.lower(), "")
        if np.isfinite(dur) and dur >= 0:
            durations.append(float(dur))
            causes.append(cause)

    t = np.asarray(durations, dtype=float)
    c = np.asarray(causes, dtype=object)
    if t.size == 0:
        return pd.DataFrame(columns=cols)

    uniq = np.sort(np.unique(t))
    s_prev = 1.0
    cif = {e: 0.0 for e in ev_list}
    rows = [{"time": 0.0, "n_risk": int(t.size), "event_free_survival": 1.0,
             **{f"cif_{e}": 0.0 for e in ev_list}}]
    for ti in uniq:
        at_risk = int(np.sum(t >= ti))
        at_t = (t == ti)
        d_total = 0
        if at_risk > 0:
            for e in ev_list:
                d_k = int(np.sum(at_t & (c == e)))
                if d_k > 0:
                    cif[e] += s_prev * (d_k / at_risk)
                    d_total += d_k
            if d_total > 0:
                s_prev *= (1.0 - d_total / at_risk)
        rows.append({
            "time": float(ti), "n_risk": at_risk,
            "event_free_survival": float(s_prev),
            **{f"cif_{e}": float(cif[e]) for e in ev_list},
        })
    return pd.DataFrame(rows, columns=cols)


def competing_risks_figure(df: pd.DataFrame,
                           events: tuple[str, ...] = (OUTCOME_DEATH, OUTCOME_MITOSIS, OUTCOME_SENESCENCE),
                           frame_interval: float = 1.0,
                           time_table: pd.DataFrame | None = None,
                           title: str | None = None):
    """Plot Aalen-Johansen Cumulative Incidence curves for competing fates."""
    tbl = competing_risks_cif(df, events=events, frame_interval=frame_interval,
                              time_table=time_table)
    if tbl.empty:
        raise ValueError("No valid tracks for competing risks analysis.")
    fig, ax = plt.subplots(figsize=(9.0, 5.5))
    palette = plt.get_cmap("tab10")
    for idx, e in enumerate(events):
        col = f"cif_{e}"
        if col not in tbl.columns:
            continue
        color = _CIF_COLORS.get(e, palette(idx % 10))
        final_p = float(tbl[col].iloc[-1]) * 100.0
        ax.step(tbl["time"], tbl[col], where="post", linewidth=2.2,
                color=color, label=f"{e} (final {final_p:.1f}%)")
    ax.step(tbl["time"], tbl["event_free_survival"], where="post",
            linewidth=1.5, linestyle="--", color="#888888",
            label=f"Event-free ({float(tbl['event_free_survival'].iloc[-1]) * 100:.1f}%)")

    unit = "h" if (time_table is not None and not time_table.empty) else (
        "min" if frame_interval != 1.0 else "frames")
    ax.set_title(title or "Competing risks — Aalen-Johansen cumulative incidence",
                 fontweight="bold")
    ax.set_xlabel(f"Time ({unit})")
    ax.set_ylabel("Cumulative probability")
    ax.set_ylim(-0.03, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8.5, framealpha=0.9)
    return fig


# ---------------------------------------------------------------------------
# Paired Phase-Transition Comparison (same cells crossing phase A -> phase B)
# ---------------------------------------------------------------------------
def paired_phase_comparison(df: pd.DataFrame,
                            value_col: str,
                            phase_a: str = TREAT_CONTROL,
                            phase_b: str = TREAT_TREATED,
                            agg: str = "median",
                            mask: np.ndarray | None = None) -> tuple[pd.DataFrame, dict]:
    """Within-cell paired comparison for tracks observed in BOTH ``phase_a`` and ``phase_b``."""
    d = _clean_tracks(df)
    cols = [COL_TRACK, phase_a, phase_b, "delta"]
    if d.empty or COL_TREATMENT not in d.columns:
        return pd.DataFrame(columns=cols), compare_two_groups([], [], paired=True)
    if value_col not in d.columns:
        if value_col in analysis.MORPHOMETRY_COLS and mask is not None:
            nm = analysis.nuclear_morphometry(mask)
            if not nm.empty:
                nm = nm.rename(columns={"track_id": COL_TRACK, "frame": COL_FRAME})
                d = d.merge(nm[[COL_TRACK, COL_FRAME, value_col]],
                            on=[COL_TRACK, COL_FRAME], how="left")
        if value_col not in d.columns:
            raise ValueError(f"Column '{value_col}' not found in table.")

    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna(subset=[value_col])
    sub = d[d[COL_TREATMENT].astype(str).isin([phase_a, phase_b])]
    if sub.empty:
        return pd.DataFrame(columns=cols), compare_two_groups([], [], paired=True)

    fn = "mean" if agg == "mean" else "median"
    piv = sub.pivot_table(index=COL_TRACK, columns=COL_TREATMENT,
                          values=value_col, aggfunc=fn)
    if phase_a not in piv.columns or phase_b not in piv.columns:
        return pd.DataFrame(columns=cols), compare_two_groups([], [], paired=True)
    piv = piv[[phase_a, phase_b]].dropna().reset_index()
    piv["delta"] = piv[phase_b] - piv[phase_a]
    stat = compare_two_groups(piv[phase_a].to_numpy(dtype=float),
                              piv[phase_b].to_numpy(dtype=float), paired=True)
    return piv, stat


def paired_phase_figure(df: pd.DataFrame,
                        value_col: str,
                        phase_a: str = TREAT_CONTROL,
                        phase_b: str = TREAT_TREATED,
                        agg: str = "median",
                        mask: np.ndarray | None = None):
    """Paired slopegraph of cells crossing ``phase_a`` -> ``phase_b`` + Wilcoxon test."""
    piv, stat = paired_phase_comparison(df, value_col, phase_a=phase_a,
                                        phase_b=phase_b, agg=agg, mask=mask)
    if piv.empty:
        raise ValueError(
            f"No tracks observed in both '{phase_a}' and '{phase_b}' with finite '{value_col}'.")

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    va = piv[phase_a].to_numpy(dtype=float)
    vb = piv[phase_b].to_numpy(dtype=float)
    tids = piv[COL_TRACK].to_numpy(dtype=int)

    for tid, ya, yb in zip(tids, va, vb):
        col = "#C44E52" if yb >= ya else "#4C72B0"
        ln, = ax.plot([0, 1], [ya, yb], "-o", color=col, alpha=0.45,
                      linewidth=1.3, markersize=4.5)
        ln.set_gid(f"track {int(tid)}")

    ax.plot([0, 1], [np.median(va), np.median(vb)], "-s", color="black",
            linewidth=2.6, markersize=7, zorder=5, label="Median")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{phase_a}\n(med={np.median(va):.3g})",
                        f"{phase_b}\n(med={np.median(vb):.3g})"])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylabel(f"{value_col} (per-cell {agg})")
    ax.set_title(f"Paired phase transition ({phase_a} -> {phase_b}, n={len(piv)} cells)",
                 fontweight="bold")
    pstr = format_pvalue(stat["pvalue"])
    dstr = f", δ={stat['effect_size']:+.2f}" if np.isfinite(stat["effect_size"]) else ""
    ax.text(0.03, 0.96, f"Wilcoxon paired: {pstr}{dstr}",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="#cccccc", alpha=0.9))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)
    return fig


# ---------------------------------------------------------------------------
# Pulse Detection Visualization
# ---------------------------------------------------------------------------
def pulse_detection_figure(df: pd.DataFrame,
                           value_col: str,
                           track_id: int | None = None,
                           prominence: float | None = None,
                           min_distance: int = 2,
                           frame_interval: float = 1.0):
    """2-panel pulse plot: selected (or top-pulsing) trace with peaks + population counts."""
    peaks, summ = detect_pulses(df, value_col, prominence=prominence,
                                min_distance=min_distance,
                                frame_interval=frame_interval)
    if summ.empty:
        raise ValueError(f"No valid tracks with finite '{value_col}' for pulse detection.")

    d = _clean_tracks(df)
    if track_id is not None and int(track_id) in set(summ[COL_TRACK]):
        focus_tid = int(track_id)
    else:
        focus_tid = int(summ.sort_values(["n_pulses", COL_TRACK],
                                         ascending=[False, True])[COL_TRACK].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))

    # Left: trace of focus_tid with detected peak markers
    sub = d[d[COL_TRACK] == focus_tid].dropna(subset=[value_col]).sort_values(COL_FRAME)
    ln, = axes[0].plot(sub[COL_FRAME], sub[value_col], "-o", color="#4C72B0",
                       linewidth=1.8, markersize=3.5, label=f"Track {focus_tid}")
    ln.set_gid(f"track {focus_tid}")
    pk = peaks[peaks[COL_TRACK] == focus_tid]
    if not pk.empty:
        axes[0].scatter(pk["peak_frame"], pk["peak_value"], color="#C44E52",
                        marker="*", s=130, zorder=5,
                        label=f"Detected pulses (n={len(pk)})")
    axes[0].set_xlabel("Frame")
    axes[0].set_ylabel(value_col)
    axes[0].set_title(f"Signal pulses — Track {focus_tid}", fontweight="bold")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="best", fontsize=8.5)

    # Right: distribution of pulse counts across all tracks
    counts = summ["n_pulses"].value_counts().sort_index()
    axes[1].bar(counts.index.astype(str), counts.values, color="#55A868")
    for i, v in enumerate(counts.values):
        axes[1].text(i, v, str(int(v)), ha="center", va="bottom", fontweight="bold")
    axes[1].set_xlabel("Pulses per track")
    axes[1].set_ylabel("Number of tracks")
    axes[1].set_title(f"Population pulse count (n={len(summ)} tracks, total={int(summ['n_pulses'].sum())})",
                      fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    return fig
