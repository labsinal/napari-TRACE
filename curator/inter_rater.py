"""
Inter-rater agreement between two curated sessions of the same movie.

Computes defensible metrics for the Methods section of a paper:
  * Cohen's kappa and percent agreement on final track outcomes;
  * Confusion matrix across outcomes;
  * Division detection Precision, Recall, and F1 (matching mother ID and
    division frame within a configurable tolerance);
  * Parent-link (lineage) concordance across shared tracks.

Pure pandas / numpy (no Qt imports).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import data_io, io_adapters
from .config import COL_FRAME, COL_OUTCOME, COL_PARENT, COL_TRACK, is_quarantined_id


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    d = df.dropna(subset=[COL_TRACK, COL_FRAME]).copy()
    d[COL_TRACK] = d[COL_TRACK].astype(int)
    d = d[(d[COL_TRACK] > 0) & (~d[COL_TRACK].map(is_quarantined_id))]
    d[COL_FRAME] = d[COL_FRAME].astype(int)
    return d.sort_values([COL_TRACK, COL_FRAME])


def _outcomes_per_track(df: pd.DataFrame) -> dict[int, str]:
    out: dict[int, str] = {}
    if COL_OUTCOME not in df.columns:
        return {int(t): "none" for t in df[COL_TRACK].unique()}
    for tid, g in df.groupby(COL_TRACK):
        vals = [str(v) for v in g[COL_OUTCOME]
                if str(v) not in ("", "nan", "None", "Unknown")]
        out[int(tid)] = vals[0] if vals else "none"
    return out


def _parents_per_track(df: pd.DataFrame) -> dict[int, int]:
    out: dict[int, int] = {}
    if COL_PARENT not in df.columns:
        return {int(t): -1 for t in df[COL_TRACK].unique()}
    for tid, g in df.groupby(COL_TRACK):
        ps = g.loc[g[COL_PARENT] > 0, COL_PARENT]
        out[int(tid)] = int(ps.iloc[0]) if not ps.empty else -1
    return out


def _division_events(df: pd.DataFrame) -> dict[int, int]:
    """{mother_id: division_frame} where division_frame is earliest daughter's birth."""
    if COL_PARENT not in df.columns:
        return {}
    links = df[df[COL_PARENT] > 0]
    if links.empty:
        return {}
    birth = links.groupby(COL_TRACK)[COL_FRAME].min()
    mother = links.groupby(COL_TRACK)[COL_PARENT].first().astype(int)
    div = birth.groupby(mother).min()
    return {int(m): int(f) for m, f in div.items()}


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> tuple[float, float, pd.DataFrame]:
    """Cohen's kappa, raw percent agreement, and confusion matrix."""
    n = len(labels_a)
    if n == 0 or len(labels_b) != n:
        return float("nan"), float("nan"), pd.DataFrame()
    cats = sorted(set(labels_a) | set(labels_b))
    idx = {c: i for i, c in enumerate(cats)}
    cm = np.zeros((len(cats), len(cats)), dtype=int)
    for a, b in zip(labels_a, labels_b):
        cm[idx[a], idx[b]] += 1
    p_o = float(np.trace(cm)) / n
    row_m = cm.sum(axis=1) / n
    col_m = cm.sum(axis=0) / n
    p_e = float(np.sum(row_m * col_m))
    if abs(1.0 - p_e) <= 1e-12:
        kappa = 1.0 if p_o >= 1.0 - 1e-12 else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)
    cm_df = pd.DataFrame(cm, index=cats, columns=cats)
    cm_df.index.name = "rater_a"
    cm_df.columns.name = "rater_b"
    return float(kappa), float(p_o), cm_df


def compare_curations(df_a: pd.DataFrame, df_b: pd.DataFrame,
                      frame_tol: int = 2) -> dict:
    """Compare two curated tables of the same movie.

    Returns a dict containing track overlap, outcome Cohen's kappa, confusion
    matrix, parent-link concordance, and division detection F1.
    """
    a = _clean_df(df_a)
    b = _clean_df(df_b)
    tracks_a = set(a[COL_TRACK].unique().tolist())
    tracks_b = set(b[COL_TRACK].unique().tolist())
    shared = sorted(tracks_a & tracks_b)
    union = tracks_a | tracks_b

    oc_a = _outcomes_per_track(a)
    oc_b = _outcomes_per_track(b)
    la = [oc_a[t] for t in shared]
    lb = [oc_b[t] for t in shared]
    kappa, pct_agree, cm = cohens_kappa(la, lb)

    # Lineage parent concordance on shared tracks
    p_a = _parents_per_track(a)
    p_b = _parents_per_track(b)
    parent_matches = sum(1 for t in shared if p_a[t] == p_b[t])
    parent_concordance = (parent_matches / len(shared)) if shared else float("nan")

    # Division events: match by mother ID with division frame within frame_tol
    div_a = _division_events(a)
    div_b = _division_events(b)
    tp = sum(1 for m, fa in div_a.items()
             if m in div_b and abs(fa - div_b[m]) <= int(frame_tol))
    fp = len(div_a) - tp
    fn = len(div_b) - tp
    prec = tp / (tp + fp) if (tp + fp) else (1.0 if fn == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) else (1.0 if fp == 0 else 0.0)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    disagreements = [
        {"track_id": t, "outcome_a": oc_a[t], "outcome_b": oc_b[t],
         "parent_a": p_a[t], "parent_b": p_b[t]}
        for t in shared if oc_a[t] != oc_b[t] or p_a[t] != p_b[t]
    ]

    return {
        "n_tracks_a": len(tracks_a),
        "n_tracks_b": len(tracks_b),
        "n_shared_tracks": len(shared),
        "track_jaccard": (len(shared) / len(union)) if union else float("nan"),
        "outcome_kappa": kappa,
        "outcome_agreement": pct_agree,
        "outcome_confusion": cm,
        "parent_concordance": parent_concordance,
        "divisions_a": len(div_a),
        "divisions_b": len(div_b),
        "division_tp": tp,
        "division_precision": prec,
        "division_recall": rec,
        "division_f1": f1,
        "disagreements": disagreements,
    }


def _load_curated_csv(path_or_folder: str) -> pd.DataFrame:
    if os.path.isfile(path_or_folder):
        return io_adapters.load_table_any(path_or_folder)
    cur_csv, _ = data_io.existing_curated(path_or_folder)
    if cur_csv and os.path.exists(cur_csv):
        return io_adapters.load_table_any(cur_csv)
    csv_path, *_ = io_adapters.resolve_paths(path_or_folder)
    if csv_path and os.path.exists(csv_path):
        return io_adapters.load_table_any(csv_path)
    raise FileNotFoundError(f"No tracking CSV found in '{path_or_folder}'.")


def compare_folders(folder_a: str, folder_b: str, frame_tol: int = 2) -> dict:
    """Compare two curated session folders (or CSV paths)."""
    return compare_curations(_load_curated_csv(folder_a),
                             _load_curated_csv(folder_b),
                             frame_tol=frame_tol)


def format_report(res: dict) -> str:
    """Human-readable summary suitable for logs or a paper's Methods section."""
    lines = [
        f"Shared tracks: {res['n_shared_tracks']} "
        f"(A={res['n_tracks_a']}, B={res['n_tracks_b']}, Jaccard={res['track_jaccard']:.3f})",
        f"Outcome agreement: {res['outcome_agreement'] * 100:.1f}% "
        f"(Cohen's kappa = {res['outcome_kappa']:.3f})",
        f"Parent-link concordance: {res['parent_concordance'] * 100:.1f}%",
        f"Divisions (A={res['divisions_a']}, B={res['divisions_b']}): "
        f"TP={res['division_tp']}, Precision={res['division_precision']:.3f}, "
        f"Recall={res['division_recall']:.3f}, F1={res['division_f1']:.3f}",
        f"Total disagreements: {len(res['disagreements'])}",
    ]
    return "\n".join(lines)
