"""
Cell (whole-cell / cytoplasm) mask: pairing with nuclei, relabelling, CII.

The cell mask is an UNTRACKED per-frame segmentation that covers the whole cell
(the nucleus lies inside it). It has no identity of its own: a cell takes the
track_id of the nucleus it holds. Pairing is therefore a pure function of the
two stacks and is recomputed whenever it is needed (save, review), never stored
as state -- so nucleus curation ops (merge, swap, delete...) need not know the
cell mask exists, and a repainted cell can never carry a stale pairing.

Pairing rule (per frame). For each nucleus, the cell label covering the largest
fraction of its pixels; it qualifies if that fraction >= ``min_frac``. A cell
claimed by two or more qualifying nuclei is a CONFLICT: none of them gets it
(mitosis between anaphase and cytokinesis, a binucleated cell, or two cells the
segmenter fused) and the case goes to manual review. ``min_frac`` is a free
choice: it is recorded at save and should be swept before areas go to a meeting.

Nothing here imports Qt or napari.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PAIRED, CONFLICT, UNPAIRED = "paired", "conflict", "unpaired"

# Unpaired / conflict / orphan cells are moved here on save so they can never
# collide with a track_id (normal IDs < 1e9, quarantine < 1.5e9, resequencing
# < 3e9). Re-assigned 1..k per frame on every save, so it never overflows uint32.
CELL_UNPAIRED_BASE = 3_500_000_000

CELL_COLS = ["cell_label", "pair_status", "cell_area_px", "cyto_area_px",
             "cell_perimeter", "cell_aspect", "cell_area_box",
             "cell_radius_ratio", "cell_roundness", "cell_cii",
             # bias-free variants, next to the originals (analysis.nma_descriptors)
             "cell_roundness_crofton", "cell_area_box_rot",
             "cell_cii_crofton", "cell_cii_rot", "cell_cii_rot_crofton"]


def pair_frame(nuc_plane, cell_plane, min_frac=0.5):
    """Pair the nuclei of one frame with cells.

    Returns ``(pairs, orphans)``: ``pairs`` maps nucleus id -> (cell_label,
    status); for "unpaired" cell_label is 0, for "conflict" it is the contested
    cell (so the review can point at it). ``orphans`` is the sorted list of cell
    labels holding no qualifying nucleus.
    """
    nuc = np.asarray(nuc_plane).ravel()
    cel = np.asarray(cell_plane).ravel()
    # Only real track IDs are nuclei: quarantined / resequencing labels (>= 1e9)
    # left the table, so they must not claim a cell or create a conflict.
    from .config import NORMAL_ID_MAX
    sel = (nuc > 0) & (nuc < NORMAL_ID_MAX)
    n_ids, n_area = np.unique(nuc[sel], return_counts=True)
    if n_ids.size == 0:
        cells = np.unique(cel[cel > 0])
        return {}, [int(c) for c in cells]
    # One 1-D key per (nucleus, cell) pixel pair: much faster than unique(axis=1).
    key = (nuc[sel].astype(np.uint64) << np.uint64(32)) | cel[sel].astype(np.uint64)
    pair_keys, pair_cnt = np.unique(key, return_counts=True)
    pair_n = (pair_keys >> np.uint64(32)).tolist()
    pair_c = (pair_keys & np.uint64(0xFFFFFFFF)).tolist()
    area_of = dict(zip(n_ids.tolist(), n_area.tolist()))
    best = {}                                   # nucleus -> (count, cell)
    for n, c, k in zip(pair_n, pair_c, pair_cnt.tolist()):
        if c > 0 and k > best.get(n, (0, 0))[0]:
            best[n] = (k, c)
    claimed = {}                                # cell -> [nuclei]
    pairs = {}
    for n in n_ids.tolist():
        k, c = best.get(n, (0, 0))
        if c and k / area_of[n] >= min_frac:
            claimed.setdefault(c, []).append(n)
        else:
            pairs[int(n)] = (0, UNPAIRED)
    for c, ns in claimed.items():
        status = PAIRED if len(ns) == 1 else CONFLICT
        for n in ns:
            pairs[int(n)] = (int(c), status)
    all_cells = np.unique(cel[cel > 0]).tolist()
    orphans = [int(c) for c in all_cells if c not in claimed]
    return pairs, orphans


def pair_stack(nuc_stack, cell_stack, min_frac=0.5):
    """Pair every frame. Returns ``(pairs_df, orphans_df)``.

    pairs_df: frame, track_id, cell_label, pair_status (one row per nucleus).
    orphans_df: frame, cell_label (cells holding no qualifying nucleus).
    """
    rows, orows = [], []
    for f in range(min(len(nuc_stack), len(cell_stack))):
        pairs, orphans = pair_frame(nuc_stack[f], cell_stack[f], min_frac)
        rows += [(f, n, c, s) for n, (c, s) in pairs.items()]
        orows += [(f, c) for c in orphans]
    return (pd.DataFrame(rows, columns=["frame", "track_id", "cell_label", "pair_status"]),
            pd.DataFrame(orows, columns=["frame", "cell_label"]))


def relabel_cells(nuc_stack, cell_stack, min_frac=0.5, return_maps=False):
    """Cell stack with each paired cell painted with its nucleus' track_id.

    Every other cell (orphan or contested) is kept, moved to
    CELL_UNPAIRED_BASE + 1..k within its frame. Nothing is deleted.
    With ``return_maps`` also returns, per frame, ``(old_ids, new_ids)``: the
    mapping is one-to-one, so ``undo_relabel`` can revert it without a copy.
    """
    out = np.zeros(np.shape(cell_stack), dtype=np.uint32)
    maps = []
    for f in range(len(cell_stack)):
        plane = np.asarray(cell_stack[f])
        pairs, _ = pair_frame(nuc_stack[f], plane, min_frac)
        to_track = {c: n for n, (c, s) in pairs.items() if s == PAIRED}
        uniq, inv = np.unique(plane, return_inverse=True)
        new = np.zeros(uniq.shape, dtype=np.uint32)
        k = 0
        for i, c in enumerate(uniq.tolist()):
            if c == 0:
                continue
            if c in to_track:
                new[i] = to_track[c]
            else:
                k += 1
                new[i] = CELL_UNPAIRED_BASE + k
        out[f] = new[inv.reshape(plane.shape)]
        maps.append((uniq.astype(np.uint32), new))
    return (out, maps) if return_maps else out


def undo_relabel(cell_stack, maps):
    """Put the original cell IDs back in place (inverse of ``relabel_cells``)."""
    for f, (old, new) in enumerate(maps):
        order = np.argsort(new)
        idx = np.searchsorted(new[order], cell_stack[f])
        cell_stack[f] = old[order][np.clip(idx, 0, len(new) - 1)]


def cell_table(nuc_stack, cell_stack, min_frac=0.5, relabelled=None):
    """Per (frame, track_id) pairing + whole-cell morphometry + CII.

    The CII (Cellular Irregularity Index, Quaiato de Oliveira et al. 2025, FEBS
    J, doi:10.1111/febs.70339; CellMorph spreadsheet column H) is
    ``Aspect - AreaBox + RadiusRatio + Roundness`` on raw values -- the same
    formula as the NII, so it reuses ``analysis.nuclear_morphometry`` on the
    relabelled cell mask. Same caveat: the bounding box is image-axis aligned,
    so cell_area_box (and the CII) partly follows the cell's orientation.

    Shape columns are filled only for "paired" rows; conflict/unpaired rows
    carry the status and NaN. cyto_area_px = cell pixels not covered by that
    nucleus. ``relabelled`` (the output of relabel_cells for the same inputs)
    can be passed to avoid computing it twice.
    """
    from . import analysis
    pairs, _ = pair_stack(nuc_stack, cell_stack, min_frac)
    if pairs.empty:
        return pd.DataFrame(columns=["frame", "track_id"] + CELL_COLS)
    relab = (relabel_cells(nuc_stack, cell_stack, min_frac)
             if relabelled is None else relabelled)
    from skimage.measure import regionprops
    rows = []
    for f in range(len(relab)):
        plane = np.where(relab[f] < CELL_UNPAIRED_BASE, relab[f], 0)
        if plane.any():
            rows += [{"frame": f, "track_id": int(r.label),
                      **analysis.nma_descriptors(r)} for r in regionprops(plane)]
    ren = {"area_px": "cell_area_px", "perimeter": "cell_perimeter",
           "aspect": "cell_aspect", "area_box": "cell_area_box",
           "radius_ratio": "cell_radius_ratio", "roundness": "cell_roundness",
           "nii": "cell_cii", "roundness_crofton": "cell_roundness_crofton",
           "area_box_rot": "cell_area_box_rot", "nii_crofton": "cell_cii_crofton",
           "nii_rot": "cell_cii_rot", "nii_rot_crofton": "cell_cii_rot_crofton"}
    m = pd.DataFrame(rows, columns=["frame", "track_id"] + list(ren))
    m = m.rename(columns=ren)
    overlap = []
    for f in range(len(relab)):
        n, r = np.asarray(nuc_stack[f]), relab[f]
        same = (n > 0) & (n == r)
        ids, cnt = np.unique(n[same], return_counts=True)
        overlap += [(f, int(i), int(k)) for i, k in zip(ids, cnt)]
    ov = pd.DataFrame(overlap, columns=["frame", "track_id", "_nuc_in_cell"])
    out = pairs.merge(m, on=["frame", "track_id"], how="left")
    out = out.merge(ov, on=["frame", "track_id"], how="left")
    out["cyto_area_px"] = out["cell_area_px"] - out["_nuc_in_cell"].fillna(0)
    return out[["frame", "track_id"] + CELL_COLS]


def paired_fraction_per_frame(pairs_df):
    """Fraction of nuclei paired in each frame (alignment check)."""
    if pairs_df.empty:
        return pd.Series(dtype=float)
    return pairs_df.groupby("frame")["pair_status"].apply(
        lambda s: float((s == PAIRED).mean()))


def near_division(df, track_ids, frame, window=3):
    """True if any of ``track_ids`` is within ``window`` frames of a linked division.

    A dividing cell covers both daughter nuclei until cytokinesis, so contested
    cells cluster around divisions; this lets the review tell them apart from
    segmentation fusions.
    """
    from .config import COL_TRACK, COL_FRAME, COL_PARENT
    if df is None or df.empty or COL_PARENT not in df.columns:
        return False
    ids = {int(t) for t in track_ids}
    d = df[df[COL_PARENT] > 0]
    births = d.groupby(COL_TRACK)[COL_FRAME].min()
    mothers = d.groupby(COL_TRACK)[COL_PARENT].first()
    for daughter, f0 in births.items():
        fam = {int(daughter), int(mothers[daughter])}
        if fam & ids and abs(int(f0) - int(frame)) <= window:
            return True
    return False
