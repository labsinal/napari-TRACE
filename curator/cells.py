"""
Cell (whole-cell / cytoplasm) mask: pairing with nuclei, relabelling, CII.

The cell mask is an UNTRACKED per-frame segmentation that covers the whole cell
(the nucleus lies inside it). It has no trajectory: a cell takes the smallest
track_id among the nuclei linked to it. The link nucleus -> cell lives in the
table (``cell_label`` and ``cell_link`` per frame and track): "auto" links are
recomputed from the two stacks on every pairing, "manual" links (set in the
cell <-> nuclei window) are kept as they are.

Pairing rule (per frame). For each nucleus, the cell label covering the largest
fraction of its pixels; it qualifies if that fraction >= ``min_frac``. A cell
with one nucleus is "paired"; with two or more it is "multinucleated" (a
binucleated cell, a division before cytokinesis, or two cells the segmenter
fused) and goes to the review list, but every nucleus is still linked to it.
``min_frac`` is a free choice: it is recorded at save and should be swept
before areas go to a meeting.

Nothing here imports Qt or napari.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PAIRED, MULTI, UNPAIRED = "paired", "multinucleated", "unpaired"
COL_CELL_LINK = "cell_link"          # "auto" | "manual", per (frame, track_id)

# Cells holding no nucleus (orphans) are moved here on pairing so they can never
# collide with a track_id (normal IDs < 1e9, quarantine < 1.5e9, resequencing
# < 3e9). Re-assigned 1..k per frame on every save, so it never overflows uint32.
CELL_UNPAIRED_BASE = 3_500_000_000

CELL_COLS = ["cell_label", "pair_status", "n_nuclei", "cell_area_px", "cyto_area_px",
             "cell_perimeter", "cell_aspect", "cell_area_box",
             "cell_radius_ratio", "cell_roundness", "cell_cii",
             # bias-free variants, next to the originals (analysis.nma_descriptors)
             "cell_roundness_crofton", "cell_area_box_rot",
             "cell_cii_crofton", "cell_cii_rot", "cell_cii_rot_crofton"]


def _best_cells(nuc, cel, min_frac):
    """{nucleus: raw cell label, or 0 below ``min_frac``} for every real nucleus."""
    from .config import NORMAL_ID_MAX
    nuc, cel = nuc.ravel(), cel.ravel()
    # Only real track IDs are nuclei: quarantined / resequencing labels (>= 1e9)
    # left the table, so they must not claim a cell.
    sel = (nuc > 0) & (nuc < NORMAL_ID_MAX)
    n_ids, n_area = np.unique(nuc[sel], return_counts=True)
    if n_ids.size == 0:
        return {}
    # One 1-D key per (nucleus, cell) pixel pair: much faster than unique(axis=1).
    key = (nuc[sel].astype(np.uint64) << np.uint64(32)) | cel[sel].astype(np.uint64)
    pair_keys, pair_cnt = np.unique(key, return_counts=True)
    best = {}                                   # nucleus -> (count, cell)
    for n, c, k in zip((pair_keys >> np.uint64(32)).tolist(),
                       (pair_keys & np.uint64(0xFFFFFFFF)).tolist(), pair_cnt.tolist()):
        if c > 0 and k > best.get(n, (0, 0))[0]:
            best[n] = (k, c)
    out = {}
    for n, area in zip(n_ids.tolist(), n_area.tolist()):
        k, c = best.get(n, (0, 0))
        out[int(n)] = int(c) if c and k / area >= min_frac else 0
    return out


def link_frame(nuc_plane, cell_plane, min_frac=0.5, manual=None):
    """Link the nuclei of one frame to cells and name each cell.

    ``manual`` maps nucleus -> raw cell label of this plane (0 = no cell) and
    overrides the geometry; a label absent from the plane counts as 0. Returns
    ``(links, orphans, old_ids, new_ids)``: ``links`` maps nucleus ->
    (cell ID, status, n_nuclei) with cell ID = smallest linked track_id (0 when
    unpaired); ``orphans`` are the new IDs of cells holding no nucleus
    (CELL_UNPAIRED_BASE + 1..k); ``old_ids`` (sorted) -> ``new_ids`` is the
    one-to-one relabel of the plane.
    """
    cel = np.asarray(cell_plane)
    assign = _best_cells(np.asarray(nuc_plane), cel, min_frac)
    old = np.unique(cel).astype(np.uint32)
    present = set(old.tolist())
    for n, c in (manual or {}).items():
        if n in assign:                         # nucleus exists in this frame
            assign[n] = int(c) if int(c) in present else 0
    members = {}
    for n, c in assign.items():
        if c:
            members.setdefault(c, []).append(n)
    to_new = {c: min(ns) for c, ns in members.items()}
    new = np.zeros(old.shape, np.uint32)
    orphans, k = [], 0
    for i, c in enumerate(old.tolist()):
        if c == 0:
            continue
        if c in to_new:
            new[i] = to_new[c]
        else:
            k += 1
            new[i] = CELL_UNPAIRED_BASE + k
            orphans.append(int(new[i]))
    links = {}
    for n, c in assign.items():
        if c:
            m = len(members[c])
            links[n] = (to_new[c], PAIRED if m == 1 else MULTI, m)
        else:
            links[n] = (0, UNPAIRED, 0)
    return links, orphans, old, new


def link_cells(nuc_stack, cell_stack, min_frac=0.5, manual=None, in_place=False):
    """``link_frame`` over the movie. ``manual``: {(frame, track_id): cell label}.

    With ``in_place=True`` and a writable ``uint32`` ``cell_stack``, relabels
    frame-by-frame directly into ``cell_stack`` instead of allocating a second
    full-size ``uint32`` stack.

    Returns ``(relab, links, orphans, maps)``: the relabelled cell stack; links
    (frame, track_id, cell_label, pair_status, n_nuclei); orphans (frame,
    cell_label); per-frame ``(old_ids, new_ids)`` for ``undo_relabel``.
    """
    by_f = {}
    for (f, n), c in (manual or {}).items():
        by_f.setdefault(int(f), {})[int(n)] = int(c)
    can_inplace = (in_place and isinstance(cell_stack, np.ndarray)
                   and cell_stack.dtype == np.uint32 and cell_stack.flags.writeable)
    relab = cell_stack if can_inplace else np.zeros(np.shape(cell_stack), dtype=np.uint32)
    rows, orows, maps = [], [], []
    for f in range(len(cell_stack)):
        plane = np.asarray(cell_stack[f])
        links, orphans, old, new = link_frame(nuc_stack[f], plane, min_frac, by_f.get(f))
        relab[f] = new[np.searchsorted(old, plane)]
        rows += [(f, n, c, s, m) for n, (c, s, m) in links.items()]
        orows += [(f, c) for c in orphans]
        maps.append((old, new))
    return (relab,
            pd.DataFrame(rows, columns=["frame", "track_id", "cell_label",
                                        "pair_status", "n_nuclei"]),
            pd.DataFrame(orows, columns=["frame", "cell_label"]),
            maps)


def manual_links(df):
    """{(frame, track_id): cell_label} for the rows linked by hand."""
    from .config import COL_TRACK, COL_FRAME
    if df is None or COL_CELL_LINK not in df.columns or "cell_label" not in df.columns:
        return {}
    m = df[df[COL_CELL_LINK] == "manual"]
    return {(int(f), int(t)): int(c) for f, t, c in
            zip(m[COL_FRAME], m[COL_TRACK], m["cell_label"].fillna(0))}


def apply_links(df, links):
    """Write the links into the table; ``cell_link`` missing -> "auto"."""
    from .config import COL_TRACK, COL_FRAME
    out = df.drop(columns=[c for c in CELL_COLS if c in df.columns])
    out = out.merge(links.rename(columns={"frame": COL_FRAME, "track_id": COL_TRACK}),
                    on=[COL_TRACK, COL_FRAME], how="left")
    out["cell_label"] = out["cell_label"].fillna(0).astype(np.int64)
    if COL_CELL_LINK not in out.columns:
        out[COL_CELL_LINK] = "auto"
    out[COL_CELL_LINK] = out[COL_CELL_LINK].fillna("auto")
    return out


def nucleus_of_cell(df, frame, cell_label):
    """Track ID of the nucleus linked to a cell in one frame (0 if none).

    Used to Shift/Ctrl+click a cell: a multinucleated cell gives its smallest
    nucleus, which is also the cell's own ID. Before any pairing stored the
    links, a cell named after a nucleus present in that frame gives that nucleus.
    """
    from .config import COL_TRACK, COL_FRAME
    c = int(cell_label)
    if c <= 0 or c >= CELL_UNPAIRED_BASE:
        return 0
    here = df[df[COL_FRAME] == int(frame)]
    if COL_CELL_LINK in df.columns and "cell_label" in df.columns:
        ids = here.loc[here["cell_label"] == c, COL_TRACK]
        return int(ids.min()) if len(ids) else 0
    return c if (here[COL_TRACK] == c).any() else 0


def links_dict(links):
    """{(frame, track_id): cell_label} from a links table (for fluorescence)."""
    return {(int(f), int(t)): int(c) for f, t, c in
            zip(links["frame"], links["track_id"], links["cell_label"])}


def relabel_cells(nuc_stack, cell_stack, min_frac=0.5, return_maps=False, manual=None):
    """Cell stack named after its nuclei (see ``link_cells``). Nothing is deleted.
    With ``return_maps`` also the per-frame maps for ``undo_relabel``."""
    relab, _, _, maps = link_cells(nuc_stack, cell_stack, min_frac, manual)
    return (relab, maps) if return_maps else relab


def undo_relabel(cell_stack, maps):
    """Put the original cell IDs back in place (inverse of ``relabel_cells``)."""
    for f, (old, new) in enumerate(maps):
        order = np.argsort(new)
        idx = np.searchsorted(new[order], cell_stack[f])
        cell_stack[f] = old[order][np.clip(idx, 0, len(new) - 1)]


def cell_table(relab, links, nuc_stack):
    """Per (frame, track_id) link + whole-cell morphometry + CII.

    The CII (Cellular Irregularity Index, Quaiato de Oliveira et al. 2025, FEBS
    J, doi:10.1111/febs.70339; CellMorph spreadsheet column H) is
    ``Aspect - AreaBox + RadiusRatio + Roundness`` on raw values -- the same
    formula as the NII, so it reuses ``analysis.nma_descriptors``. Same caveat:
    the axis-aligned bounding box partly follows the cell's orientation.

    Each cell is measured once and the values repeat on the row of every nucleus
    linked to it (``n_nuclei`` says how many); per-cell statistics must drop
    duplicates on (frame, cell_label). cyto_area_px = cell pixels covered by no
    nucleus. Unpaired rows carry NaN.
    """
    from . import analysis
    from skimage.measure import regionprops
    ren = {"area_px": "cell_area_px", "perimeter": "cell_perimeter",
           "aspect": "cell_aspect", "area_box": "cell_area_box",
           "radius_ratio": "cell_radius_ratio", "roundness": "cell_roundness",
           "nii": "cell_cii", "roundness_crofton": "cell_roundness_crofton",
           "area_box_rot": "cell_area_box_rot", "nii_crofton": "cell_cii_crofton",
           "nii_rot": "cell_cii_rot", "nii_rot_crofton": "cell_cii_rot_crofton"}
    rows, ov = [], []
    for f in range(len(relab)):
        plane = np.where(relab[f] < CELL_UNPAIRED_BASE, relab[f], 0)
        if not plane.any():
            continue
        rows += [{"frame": f, "cell_label": int(r.label), **analysis.nma_descriptors(r)}
                 for r in regionprops(plane)]
        ids, cnt = np.unique(plane[(plane > 0) & (np.asarray(nuc_stack[f]) > 0)],
                             return_counts=True)
        ov += [(f, int(i), int(k)) for i, k in zip(ids, cnt)]
    m = pd.DataFrame(rows, columns=["frame", "cell_label"] + list(ren)).rename(columns=ren)
    o = pd.DataFrame(ov, columns=["frame", "cell_label", "_nuc_px"])
    out = links.merge(m, on=["frame", "cell_label"], how="left")
    out = out.merge(o, on=["frame", "cell_label"], how="left")
    out["cyto_area_px"] = out["cell_area_px"] - out["_nuc_px"].fillna(0)
    return out[["frame", "track_id"] + CELL_COLS]


def paired_fraction_per_frame(pairs_df):
    """Fraction of nuclei linked to a cell in each frame (alignment check)."""
    if pairs_df.empty:
        return pd.Series(dtype=float)
    return pairs_df.groupby("frame")["pair_status"].apply(
        lambda s: float(s.isin([PAIRED, MULTI]).mean()))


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
