"""
Input adapters and file/stack resolution.

Provides translator functions that convert common external formats
(Cell Tracking Challenge, TrackMate) onto the internal schema, so the rest
of the program never sees foreign conventions.

Also hosts the folder/stack discovery helpers (formerly resolve_paths and the
TIF-folder stacking utilities).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import tifffile

from . import config
from .config import (
    COL_TRACK, COL_FRAME, COL_X, COL_Y, COL_OUTCOME, COL_PARENT,
    COLUMN_CANDIDATES, OUTCOME_CANDIDATES, PARENT_CANDIDATES,
)


# ---------------------------------------------------------------------------
# Column mapping helpers
# ---------------------------------------------------------------------------
def best_guess(columns, candidates):
    """Return the first candidate present in *columns* (case-insensitive)."""
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def default_mapping(columns):
    """Best-guess source column for each internal target column."""
    return {target: best_guess(columns, cands)
            for target, cands in COLUMN_CANDIDATES.items()}


def detect_existing_lineage(df_columns):
    """Return (outcome_col, parent_col) found in df_columns, or None each."""
    cols_lower = {c.lower(): c for c in df_columns}

    def find(cands):
        for c in cands:
            if c in df_columns:
                return c
            if c.lower() in cols_lower:
                return cols_lower[c.lower()]
        return None

    return find(OUTCOME_CANDIDATES), find(PARENT_CANDIDATES)


def standardize_columns(df, column_map):
    """Rename mapped source columns onto the internal schema and coerce numerics."""
    for canonical, source in column_map.items():
        if source and source != canonical and canonical in df.columns:
            df = df.drop(columns=[canonical])
    rename = {src: tgt for tgt, src in column_map.items()
              if src and src in df.columns and src != tgt}
    df = df.rename(columns=rename)
    for col in (COL_TRACK, COL_FRAME, COL_X, COL_Y):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Format adapters
# ---------------------------------------------------------------------------
def detect_format(columns) -> str:
    """Heuristically name the input format: 'trackmate', 'ctc' or 'generic'."""
    cset = {c.lower() for c in columns}
    if {"track_id", "spot_id"} <= cset or {"position_x", "position_t"} <= cset:
        return "trackmate"
    # CTC res_track.txt has no header; the man_track / acTIWS exports use these.
    if {"l", "b", "e", "p"} <= cset or {"label", "begin", "end", "parent"} <= cset:
        return "ctc"
    return "generic"


def adapt_trackmate(df: pd.DataFrame) -> pd.DataFrame:
    """Convert a TrackMate spots export onto the internal schema.

    TrackMate CSVs frequently carry two header rows; callers should pass a frame
    already read with the data rows only. Maps TRACK_ID/POSITION_X/Y/FRAME and
    preserves a parent if present.
    """
    colmap = {
        COL_TRACK: best_guess(df.columns, ["TRACK_ID", "track_id", "TrackID"]),
        COL_FRAME: best_guess(df.columns, ["FRAME", "POSITION_T", "frame", "t"]),
        COL_X: best_guess(df.columns, ["POSITION_X", "X", "x"]),
        COL_Y: best_guess(df.columns, ["POSITION_Y", "Y", "y"]),
    }
    out = standardize_columns(df.copy(), colmap)
    # Drop TrackMate's non-data header remnants (rows where frame is NaN).
    out = out.dropna(subset=[COL_FRAME])
    return out


def adapt_ctc(track_txt_path: str) -> pd.DataFrame:
    """Read a Cell Tracking Challenge ``res_track.txt`` into internal lineage.

    The CTC table has one row per track: ``L B E P`` = label, begin frame,
    end frame, parent label. We expand it to one row per (track, frame) with
    placeholder coordinates (-1) to be filled later by a mask sync, and set
    parent_id from P. Returns a dataframe on the internal schema.
    """
    arr = np.loadtxt(track_txt_path, dtype=int).reshape(-1, 4)
    rows = []
    for label, begin, end, parent in arr:
        for f in range(int(begin), int(end) + 1):
            rows.append({
                COL_TRACK: int(label), COL_FRAME: int(f),
                COL_X: -1.0, COL_Y: -1.0,
                COL_PARENT: int(parent) if parent > 0 else -1,
                COL_OUTCOME: "",
            })
    return pd.DataFrame(rows)


def export_ctc(df: pd.DataFrame, out_dir: str,
               mask: np.ndarray | None = None,
               write_masks: bool = True) -> dict:
    """Export curated tracking data in Cell Tracking Challenge (CTC) format.

    Writes ``res_track.txt`` (one line ``L B E P`` per non-quarantined track,
    sorted by label) and, when ``mask`` is provided and ``write_masks`` is True,
    per-frame 2-D TIFFs ``mask000.tif``, ``mask001.tif``, ... with quarantined
    labels zeroed out.
    """
    os.makedirs(out_dir, exist_ok=True)
    d = df.dropna(subset=[COL_TRACK, COL_FRAME]).copy()
    d[COL_TRACK] = d[COL_TRACK].astype(int)
    d[COL_FRAME] = d[COL_FRAME].astype(int)
    d = d[(d[COL_TRACK] > 0) & (~d[COL_TRACK].map(config.is_quarantined_id))]
    present = set(d[COL_TRACK].unique().tolist())

    lines = []
    for tid, g in d.groupby(COL_TRACK):
        begin = int(g[COL_FRAME].min())
        end = int(g[COL_FRAME].max())
        parent = 0
        if COL_PARENT in g.columns:
            ps = g.loc[g[COL_PARENT] > 0, COL_PARENT]
            if not ps.empty and int(ps.iloc[0]) in present:
                parent = int(ps.iloc[0])
        lines.append(f"{int(tid)} {begin} {end} {parent}")

    txt_path = os.path.join(out_dir, "res_track.txt")
    tmp = txt_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + ("\n" if lines else ""))
    os.replace(tmp, txt_path)

    n_masks = 0
    if mask is not None and write_masks:
        T = mask.shape[0]
        width = max(3, len(str(max(T - 1, 0))))
        max_id = max(present) if present else 0
        out_dtype = np.uint16 if max_id < 65535 else np.uint32
        for f in range(T):
            plane = np.asarray(mask[f])
            clean = np.where((plane > 0) & (plane < config.NORMAL_ID_MAX),
                             plane, 0).astype(out_dtype)
            tifffile.imwrite(os.path.join(out_dir, f"mask{f:0{width}d}.tif"), clean)
            n_masks += 1
    return {"res_track": txt_path, "n_tracks": len(lines), "n_masks": n_masks}


def _zarr_write_array(group, name: str, data: np.ndarray) -> None:
    """Write a numpy array into a Zarr group (compatible with zarr v2 and v3)."""
    arr = np.asarray(data)
    if hasattr(group, "create_array"):
        # zarr >= 3 (create_array accepts shape/dtype or data directly in >=3.0.4)
        try:
            group.create_array(name, data=arr, overwrite=True)
            return
        except TypeError:
            za = group.create_array(name, shape=arr.shape, dtype=arr.dtype, overwrite=True)
            za[...] = arr
            return
    group.array(name, arr, overwrite=True)


def export_geff(df: pd.DataFrame, out_zarr_path: str) -> dict:
    """Export curated tracking graph in GEFF (Graph Exchange File Format) Zarr layout.

    Creates a directed graph Zarr store with:
      * root attrs ``geff`` metadata (axes t/y/x, directed=True, track_node_props)
      * ``nodes/ids`` (int64) and ``nodes/props/{t, y, x, track_id, parent_id}``
      * ``edges/ids`` (E x 2 int64): consecutive frame links within each track
        plus mother(last frame) -> daughter(first frame) division edges.
    """
    try:
        import zarr
    except ImportError as exc:
        raise ImportError(
            "GEFF export requires 'zarr'. Install with: pip install zarr"
        ) from exc

    d = df.dropna(subset=[COL_TRACK, COL_FRAME, COL_X, COL_Y]).copy()
    d[COL_TRACK] = d[COL_TRACK].astype(int)
    d[COL_FRAME] = d[COL_FRAME].astype(int)
    d = d[(d[COL_TRACK] > 0) & (~d[COL_TRACK].map(config.is_quarantined_id))]
    d = d.sort_values([COL_TRACK, COL_FRAME]).reset_index(drop=True)

    n_nodes = len(d)
    node_ids = np.arange(n_nodes, dtype=np.int64)
    t_arr = d[COL_FRAME].to_numpy(dtype=np.int64)
    y_arr = d[COL_Y].to_numpy(dtype=np.float64)
    x_arr = d[COL_X].to_numpy(dtype=np.float64)
    tid_arr = d[COL_TRACK].to_numpy(dtype=np.int64)
    if COL_PARENT in d.columns:
        par_arr = pd.to_numeric(d[COL_PARENT], errors="coerce").fillna(-1).astype(np.int64).to_numpy()
    else:
        par_arr = np.full(n_nodes, -1, dtype=np.int64)

    edges = []
    first_node_of: dict[int, int] = {}
    last_node_of: dict[int, int] = {}
    parent_of_track: dict[int, int] = {}

    for tid, g in d.groupby(COL_TRACK, sort=False):
        idxs = g.index.to_numpy(dtype=np.int64)
        first_node_of[int(tid)] = int(idxs[0])
        last_node_of[int(tid)] = int(idxs[-1])
        for a, b in zip(idxs[:-1], idxs[1:]):
            edges.append((int(a), int(b)))
        if COL_PARENT in g.columns:
            ps = g.loc[g[COL_PARENT] > 0, COL_PARENT]
            if not ps.empty:
                parent_of_track[int(tid)] = int(ps.iloc[0])

    for child, mother in parent_of_track.items():
        if mother in last_node_of and child in first_node_of and mother != child:
            edges.append((last_node_of[mother], first_node_of[child]))

    edge_arr = (np.asarray(edges, dtype=np.int64).reshape(-1, 2)
                if edges else np.empty((0, 2), dtype=np.int64))

    root = zarr.open_group(out_zarr_path, mode="w")
    root.attrs["geff"] = {
        "geff_version": "0.5.0",
        "directed": True,
        "axes": [
            {"name": "t", "type": "time"},
            {"name": "y", "type": "space"},
            {"name": "x", "type": "space"},
        ],
        "track_node_props": {"lineage": "track_id"},
        "node_props_metadata": {
            k: {"identifier": k}
            for k in ("t", "y", "x", "track_id", "parent_id")
        },
        "edge_props_metadata": {},
    }
    nodes_grp = root.create_group("nodes")
    _zarr_write_array(nodes_grp, "ids", node_ids)
    nprops = nodes_grp.create_group("props")
    _zarr_write_array(nprops, "t", t_arr)
    _zarr_write_array(nprops, "y", y_arr)
    _zarr_write_array(nprops, "x", x_arr)
    _zarr_write_array(nprops, "track_id", tid_arr)
    _zarr_write_array(nprops, "parent_id", par_arr)

    edges_grp = root.create_group("edges")
    _zarr_write_array(edges_grp, "ids", edge_arr)

    return {
        "path": out_zarr_path,
        "n_nodes": int(n_nodes),
        "n_edges": int(edge_arr.shape[0]),
        "n_tracks": int(len(first_node_of)),
    }


def load_geff(zarr_path: str) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Read a GEFF Zarr store back into ``(df_internal_schema, edges, geff_meta)``."""
    import zarr
    root = zarr.open_group(zarr_path, mode="r")
    meta = dict(root.attrs.get("geff", {}))
    nprops = root["nodes"]["props"]
    df = pd.DataFrame({
        COL_TRACK: np.asarray(nprops["track_id"][:]).astype(int),
        COL_FRAME: np.asarray(nprops["t"][:]).astype(int),
        COL_Y: np.asarray(nprops["y"][:]).astype(float),
        COL_X: np.asarray(nprops["x"][:]).astype(float),
        COL_PARENT: np.asarray(nprops["parent_id"][:]).astype(int)
        if "parent_id" in nprops else -1,
    })
    edges = np.asarray(root["edges"]["ids"][:], dtype=np.int64)
    return df, edges, meta


def load_table_any(csv_path: str, column_map: dict | None = None) -> pd.DataFrame:
    """Load a tracking table from any supported format onto the internal schema.

    For ``.txt`` CTC files this reads the lineage directly. For CSVs it detects
    TrackMate vs generic; a supplied ``column_map`` (from the UI dialog) always
    wins for generic CSVs.
    """
    if csv_path.lower().endswith(".txt"):
        return adapt_ctc(csv_path)

    df = pd.read_csv(csv_path)
    fmt = detect_format(df.columns)
    if fmt == "trackmate" and not column_map:
        return adapt_trackmate(df)
    if column_map:
        return standardize_columns(df, column_map)
    return standardize_columns(df, default_mapping(df.columns))


# ---------------------------------------------------------------------------
# TIF-folder -> stack helpers
# ---------------------------------------------------------------------------
def tif_files_in_folder(folder):
    files = sorted(f for f in os.listdir(folder)
                   if f.lower().endswith((".tif", ".tiff")))
    return [os.path.join(folder, f) for f in files]


def looks_like_frame_folder(folder):
    return os.path.isdir(folder) and len(tif_files_in_folder(folder)) > 1


def build_stack_from_folder(frame_folder, stack_path, lazy=False):
    return build_stack_from_files(tif_files_in_folder(frame_folder), stack_path, lazy=lazy)


def build_stack_from_files(paths, stack_path, lazy=False):
    """Stack the given frame files in streaming mode, recording which ones went in.

    Streams frames one at a time via ``tifffile.TiffWriter`` so peak RAM during
    stacking is 1 frame instead of 2x the full movie. Writes contiguous pages
    so the resulting TIFF can be memory-mapped later via ``data_io.lazy_imread``.

    A ``<stack>.frames.txt`` sidecar lists the source filenames in stack order.
    """
    paths = list(paths)
    if not paths:
        raise ValueError("No frame files supplied to build_stack_from_files.")
    first = tifffile.imread(paths[0])
    total_bytes = len(paths) * first.nbytes
    use_bigtiff = total_bytes >= 3_500_000_000
    with tifffile.TiffWriter(stack_path, bigtiff=use_bigtiff) as tw:
        tw.write(first, contiguous=True)
        for p in paths[1:]:
            tw.write(tifffile.imread(p), contiguous=True)
    try:
        with open(stack_path + ".frames.txt", "w", encoding="utf-8") as fh:
            fh.write("\n".join(os.path.basename(p) for p in paths))
    except OSError:
        pass                      # provenance is a bonus, never a blocker
    print(f"Built stack from {len(paths)} frames -> {stack_path}")
    if lazy:
        from . import data_io
        return data_io.lazy_imread(stack_path, prefer_memmap=True)
    return tifffile.imread(stack_path)


def stack_frame_names(stack_path):
    """Source filenames recorded for a stack, or [] when none were recorded."""
    side = str(stack_path) + ".frames.txt"
    if not os.path.exists(side):
        return []
    with open(side, encoding="utf-8") as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def resolve_paths(folder):
    """Auto-discover the CSV, mask and image inside a folder (files or frame dirs)."""
    csv_path = mask_path = image_path = None
    mask_folder = image_folder = None

    if folder and os.path.isdir(folder):
        entries = os.listdir(folder)
        files = [e for e in entries if os.path.isfile(os.path.join(folder, e))]
        subdirs = [e for e in entries if os.path.isdir(os.path.join(folder, e))]

        # A stack's "<stack>.frames.txt" sidecar is a list of filenames, not a
        # table; "seg_tracked_stack.tif.frames.txt" even matches "track" below.
        csvs = [f for f in files if f.lower().endswith((".csv", ".txt"))
                and not f.lower().endswith(".frames.txt")]
        tifs = [f for f in files if f.lower().endswith((".tif", ".tiff"))]

        if csvs:
            csv_path = os.path.join(folder, csvs[0])
            for c in csvs:
                if "track" in c.lower():
                    csv_path = os.path.join(folder, c)
                    break

        mask_files = [f for f in tifs if any(k in f.lower() for k in ("mask", "label", "seg"))]
        if mask_files:
            mask_path = os.path.join(folder, mask_files[0])
        image_files = [f for f in tifs if f not in mask_files]
        if image_files:
            image_path = os.path.join(folder, image_files[0])
            for f in image_files:
                if any(k in f.lower() for k in ("image", "raw", "img")):
                    image_path = os.path.join(folder, f)
                    break

        for sd in subdirs:
            sd_path = os.path.join(folder, sd)
            if not looks_like_frame_folder(sd_path):
                continue
            if any(k in sd.lower() for k in ("mask", "label", "seg")):
                if mask_path is None:
                    mask_folder = sd_path
            else:
                if image_path is None:
                    image_folder = sd_path

    return csv_path, mask_path, image_path, mask_folder, image_folder
