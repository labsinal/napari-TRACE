"""Fluorescence readouts cached per frame: recompute only the frames that changed.

The cache IS the readout CSV the buttons already write in exports/, plus a small
``<same name>.cache.json`` next to it. Granularity is the FRAME, not the cell:
a cell's numbers depend on the whole frame (the automatic background is taken
outside every nucleus, the ring keeps clear of neighbours), so editing one cell
can change its neighbours' values. A frame is recomputed when its fingerprint
changes; the fingerprint covers the nucleus mask, the paired whole-cell mask,
the channel image and the nucleus -> cell links of that frame. Any change of
parameter (channel, ring, background, ellipse, neighbour gap, ROI) recomputes
the whole movie.

Texture: Haralick bins intensities over ONE range for the whole movie (1st-99th
percentile inside the nuclei). A partial update reuses the range of the last
full run (stored in the JSON) so recomputed frames stay comparable with the
kept ones; it is therefore NOT bit-identical to a fresh full run after edits
that move those percentiles. Change any parameter, or delete the JSON, for a
fresh range. Signal drift is relative to the first frame, so it is always
recomputed on the whole movie (it is cheap).
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd

from . import fluorescence

VERSION = 1
CN_SUFFIX = "_cn_ratio.csv"
TEXTURE_SUFFIX = "_nuclear_texture.csv"


def meta_path(csv_path):
    return os.path.splitext(csv_path)[0] + ".cache.json"


def digest(arr):
    """Short fingerprint of a whole array (e.g. a background ROI)."""
    a = np.ascontiguousarray(arr)
    return hashlib.blake2b(a.tobytes() + str(a.dtype).encode() + str(a.shape).encode(),
                           digest_size=16).hexdigest()


def frame_hashes(*stacks, links=None):
    """One fingerprint per frame over the given T x H x W stacks (None skipped)."""
    stacks = [s for s in stacks if s is not None]
    per_frame = {}
    for (f, t), c in (links or {}).items():
        per_frame.setdefault(int(f), []).append((int(t), int(c)))
    out = []
    for f in range(stacks[0].shape[0]):
        h = hashlib.blake2b(digest_size=16)
        for s in stacks:
            p = np.ascontiguousarray(s[f])
            h.update(str(p.dtype).encode())
            h.update(p.tobytes())
        if links is not None:
            h.update(repr(sorted(per_frame.get(f, []))).encode())
        out.append(h.hexdigest())
    return out


def _load(csv_path):
    try:
        with open(meta_path(csv_path), encoding="utf-8") as fh:
            meta = json.load(fh)
        if meta.get("version") != VERSION:
            return None, None
        return pd.read_csv(csv_path), meta
    except (OSError, ValueError, KeyError):
        return None, None


def _write(csv_path, table, meta):
    for path, write in ((csv_path, lambda p: table.to_csv(p, index=False)),
                        (meta_path(csv_path),
                         lambda p: open(p, "w", encoding="utf-8").write(json.dumps(meta)))):
        tmp = path + ".tmp"
        write(tmp)
        os.replace(tmp, path)


def _update(csv_path, params, hashes, view, compute, post=None):
    """Recompute the frames whose fingerprint changed; returns (table, n_frames done).

    ``compute(frames, frozen)`` -> (rows of those frames, frozen) where ``frozen``
    is whatever must stay fixed across partial updates (the texture range).
    ``post(table)`` -> table runs on the merged table before it is written.
    """
    params = json.loads(json.dumps(params))         # compare as stored
    old, meta = _load(csv_path)
    if old is None or meta["params"] != params or len(meta["hashes"]) != len(hashes):
        todo = list(range(len(hashes)))
    else:
        todo = [f for f, (a, b) in enumerate(zip(meta["hashes"], hashes)) if a != b]
    if not todo:
        if meta.get("view") != view:          # same numbers, masks relabelled on save
            _write(csv_path, old, dict(meta, view=view))
        return old, 0
    full = len(todo) == len(hashes)
    new, frozen = compute(todo, None if full else meta.get("frozen"))
    if full:
        table = new
    else:
        table = pd.concat([old[~old["frame"].isin(todo)], new], ignore_index=True)
    table = table.sort_values(["frame", "track_id"], kind="stable").reset_index(drop=True)
    if post is not None:
        table = post(table)
    _write(csv_path, table, {"version": VERSION, "params": params, "hashes": hashes,
                             "view": view, "frozen": frozen})
    return table, len(todo)


class _FrameIndexView:
    """Zero-copy frame-indexed view over a 3-D stack (preserves memmap backing).

    NumPy fancy indexing ``stack[idx]`` copies every selected frame into a new
    contiguous array in RAM. This lightweight view exposes ``shape``, ``ndim``,
    ``dtype``, ``__len__``, and ``__getitem__`` so frame-by-frame consumers
    (``measure_intensity``, ``haralick_features``, ``lbp_features``,
    ``nuclear_morphometry``) read only one plane at a time without copying.
    """

    def __init__(self, arr, idx):
        self._arr = arr
        self._idx = np.asarray(idx, dtype=int)
        self.shape = (len(self._idx),) + tuple(arr.shape[1:])
        self.ndim = arr.ndim
        self.dtype = arr.dtype

    def __len__(self):
        return len(self._idx)

    def __getitem__(self, item):
        if isinstance(item, (int, np.integer)):
            return self._arr[int(self._idx[int(item)])]
        if isinstance(item, tuple) and len(item) >= 1 and isinstance(item[0], (int, np.integer)):
            return self._arr[(int(self._idx[int(item[0])]),) + item[1:]]
        return np.asarray(self._arr)[self._idx[item]]


def _view(arr, sel, idx):
    """Return ``arr`` untouched for a full slice, or a zero-copy ``_FrameIndexView``."""
    if arr is None:
        return None
    if sel == slice(None):
        return arr
    return _FrameIndexView(arr, idx)


def _subset(frames, T):
    """Index for the frames to compute: a slice (no copy) for the whole movie."""
    idx = np.asarray(frames, dtype=int)
    return (slice(None) if len(idx) == T else idx), idx


def _sub_links(links, idx):
    if links is None:
        return None
    pos = {int(f): i for i, f in enumerate(idx)}
    return {(pos[f], t): c for (f, t), c in links.items() if f in pos}


def view_hashes(mask, view_cell=None):
    """The light fingerprint checked when a session is reopened (masks as saved)."""
    return frame_hashes(mask, view_cell)


def cn_readout(csv_path, params, stack, mask, roi=None, cell_mask=None, links=None,
               view_cell=None, on_warning=None):
    """C/N ratio per (track, frame), recomputing only changed frames.

    ``params``: channel, dilation, gap, background_mode, ellipse, neighbor_gap,
    roi_layer (name, for the record). ``cell_mask``/``links`` as
    fluorescence.measure_intensity; ``view_cell`` is the whole-cell layer as
    shown (unpaired), only for :func:`load_at_open`.
    """
    name = params["channel"]
    params = dict(params, kind="cn", cell_mask=cell_mask is not None,
                  roi=None if roi is None else digest(roi))
    T = mask.shape[0]
    hashes = frame_hashes(mask, cell_mask, stack, links=links)
    cols = [f"{name}_cn_ratio", f"{name}_cn_ratio_mean",
            f"{name}_nc_ratio", f"{name}_nc_ratio_mean"]
    if cell_mask is not None:
        cols += [f"{name}_cn_ratio_cellmask", f"{name}_cn_ratio_cellmask_mean"]

    def compute(frames, frozen):
        sel, idx = _subset(frames, T)
        df = fluorescence.measure_intensity(
            _view(stack, sel, idx), _view(mask, sel, idx), channel_name=name,
            dilation=int(params["dilation"]), gap=int(params["gap"]),
            background_roi=(_view(roi, sel, idx) if roi is not None and roi.ndim == 3 else roi),
            background_mode=params["background_mode"],
            use_ellipse=bool(params["ellipse"]),
            neighbor_gap=int(params["neighbor_gap"]), on_warning=on_warning,
            cell_mask=_view(cell_mask, sel, idx),
            cell_links=_sub_links(links, idx))
        df["frame"] = idx[df["frame"].to_numpy(dtype=int)]
        return df[["track_id", "frame"] + cols], None

    return _update(csv_path, params, hashes, view_hashes(mask, view_cell), compute)


def texture_readout(csv_path, params, stack, mask, roi=None, view_cell=None,
                    on_warning=None):
    """Nuclear median/std/CV, Haralick texture and signal drift per (track, frame)."""
    name = params["channel"]
    params = dict(params, kind="texture", roi=None if roi is None else digest(roi))
    T = mask.shape[0]
    hashes = frame_hashes(mask, stack)

    def compute(frames, frozen):
        sel, idx = _subset(frames, T)
        sv, mv = _view(stack, sel, idx), _view(mask, sel, idx)
        inten = fluorescence.measure_intensity(
            sv, mv, channel_name=name,
            dilation=int(params["dilation"]), gap=int(params["gap"]),
            background_roi=(_view(roi, sel, idx) if roi is not None and roi.ndim == 3 else roi),
            background_mode=params["background_mode"],
            use_ellipse=bool(params["ellipse"]),
            neighbor_gap=int(params["neighbor_gap"]), on_warning=on_warning)
        hara = fluorescence.haralick_features(
            sv, mv, channel_name=name,
            background_mode=params["background_mode"],
            vmin=None if frozen is None else frozen["vmin"],
            vmax=None if frozen is None else frozen["vmax"])
        frozen = frozen or hara.attrs.get("texture")
        cols = ["track_id", "frame", f"{name}_nuc_median", f"{name}_nuc_std"]
        out = inten[cols].merge(hara, on=["track_id", "frame"], how="left")
        out[f"{name}_nuc_cv"] = (out[f"{name}_nuc_std"]
                                 / out[f"{name}_nuc_median"].replace(0, np.nan))
        out["frame"] = idx[out["frame"].to_numpy(dtype=int)]
        return out, frozen

    def post(table):
        drift = fluorescence.signal_drift(stack, mask).rename(
            columns={"signal_drift": f"{name}_signal_drift"})
        table = table.drop(columns=[f"{name}_signal_drift"], errors="ignore")
        return table.merge(drift, on="frame", how="left")

    table, n = _update(csv_path, params, hashes, view_hashes(mask, None), compute, post)
    meta = _load(csv_path)[1] or {}
    if meta.get("frozen"):
        table.attrs["texture"] = meta["frozen"]
    return table, n


def load_at_open(csv_path, mask, view_cell=None):
    """(table, meta, stale frames) of a cached readout, or (None, None, []).

    Rows of frames whose masks no longer match the cache are dropped: they are
    recomputed at the next click or save, never shown with stale numbers.
    """
    table, meta = _load(csv_path)
    if table is None:
        return None, None, []
    view = view_hashes(mask, view_cell if meta["params"].get("cell_mask") else None)
    old = meta.get("view") or []
    if len(old) != len(view):
        return None, None, list(range(len(view)))
    stale = [f for f, (a, b) in enumerate(zip(old, view)) if a != b]
    table = table[~table["frame"].isin(stale)].reset_index(drop=True)
    if meta.get("frozen") and meta["params"].get("kind") == "texture":
        table.attrs["texture"] = meta["frozen"]
    return table, meta, stale


def channel_readout(csv_path, params, stack, mask, cell_mask=None, links=None,
                    texture=True):
    """Every per-(track, frame) feature of one marked channel for the SAVE export.

    Intensity in all compartments (plus the whole-cell cytoplasm when a cell
    mask is given), and with ``texture`` the Haralick and LBP sets. Same rules
    as the buttons: only frames whose masks, links or image changed are redone;
    Haralick keeps the range of the last full run; LBP is per frame by nature.
    """
    name = params["channel"]
    params = dict(params, kind="measure", texture=bool(texture),
                  cell_mask=cell_mask is not None)
    T = mask.shape[0]
    hashes = frame_hashes(mask, cell_mask, stack, links=links)

    def compute(frames, frozen):
        sel, idx = _subset(frames, T)
        sv, mv = _view(stack, sel, idx), _view(mask, sel, idx)
        out = fluorescence.measure_intensity(
            sv, mv, channel_name=name,
            dilation=int(params["dilation"]), gap=int(params["gap"]),
            background_mode=params["background_mode"],
            use_ellipse=bool(params["ellipse"]),
            neighbor_gap=int(params["neighbor_gap"]),
            cell_mask=_view(cell_mask, sel, idx),
            cell_links=_sub_links(links, idx))
        if texture:
            hara = fluorescence.haralick_features(
                sv, mv, channel_name=name,
                background_mode=params["background_mode"],
                vmin=None if frozen is None else frozen["vmin"],
                vmax=None if frozen is None else frozen["vmax"])
            frozen = frozen or hara.attrs.get("texture")
            lbp = fluorescence.lbp_features(sv, mv, channel_name=name)
            out = (out.merge(hara, on=["track_id", "frame"], how="left")
                      .merge(lbp, on=["track_id", "frame"], how="left"))
        out["frame"] = idx[out["frame"].to_numpy(dtype=int)]
        return out, frozen

    table, n = _update(csv_path, params, hashes, None, compute)
    meta = _load(csv_path)[1] or {}
    if meta.get("frozen"):
        table.attrs["texture"] = meta["frozen"]
    return table, n


def morphometry_readout(csv_path, mask):
    """Per-(frame, track_id) nuclear morphometry, recomputing only edited frames.

    Cached next to the exported tables when ``write_all(..., cache=True)`` runs,
    so saving after editing a single frame does not re-run ``regionprops`` and
    minimum-rotated-rectangle fits over the whole movie.
    """
    from . import analysis
    T = mask.shape[0]
    params = {"kind": "morphometry", "version": VERSION}
    hashes = frame_hashes(mask)

    def compute(frames, frozen):
        sel, idx = _subset(frames, T)
        out = analysis.nuclear_morphometry(_view(mask, sel, idx))
        if not out.empty:
            out = out.copy()
            out["frame"] = idx[out["frame"].to_numpy(dtype=int)]
        return out, None

    return _update(csv_path, params, hashes, None, compute)
