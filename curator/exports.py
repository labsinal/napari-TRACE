"""
Derived export tables written alongside the main CSV on SAVE ALL.

Pure pandas/numpy (no Qt) so it is unit-testable. Produces, for the full dataset
and for the validated subset:

  * validated cells       -- the rows of the main table for validated tracks
                             (every cell of a reviewed lineage + every
                             individually validated cell);
  * features table        -- one row per (track, frame) with instantaneous
                             nuclear morphometry (area_px, perimeter,
                             circularity, aspect, area_box, radius_ratio,
                             roundness, NII) and per-step migration (step
                             displacement, cumulative path, net-from-start,
                             instantaneous speed);
  * windows table         -- one row per (track, frame): a SLIDING window of
                             ``window`` frames centred on that frame, so
                             neighbouring rows share most of their frames (not
                             independent observations), with the variation
                             accumulated over the window: displacement, delta path,
                             persistence, area_cv, area_slope, path, net,
                             speed_mean, and the per-window mean and delta of
                             every feature (including NII);
  * per-track summary     -- the statistics summary, full and validated.

"validated" is defined exactly as the user describes: a whole reviewed lineage
contributes all of its cells; an individually validated cell contributes itself.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import analysis, lineage, fluorescence
from .config import (COL_TRACK, COL_FRAME, COL_X, COL_Y, COL_OUTCOME, COL_PARENT,
                     COL_TREATMENT, COL_BORDER, COL_AREA, is_quarantined_id)


# Feature columns whose per-window mean and delta are tabulated.
_FEATURE_COLS = ["area_px", "perimeter", "circularity", "aspect", "area_box",
                 "radius_ratio", "roundness", "nii",
                 "step_disp", "cum_path", "net_disp", "speed"]


# ---------------------------------------------------------------------------
# Validated-cell selection
# ---------------------------------------------------------------------------
def validated_track_ids(df, reviewed_roots, validated_cells) -> set:
    """Track IDs counted as validated.

    A track is validated if its lineage root is in ``reviewed_roots`` (the whole
    family was reviewed) or the track itself is in ``validated_cells`` (an
    individually confirmed cell).
    """
    if df is None or df.empty:
        return set()
    reviewed = {int(r) for r in (reviewed_roots or set())}
    individual = {int(t) for t in (validated_cells or set())}
    ids = df[COL_TRACK].dropna().astype(int).unique()
    out = set(int(t) for t in individual)
    if reviewed:
        p_of = lineage.parent_of(df)
        cache = {}
        for tid in ids:
            root = lineage._root_in_map(p_of, int(tid), cache)
            if int(root) in reviewed:
                out.add(int(tid))
    return {t for t in out if t in set(int(x) for x in ids)}


def subset_tracks(df, track_ids):
    """Rows of ``df`` whose track is in ``track_ids`` (empty frame-safe)."""
    if df is None or df.empty or not track_ids:
        return df.iloc[0:0].copy() if df is not None else None
    ids = {int(t) for t in track_ids}
    return df[df[COL_TRACK].astype(int).isin(ids)].copy()


# ---------------------------------------------------------------------------
# Per-frame feature table
# ---------------------------------------------------------------------------
def features_table(df, mask, pixel_size=1.0, frame_interval=1.0,
                   channels=None, ring_opts=None, texture=True,
                   extra_tables=None, time_table=None, cell_mask=None, cell_links=None,
                   cache_prefix=None, morphometry=None):
    """One row per (track, frame): morphometry + per-step migration.

    ``morphometry`` is an already computed ``analysis.nuclear_morphometry(mask)``
    table; SAVE ALL passes it so the (slow) shape measurement runs once for the
    features, windows and summary tables instead of three times.

    ``cache_prefix`` (a path prefix, e.g. ``exports/<base>``) caches each marked
    channel's features per frame in ``<prefix>_<channel>_measure_cache.csv`` so
    a save only re-measures the frames edited since the last one (see
    :func:`curator.readout_cache.channel_readout`). Without it, everything is
    measured from scratch, as before.

    ``cell_mask`` (whole-cell labels == track_id) adds the cell-minus-nucleus
    cytoplasm columns next to the ring ones (see fluorescence.measure_intensity).

    ``time_table`` (see :mod:`curator.timeaxis`) supplies the real acquisition
    time per frame. When given, ``speed`` is divided by the ACTUAL hours between
    consecutive observations of that cell, so a step that spans a dropped frame
    is not reported as if it had taken one interval, and the row is flagged with
    ``gap_antes``. Without it every step is assumed to be ``frame_interval``
    long, which is the historical behaviour.
    """
    if df is None or df.empty:
        return pd.DataFrame()
    d = df.dropna(subset=[COL_TRACK, COL_FRAME, COL_X, COL_Y]).copy()
    d[COL_TRACK] = d[COL_TRACK].astype(int)
    d = d[(d[COL_TRACK] > 0) & (~d[COL_TRACK].map(is_quarantined_id))]
    if d.empty:
        return pd.DataFrame()
    d[COL_FRAME] = d[COL_FRAME].astype(int)
    d = d.sort_values([COL_TRACK, COL_FRAME])

    keep = [c for c in (COL_TRACK, COL_FRAME, COL_X, COL_Y, COL_OUTCOME,
                        COL_PARENT, COL_TREATMENT, COL_BORDER) if c in d.columns]
    out = d[keep].copy()

    # Per-step migration (scaled to physical units when pixel_size != 1).
    gx = d.groupby(COL_TRACK)[COL_X]
    gy = d.groupby(COL_TRACK)[COL_Y]
    dx = gx.diff().to_numpy(float) * pixel_size
    dy = gy.diff().to_numpy(float) * pixel_size
    step = np.sqrt(dx ** 2 + dy ** 2)
    step[~np.isfinite(step)] = 0.0
    out["step_disp"] = step
    out["cum_path"] = (pd.Series(step, index=d.index)
                       .groupby(d[COL_TRACK]).cumsum().to_numpy())
    x0 = d.groupby(COL_TRACK)[COL_X].transform("first").to_numpy(float)
    y0 = d.groupby(COL_TRACK)[COL_Y].transform("first").to_numpy(float)
    out["net_disp"] = np.sqrt(((d[COL_X].to_numpy(float) - x0) * pixel_size) ** 2 +
                              ((d[COL_Y].to_numpy(float) - y0) * pixel_size) ** 2)

    # Elapsed time per step. Taken between consecutive observations OF THIS CELL,
    # so it absorbs both frames missing from the stack and holes inside a track.
    if time_table is not None and not time_table.empty:
        t_of = dict(zip(time_table["frame"].astype(int),
                        time_table["tempo_h"].astype(float)))
        tempo = d[COL_FRAME].map(t_of).astype(float)
        out["tempo_h"] = tempo.to_numpy()
        dt = tempo.groupby(d[COL_TRACK]).diff().to_numpy(float)
        modal = float(time_table.attrs.get("modal_interval_h", np.nan))
        out["gap_antes"] = (dt > modal + 1e-6) if np.isfinite(modal) else False
    else:
        dt = (d.groupby(COL_TRACK)[COL_FRAME].diff().to_numpy(float)
              * float(frame_interval))
        out["gap_antes"] = False
    with np.errstate(divide="ignore", invalid="ignore"):
        out["speed"] = np.where(dt > 0, step / dt, np.nan)

    # Nuclear morphometry merged from the mask.
    if mask is not None:
        nm = (morphometry.copy() if morphometry is not None
              else analysis.nuclear_morphometry(mask))
        if not nm.empty:
            nm = nm.rename(columns={"track_id": COL_TRACK, "frame": COL_FRAME})
            out = out.merge(nm, on=[COL_TRACK, COL_FRAME], how="left")

    # Per-channel fluorescence features (marked channels only), merged by cell/frame.
    texture_prov = {}
    ropts = ring_opts or {}
    dil = int(ropts.get("dilation", fluorescence.RING_DILATION_DEFAULT))
    gap = int(ropts.get("gap", fluorescence.RING_GAP_DEFAULT))
    bg_mode = ropts.get("background_mode", "far_from_cells")
    use_ellipse = bool(ropts.get("use_ellipse", False))
    ngap = int(ropts.get("neighbor_gap", fluorescence.NEIGHBOR_GAP_DEFAULT))
    for name, stack in (channels or {}).items():
        if cache_prefix is not None:
            from . import readout_cache
            feats, _ = readout_cache.channel_readout(
                f"{cache_prefix}_{name}_measure_cache.csv",
                dict(channel=name, dilation=dil, gap=gap, background_mode=bg_mode,
                     ellipse=use_ellipse, neighbor_gap=ngap),
                stack, mask, cell_mask=cell_mask, links=cell_links, texture=texture)
            if feats.attrs.get("texture"):
                texture_prov[name] = dict(feats.attrs["texture"])
            if not feats.empty:
                feats = feats.rename(columns={"track_id": COL_TRACK, "frame": COL_FRAME})
                out = out.merge(feats, on=[COL_TRACK, COL_FRAME], how="left")
            continue
        inten = fluorescence.measure_intensity(stack, mask, channel_name=name,
                                               dilation=dil, gap=gap,
                                               background_mode=bg_mode,
                                               use_ellipse=use_ellipse,
                                               neighbor_gap=ngap,
                                               cell_mask=cell_mask, cell_links=cell_links)
        if not inten.empty:
            inten = inten.rename(columns={"track_id": COL_TRACK, "frame": COL_FRAME})
            out = out.merge(inten, on=[COL_TRACK, COL_FRAME], how="left")
        if texture:
            hara = fluorescence.haralick_features(stack, mask, channel_name=name,
                                                  background_mode=bg_mode)
            if not hara.empty:
                # How the GLCM was binned is not visible in the CSV; keep it so
                # write_all can record it in the provenance sidecar.
                texture_prov[name] = dict(hara.attrs.get("texture", {}))
                hara = hara.rename(columns={"track_id": COL_TRACK, "frame": COL_FRAME})
                out = out.merge(hara, on=[COL_TRACK, COL_FRAME], how="left")
            lbp = fluorescence.lbp_features(stack, mask, channel_name=name)
            if not lbp.empty:
                lbp = lbp.rename(columns={"track_id": COL_TRACK, "frame": COL_FRAME})
                out = out.merge(lbp, on=[COL_TRACK, COL_FRAME], how="left")

    # Interactive-readout tables (ERK-KTR, 53BP1) accumulated in the session.
    for extra in (extra_tables or []):
        if extra is None or extra.empty:
            continue
        e = extra.rename(columns={"track_id": COL_TRACK, "frame": COL_FRAME})
        merge_cols = [c for c in (COL_TRACK, COL_FRAME) if c in e.columns]
        if len(merge_cols) == 2:
            dup = [c for c in e.columns if c in out.columns and c not in merge_cols]
            e = e.drop(columns=dup)
            out = out.merge(e, on=merge_cols, how="left")

    # Lineage root, constant along the whole track. parent_id is carried only on
    # a daughter's FIRST row (the frame the division happened), which is the
    # correct encoding but makes any per-track reduction other than .first()
    # silently lose the link; root_id is the per-track key lineage analysis
    # actually wants.
    if COL_PARENT in out.columns:
        p_of = lineage.parent_of(out)
        cache = {}
        roots = {int(t): int(lineage._root_in_map(p_of, int(t), cache))
                 for t in out[COL_TRACK].unique()}
        out["root_id"] = out[COL_TRACK].map(roots)

    out = out.reset_index(drop=True)
    _add_lifetime_midframe(out, frame_interval, time_table=time_table)
    if texture_prov:
        out.attrs["texture"] = texture_prov
    return out


def _add_lifetime_midframe(out, frame_interval=1.0, time_table=None):
    """Add a per-track ``lifetime`` carried on the middle-of-life row only.

    Written on the single (track, frame) row at the centre of the track's
    frames; every other row is NaN. This gives exactly one value per cell for
    averaging, and puts it away from the ends so trimming the first/last frames
    in a later cleanup never drops it. Operates in place on ``out``.

    With a ``time_table`` the lifetime is the real elapsed hours the cell was
    observed; otherwise it is ``(last - first + 1) * frame_interval``, i.e. in
    frames unless a physical interval was supplied.
    """
    out["lifetime"] = np.nan
    if out.empty:
        return out
    t_of = None
    if time_table is not None and not time_table.empty:
        t_of = dict(zip(time_table["frame"].astype(int),
                        time_table["tempo_h"].astype(float)))
    for _tid, g in out.groupby(COL_TRACK):
        g = g.sort_values(COL_FRAME)
        frames = g[COL_FRAME].to_numpy(dtype=float)
        if t_of is not None:
            times = g[COL_FRAME].map(t_of).to_numpy(dtype=float)
            span = np.nanmax(times) - np.nanmin(times)
            lifetime = span + float(time_table.attrs.get("modal_interval_h", 0.0))
        else:
            lifetime = (frames.max() - frames.min() + 1) * frame_interval
        mid_label = g.index[len(g) // 2]        # middle row in frame order
        out.loc[mid_label, "lifetime"] = lifetime
    return out


# ---------------------------------------------------------------------------
# Windowed (accumulated) table
# ---------------------------------------------------------------------------
def _first_last_finite(v):
    v = np.asarray(v, dtype=float)
    ok = np.isfinite(v)
    if not ok.any():
        return np.nan, np.nan
    idx = np.nonzero(ok)[0]
    return float(v[idx[0]]), float(v[idx[-1]])


def windows_table(df, mask, window=7, pixel_size=1.0, frame_interval=1.0,
                  feats=None, time_table=None, morphometry=None):
    """Sliding-window (per-frame) accumulated table, one row per (track, frame).

    For every frame the metrics are accumulated over a window of ``window``
    frames centred on that frame (clamped at the track edges, so short tracks and
    edge frames still get a row, with a smaller ``n_frames``). Each row reports
    the variation over its window: net displacement, path length, persistence
    (net/path), area_cv, area_slope, mean speed, and the per-window mean and
    delta (last - first) of every feature, including NII. The window is centred
    on ``frame_center``, matching the trajectory "window" plot convention.
    """
    window = max(2, int(window))
    half = max(1, window // 2)
    feats = feats or _FEATURE_COLS
    base = features_table(df, mask, pixel_size, frame_interval,
                          time_table=time_table, morphometry=morphometry)
    if base is None or base.empty:
        return pd.DataFrame()
    t_of = None
    if time_table is not None and not time_table.empty:
        t_of = dict(zip(time_table["frame"].astype(int),
                        time_table["tempo_h"].astype(float)))

    rows = []
    for tid, g in base.groupby(COL_TRACK):
        g = g.sort_values(COL_FRAME)
        frames = g[COL_FRAME].to_numpy(float)
        xs = g[COL_X].to_numpy(float) * pixel_size
        ys = g[COL_Y].to_numpy(float) * pixel_size
        n = len(g)
        for c in range(n):
            # window = rows within ``half`` FRAMES of the centre, not ``half``
            # rows: across a hole in the track a row window spans more frames
            sl = np.flatnonzero(np.abs(frames - frames[c]) <= half)
            if sl.size < 2:
                continue
            fr = frames[sl]
            wx, wy = xs[sl], ys[sl]
            step = np.sqrt(np.diff(wx) ** 2 + np.diff(wy) ** 2)
            path = float(step.sum())
            net = float(np.sqrt((wx[-1] - wx[0]) ** 2 + (wy[-1] - wy[0]) ** 2))
            # Real hours covered by the window when a time table is available,
            # so speed_mean is not inflated by windows that straddle a gap.
            if t_of is not None:
                span = float(t_of.get(int(fr[-1]), np.nan)
                             - t_of.get(int(fr[0]), np.nan))
            else:
                span = (fr[-1] - fr[0]) * frame_interval
            rec = {
                COL_TRACK: int(tid),
                "frame_center": int(frames[c]),
                "frame_start": int(fr[0]), "frame_end": int(fr[-1]),
                "n_frames": int(sl.size),
                "displacement": net, "delta_path": path,
                "persistence": (net / path) if path > 0 else np.nan,
                "path": path, "net": net,
                "speed_mean": (path / span) if (np.isfinite(span) and span > 0) else np.nan,
            }
            area = g["area_px"].to_numpy(float)[sl] if "area_px" in g else np.array([])
            af = area[np.isfinite(area)] if area.size else area
            m = af.mean() if af.size else np.nan
            rec["area_cv"] = (af.std() / m) if (af.size and m not in (0, np.nan)) else np.nan
            # per time unit, like speed_mean (hours with a time table, else
            # frame_interval units); it used to be per frame whatever the unit
            tw = (np.array([t_of.get(int(x), np.nan) for x in fr]) if t_of is not None
                  else fr * frame_interval)
            ok = np.isfinite(area) & np.isfinite(tw) if area.size else np.zeros(0, bool)
            if ok.sum() >= 2 and np.ptp(tw[ok]) > 0:
                rec["area_slope"] = float(np.polyfit(tw[ok], area[ok], 1)[0])
            else:
                rec["area_slope"] = np.nan
            for col in feats:
                if col in g.columns:
                    v = g[col].to_numpy(float)[sl]
                    vf = v[np.isfinite(v)]
                    rec[f"mean_{col}"] = float(vf.mean()) if vf.size else np.nan
                    a, b = _first_last_finite(v)
                    rec[f"delta_{col}"] = (b - a) if np.isfinite(a) and np.isfinite(b) else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Per-frame colony summary (one row per frame: population mean/std/median)
# ---------------------------------------------------------------------------
_FRAME_SUMMARY_SKIP = {
    COL_TRACK, COL_FRAME, COL_PARENT, COL_X, COL_Y,
    "root_id", "tempo_h", "lifetime", "cell_label", "n_nuclei",
    COL_BORDER, "gap_antes", "interpolated",
}


def frame_summary_table(features: pd.DataFrame,
                        df: pd.DataFrame | None = None,
                        time_table: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per frame: colony-wide counts and mean/std/median of all numeric features.

    Designed for colony / population analysis where every cell in a frame is
    aggregated into a single per-frame observation:
      * ``frame``, ``tempo_h`` (if available), ``fase`` (dominant phase)
      * ``n_cells``, ``n_at_border``, ``n_divisions`` (counted once per mother)
      * ``total_area_px``, ``colony_centroid_x``, ``colony_centroid_y``,
        ``colony_spread_px`` (mean distance of nuclei to the colony centroid)
      * ``<col>_mean``, ``<col>_std``, ``<col>_median`` for every numeric
        morphometry, migration, fluorescence, foci, and whole-cell column in
        ``features``.
    """
    if features is None or features.empty or COL_FRAME not in features.columns:
        return pd.DataFrame()

    f = features.copy()
    f[COL_FRAME] = pd.to_numeric(f[COL_FRAME], errors="coerce")
    f = f.dropna(subset=[COL_FRAME])
    if f.empty:
        return pd.DataFrame()
    f[COL_FRAME] = f[COL_FRAME].astype(int)

    # Division events per frame (counted once per mother, earliest daughter birth).
    div_counts: dict[int, int] = {}
    src_div = df if (df is not None and not df.empty and COL_PARENT in df.columns) else f
    if COL_PARENT in src_div.columns and COL_TRACK in src_div.columns:
        links = src_div[pd.to_numeric(src_div[COL_PARENT], errors="coerce").fillna(-1) > 0]
        if not links.empty:
            birth = links.groupby(COL_TRACK)[COL_FRAME].min()
            mother = links.groupby(COL_TRACK)[COL_PARENT].first().astype(int)
            div_frames = birth.groupby(mother).min().astype(int)
            div_counts = {int(fr): int(cnt) for fr, cnt in div_frames.value_counts().items()}

    t_of = None
    if time_table is not None and not time_table.empty:
        t_of = dict(zip(time_table["frame"].astype(int),
                        time_table["tempo_h"].astype(float)))

    # Identify numeric feature columns to aggregate (exclude IDs/coords/booleans).
    num_cols = []
    for col in f.columns:
        if col in _FRAME_SUMMARY_SKIP:
            continue
        if pd.api.types.is_bool_dtype(f[col]):
            continue
        if pd.api.types.is_numeric_dtype(f[col]):
            num_cols.append(col)

    rows = []
    for fr, g in f.groupby(COL_FRAME, sort=True):
        fr_i = int(fr)
        rec: dict[str, object] = {COL_FRAME: fr_i}
        if "tempo_h" in g.columns:
            tv = pd.to_numeric(g["tempo_h"], errors="coerce").dropna()
            rec["tempo_h"] = float(tv.iloc[0]) if not tv.empty else np.nan
        elif t_of is not None:
            rec["tempo_h"] = float(t_of.get(fr_i, np.nan))
        if COL_TREATMENT in g.columns:
            m = g[COL_TREATMENT].dropna().mode()
            rec[COL_TREATMENT] = str(m.iloc[0]) if not m.empty else ""
        rec["n_cells"] = int(g[COL_TRACK].nunique()) if COL_TRACK in g.columns else int(len(g))
        if COL_BORDER in g.columns:
            rec["n_at_border"] = int(g[COL_BORDER].fillna(False).astype(bool).sum())
        rec["n_divisions"] = int(div_counts.get(fr_i, 0))
        if COL_AREA in g.columns:
            av = pd.to_numeric(g[COL_AREA], errors="coerce").to_numpy(dtype=float)
            av = av[np.isfinite(av)]
            rec["total_area_px"] = float(av.sum()) if av.size else np.nan
        if COL_X in g.columns and COL_Y in g.columns:
            xs = pd.to_numeric(g[COL_X], errors="coerce").to_numpy(dtype=float)
            ys = pd.to_numeric(g[COL_Y], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(xs) & np.isfinite(ys)
            if ok.any():
                cx, cy = float(xs[ok].mean()), float(ys[ok].mean())
                rec["colony_centroid_x"] = cx
                rec["colony_centroid_y"] = cy
                rec["colony_spread_px"] = float(np.sqrt((xs[ok] - cx) ** 2 + (ys[ok] - cy) ** 2).mean())
            else:
                rec["colony_centroid_x"] = np.nan
                rec["colony_centroid_y"] = np.nan
                rec["colony_spread_px"] = np.nan
        for col in num_cols:
            vals = pd.to_numeric(g[col], errors="coerce").to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size:
                rec[f"{col}_mean"] = float(vals.mean())
                rec[f"{col}_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
                rec[f"{col}_median"] = float(np.median(vals))
            else:
                rec[f"{col}_mean"] = np.nan
                rec[f"{col}_std"] = np.nan
                rec[f"{col}_median"] = np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Atomic writer
# ---------------------------------------------------------------------------
def _atomic_csv(frame, path):
    if frame is None:
        return None
    tmp = path + ".tmp"
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path


def _atomic_parquet(frame, path):
    if frame is None:
        return None
    tmp = path + ".tmp"
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path


def write_all(work_dir, df, mask, reviewed_roots, validated_cells, base_name,
              window=7, pixel_size=1.0, frame_interval=1.0,
              channels=None, ring_opts=None, extra_tables=None,
              time_table=None, provenance=None, cell_mask=None, cell_links=None,
              cache=False, parquet=False):
    """Write every derived table (full + validated) into ``work_dir/exports``.

    Returns a dict of {key: path} for the files written and the count of
    validated tracks.

    ``provenance`` is recorded next to the tables as
    ``<base_name>_measurement_provenance.json``: which file each measured
    channel was quantified from, its dtype, the ring geometry and the background
    method. A number whose origin is not written down is a number nobody can
    check later, and the display array is not the measurement array.
    """
    out_dir = os.path.join(work_dir, "exports")
    os.makedirs(out_dir, exist_ok=True)

    valid_ids = validated_track_ids(df, reviewed_roots, validated_cells)

    # The nuclear shape measurement is the slowest uncached part of the save;
    # compute it once (incrementally per frame when cache=True) and share it
    # between features, windows and summary.
    morph = None
    if mask is not None:
        if cache:
            from . import readout_cache
            morph, _ = readout_cache.morphometry_readout(
                os.path.join(out_dir, f"{base_name}_morphometry_cache.csv"), mask)
        else:
            morph = analysis.nuclear_morphometry(mask)

    features = features_table(df, mask, pixel_size, frame_interval,
                              channels=channels, ring_opts=ring_opts,
                              extra_tables=extra_tables, time_table=time_table,
                              cell_mask=cell_mask, cell_links=cell_links,
                              cache_prefix=(os.path.join(out_dir, base_name)
                                            if cache else None),
                              morphometry=morph)
    windows = windows_table(df, mask, window, pixel_size, frame_interval,
                            time_table=time_table, morphometry=morph)
    summary = analysis.compute_track_summary(df, mask, pixel_size, frame_interval,
                                             time_table=time_table,
                                             morphometry=morph)
    frame_summary = frame_summary_table(features, df=df, time_table=time_table)
    features_val = subset_tracks(features, valid_ids)
    frame_summary_val = frame_summary_table(features_val, df=subset_tracks(df, valid_ids),
                                            time_table=time_table)
    validated_main = subset_tracks(df, valid_ids)

    def p(name):
        return os.path.join(out_dir, f"{base_name}_{name}.csv")

    written = {}
    written["validated_cells"] = _atomic_csv(validated_main, p("validated_cells"))
    written["features"] = _atomic_csv(features, p("features"))
    written["features_validated"] = _atomic_csv(features_val, p("features_validated"))
    written["windows"] = _atomic_csv(windows, p("windows"))
    written["windows_validated"] = _atomic_csv(
        subset_tracks(windows, valid_ids), p("windows_validated"))
    written["summary"] = _atomic_csv(summary, p("summary"))
    written["summary_validated"] = _atomic_csv(
        subset_tracks(summary, valid_ids), p("summary_validated"))
    written["frame_summary"] = _atomic_csv(frame_summary, p("frame_summary"))
    written["frame_summary_validated"] = _atomic_csv(
        frame_summary_val, p("frame_summary_validated"))

    if parquet:
        def pq(name):
            return os.path.join(out_dir, f"{base_name}_{name}.parquet")
        written["features_parquet"] = _atomic_parquet(features, pq("features"))
        written["windows_parquet"] = _atomic_parquet(windows, pq("windows"))
        written["summary_parquet"] = _atomic_parquet(summary, pq("summary"))
        written["frame_summary_parquet"] = _atomic_parquet(frame_summary, pq("frame_summary"))

    if channels and features is not None and not features.empty:
        chan_cols = [c for c in features.columns
                     if any(c.startswith(f"{n}_") for n in channels)]
        if chan_cols:
            fl_only = features[[COL_TRACK, COL_FRAME] + chan_cols]
            written["fluorescence"] = _atomic_csv(fl_only, p("fluorescence"))

    if time_table is not None and not time_table.empty:
        written["time_index"] = _atomic_csv(time_table, p("time_index"))

    if provenance:
        import json
        provenance = dict(provenance)
        # Unit of every time column (lifetime, speed, motility) in features,
        # windows and summary: real hours when a time table was given.
        provenance["time_unit"] = ("h" if time_table is not None and not time_table.empty
                                   else "same unit as frame_interval")
        # The quantisation range is decided inside haralick_features, not by the
        # caller, so it can only be recorded after the table exists.
        if features is not None and features.attrs.get("texture"):
            provenance = dict(provenance)
            provenance["texture"] = features.attrs["texture"]
        prov_path = os.path.join(out_dir, f"{base_name}_measurement_provenance.json")
        tmp = prov_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(provenance, fh, indent=2, ensure_ascii=False, default=str)
        os.replace(tmp, prov_path)
        written["provenance"] = prov_path
    return {"files": {k: v for k, v in written.items() if v},
            "n_validated_tracks": len(valid_ids),
            "dir": out_dir}
