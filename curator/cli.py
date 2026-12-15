"""
Headless batch CLI for napari-TRACE (no Qt / display required).

Supports:
  * ``napari-trace export <folder>``     — re-run derived exports (CSV/Parquet/CTC)
  * ``napari-trace triage <folder>``     — score tracks and output triage queue CSV
  * ``napari-trace summary <folder>``    — compute per-track summary + biostats report
  * ``napari-trace aggregate <dirs...>`` — pool multiple curated folders & SuperPlot
  * ``napari-trace compare <dirA> <dirB>`` — inter-rater agreement (kappa, division F1)

Can also be invoked directly via ``python -m curator.cli ...``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

from . import (
    aggregator, analysis, biostats, config, data_io, exports, inter_rater,
    io_adapters, review as review_mod, triage as triage_mod,
    validated as validated_mod,
)

CLI_SUBCOMMANDS = frozenset({"export", "triage", "summary", "aggregate", "compare"})


def _load_session_headless(folder: str, csv_override: str | None = None,
                           mask_override: str | None = None,
                           need_mask: bool = True):
    """Resolve and load a curated (or raw) experiment folder without Qt."""
    work_dir = os.path.abspath(folder)
    # Reuse legacy sibling <folder>_curated if present and pointing back here.
    legacy = os.path.join(os.path.dirname(work_dir.rstrip("/\\")),
                          os.path.basename(work_dir.rstrip("/\\")) + "_curated")
    if (not data_io.read_meta(work_dir).get("source_folder")
            and data_io.read_meta(legacy).get("source_folder") == work_dir):
        work_dir = legacy

    csv_path, mask_path, _img_path, mask_folder, _img_folder = io_adapters.resolve_paths(work_dir)
    cur_csv, cur_mask = data_io.existing_curated(work_dir)
    csv_path = csv_override or cur_csv or csv_path
    mask_path = mask_override or cur_mask or mask_path

    if not csv_path or not os.path.exists(csv_path):
        raise FileNotFoundError(f"No tracking CSV/TXT found in '{work_dir}'.")

    df = io_adapters.load_table_any(csv_path)
    # Apply the same normalization as data_io.load_data (legacy column/outcomes).
    if config.COL_OUTCOME not in df.columns:
        ex_oc, _ = io_adapters.detect_existing_lineage(list(df.columns))
        if ex_oc and ex_oc in df.columns:
            df = df.rename(columns={ex_oc: config.COL_OUTCOME})
        else:
            df[config.COL_OUTCOME] = ""
    df[config.COL_OUTCOME] = df[config.COL_OUTCOME].fillna("").astype(str)
    df.loc[df[config.COL_OUTCOME].isin(["nan", "None"]), config.COL_OUTCOME] = ""
    df = data_io._translate_outcomes(df)

    if config.COL_PARENT not in df.columns:
        _, ex_p = io_adapters.detect_existing_lineage(list(df.columns))
        if ex_p and ex_p in df.columns:
            df = df.rename(columns={ex_p: config.COL_PARENT})
        else:
            df[config.COL_PARENT] = -1
    df[config.COL_PARENT] = pd.to_numeric(df[config.COL_PARENT], errors="coerce").fillna(-1).astype(int)
    df = data_io._auto_flag_mothers(df)

    for c in (config.COL_X, config.COL_Y):
        if c in df.columns:
            df[c] = df[c].astype(float)
    if config.COL_TREATMENT not in df.columns and config.COL_TREATMENT_LEGACY in df.columns:
        df = df.rename(columns={config.COL_TREATMENT_LEGACY: config.COL_TREATMENT})
    if config.COL_TREATMENT not in df.columns:
        df[config.COL_TREATMENT] = config.TREAT_CONTROL

    mask = None
    if need_mask:
        import tifffile
        if mask_path and os.path.exists(mask_path):
            mask = tifffile.imread(mask_path).astype(np.uint32)
        elif mask_folder and os.path.isdir(mask_folder):
            stack_path = os.path.join(work_dir, os.path.basename(mask_folder) + "_stack.tif")
            if os.path.exists(stack_path):
                mask = tifffile.imread(stack_path).astype(np.uint32)
            else:
                mask = io_adapters.build_stack_from_folder(mask_folder, stack_path).astype(np.uint32)

    return work_dir, csv_path, df, mask


def _cmd_export(args) -> int:
    work_dir, csv_path, df, mask = _load_session_headless(
        args.folder, csv_override=args.csv, mask_override=args.mask, need_mask=True)
    base = os.path.splitext(os.path.basename(csv_path))[0]
    rev = review_mod.LineageReview(work_dir)
    val = validated_mod.CellValidation(work_dir)
    res = exports.write_all(
        work_dir, df, mask,
        reviewed_roots=rev.reviewed_roots(),
        validated_cells=val.ids(),
        base_name=base,
        window=int(args.window),
        pixel_size=float(args.pixel_size),
        frame_interval=float(args.frame_interval),
        cache=not args.no_cache,
        parquet=bool(args.parquet),
    )
    print(f"Exported {len(res['files'])} table(s) ({res['n_validated_tracks']} validated tracks) -> {res['dir']}")
    if args.ctc:
        ctc_res = io_adapters.export_ctc(df, args.ctc, mask=mask, write_masks=not args.no_ctc_masks)
        print(f"CTC export: {ctc_res['n_tracks']} tracks, {ctc_res['n_masks']} masks -> {ctc_res['res_track']}")
    if args.geff:
        geff_res = io_adapters.export_geff(df, args.geff)
        print(f"GEFF export: {geff_res['n_nodes']} nodes, {geff_res['n_edges']} edges -> {geff_res['path']}")
    return 0


def _cmd_triage(args) -> int:
    work_dir, csv_path, df, mask = _load_session_headless(
        args.folder, csv_override=args.csv, mask_override=args.mask, need_mask=False)
    thr = config.thresholds_from_dataset(df)
    res = triage_mod.triage_queue(df, thr, mask=mask, cutoff=float(args.cutoff))
    print(res.summary())
    if args.out:
        rows = [{
            "track_id": c.track_id,
            "score": c.score,
            "error_score": c.error_score,
            "deviation_score": c.deviation_score,
            "bucket": "review" if c.track_id in set(res.review) else "accept",
            "is_outlier": c.is_outlier(),
            "outcome": c.outcome,
            "first_frame": c.first_frame,
            "last_frame": c.last_frame,
            "reasons": "; ".join(c.reasons),
        } for c in res.scores]
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"Triage table written -> {args.out}")
    return 0


def _cmd_summary(args) -> int:
    work_dir, csv_path, df, mask = _load_session_headless(
        args.folder, csv_override=args.csv, mask_override=args.mask, need_mask=not args.no_mask)
    if args.by_frame:
        feat = exports.features_table(
            df, mask, pixel_size=float(args.pixel_size),
            frame_interval=float(args.frame_interval))
        fs = exports.frame_summary_table(feat, df=df)
        print(f"Frames: {len(fs)} | Mean cells/frame: "
              f"{fs['n_cells'].mean():.1f}" if not fs.empty else "Frames: 0")
        if args.out:
            fs.to_csv(args.out, index=False)
            print(f"Per-frame colony summary written -> {args.out}")
        return 0
    summ = analysis.compute_track_summary(
        df, mask, pixel_size=float(args.pixel_size),
        frame_interval=float(args.frame_interval))
    print(f"Tracks: {len(summ)} | Mitotic: {int(summ['is_mitotic'].sum()) if not summ.empty else 0}")
    if not summ.empty:
        print("Outcomes:", summ["final_outcome"].value_counts().to_dict())
        imt = biostats.inter_mitotic_times(df, summary=summ, frame_interval=float(args.frame_interval))
        if not imt.empty:
            print(f"Inter-mitotic time (n={len(imt)}): median={imt['imt'].median():.2f}")
    if args.out:
        summ.to_csv(args.out, index=False)
        print(f"Summary written -> {args.out}")
    return 0


def _cmd_aggregate(args) -> int:
    pooled = aggregator.pool_experiments(
        args.folders,
        conditions=args.condition,
        kind=args.kind,
        validated=bool(args.validated),
    )
    print(f"Pooled {len(pooled)} rows across {pooled['replicate_id'].nunique()} experiment(s) "
          f"and {pooled['condition'].nunique()} condition(s).")
    if args.out:
        if args.out.lower().endswith(".parquet"):
            pooled.to_parquet(args.out, index=False)
        else:
            pooled.to_csv(args.out, index=False)
        print(f"Pooled table written -> {args.out}")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from . import stats
        fig = aggregator.superplot_figure(pooled, metric=args.metric)
        stats.save_publication_figure(fig, args.plot, dpi=int(args.dpi))
        plt.close(fig)
        print(f"SuperPlot saved -> {args.plot}")
    return 0


def _cmd_compare(args) -> int:
    res = inter_rater.compare_folders(args.folder_a, args.folder_b,
                                      frame_tol=int(args.frame_tol))
    print(inter_rater.format_report(res))
    if args.out:
        serializable = {k: v for k, v in res.items() if k != "outcome_confusion"}
        serializable["outcome_confusion"] = res["outcome_confusion"].to_dict()
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(serializable, fh, indent=2)
        print(f"Comparison JSON written -> {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="napari-trace",
        description="Headless batch utilities for napari-TRACE",
    )
    sub = p.add_subparsers(dest="command", required=True)

    pe = sub.add_parser("export", help="Re-generate export tables (CSV/Parquet/CTC) headless")
    pe.add_argument("folder", help="Experiment / curated session folder")
    pe.add_argument("--csv", default=None, help="Explicit CSV/TXT override")
    pe.add_argument("--mask", default=None, help="Explicit mask TIF override")
    pe.add_argument("--window", type=int, default=7, help="Sliding window width (frames)")
    pe.add_argument("--pixel-size", type=float, default=1.0, help="um/px")
    pe.add_argument("--frame-interval", type=float, default=1.0, help="min/frame")
    pe.add_argument("--no-cache", action="store_true", help="Recompute morphometry without cache")
    pe.add_argument("--parquet", action="store_true", help="Also export .parquet tables")
    pe.add_argument("--ctc", default=None, help="Output dir for Cell Tracking Challenge export")
    pe.add_argument("--no-ctc-masks", action="store_true", help="CTC: write res_track.txt only")
    pe.add_argument("--geff", default=None, help="Output .zarr path for GEFF graph export")
    pe.set_defaults(func=_cmd_export)

    pt = sub.add_parser("triage", help="Score tracks and build a triage queue headless")
    pt.add_argument("folder", help="Experiment / curated session folder")
    pt.add_argument("--csv", default=None)
    pt.add_argument("--mask", default=None)
    pt.add_argument("--cutoff", type=float, default=0.7)
    pt.add_argument("--out", default=None, help="Optional output CSV path")
    pt.set_defaults(func=_cmd_triage)

    ps = sub.add_parser("summary", help="Compute per-track summary headless")
    ps.add_argument("folder", help="Experiment / curated session folder")
    ps.add_argument("--csv", default=None)
    ps.add_argument("--mask", default=None)
    ps.add_argument("--no-mask", action="store_true", help="Skip loading the mask stack")
    ps.add_argument("--pixel-size", type=float, default=1.0)
    ps.add_argument("--frame-interval", type=float, default=1.0)
    ps.add_argument("--by-frame", action="store_true",
                    help="Export per-frame colony summary (one row per frame) instead of per-track")
    ps.add_argument("--out", default=None, help="Optional output CSV path")
    ps.set_defaults(func=_cmd_summary)

    pa = sub.add_parser("aggregate", help="Pool multiple curated experiments + SuperPlot")
    pa.add_argument("folders", nargs="+", help="Curated experiment folders or exported CSVs")
    pa.add_argument("--condition", action="append", default=None,
                    help="Condition label per folder (repeatable, matches folders order)")
    pa.add_argument("--kind", default="summary",
                    choices=("summary", "frame_summary", "features", "windows"))
    pa.add_argument("--validated", action="store_true", help="Prefer *_validated.csv tables")
    pa.add_argument("--metric", default="lifetime", help="Metric column to plot in SuperPlot")
    pa.add_argument("--out", default=None, help="Output pooled CSV or Parquet path")
    pa.add_argument("--plot", default=None, help="Output SuperPlot image path (.png/.svg/.pdf)")
    pa.add_argument("--dpi", type=int, default=300)
    pa.set_defaults(func=_cmd_aggregate)

    pc = sub.add_parser("compare", help="Inter-rater agreement between two curated sessions")
    pc.add_argument("folder_a", help="Curator A folder or CSV")
    pc.add_argument("folder_b", help="Curator B folder or CSV")
    pc.add_argument("--frame-tol", type=int, default=2, help="Division frame match tolerance")
    pc.add_argument("--out", default=None, help="Optional JSON report path")
    pc.set_defaults(func=_cmd_compare)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
