"""
Application entry point: Qt bootstrap, argument parsing and the load flow.

QApplication MUST exist before any QWidget is constructed -- including those
created implicitly by magicgui/napari during import. We create it at module
import time, before anything else touches Qt.
"""

from __future__ import annotations

import os
import sys
import argparse

import pandas as pd

# Headless CLI subcommands (``napari-trace export|triage|summary|aggregate|compare``)
# must work on servers with no display, so skip creating a QApplication when one
# is invoked directly. Importing ``curator.app`` normally (including from GUI
# tests) still creates QApplication first, before anything touches Qt.
_HEADLESS_CLI = len(sys.argv) > 1 and sys.argv[1] in {
    "export", "triage", "summary", "aggregate", "compare",
}

if not _HEADLESS_CLI:
    # Bare Qt bootstrap FIRST.
    from qtpy.QtWidgets import QApplication
    from qtpy.QtWidgets import QFileDialog, QMessageBox, QDialog  # noqa: E402
else:
    QApplication = QFileDialog = QMessageBox = QDialog = None


def _ensure_qt_app():
    from qtpy.QtWidgets import QApplication as _QApp
    app = _QApp.instance()
    if app is None:
        app = _QApp(sys.argv)
    return app


_qt_app = None if _HEADLESS_CLI else _ensure_qt_app()

from . import config  # noqa: E402
from .config import COL_FRAME, Thresholds  # noqa: E402
from . import autosave, data_io, io_adapters, log as log_mod, treatment as treat  # noqa: E402
from .state import CuratorState  # noqa: E402
if not _HEADLESS_CLI:
    from .dialogs import ColumnMappingDialog, TreatmentDialog, ask_stack_or_folder  # noqa: E402
else:
    ColumnMappingDialog = TreatmentDialog = ask_stack_or_folder = None


def ask_file(title, folder, file_filter):
    start = folder if folder and os.path.isdir(folder) else ""
    path, _ = QFileDialog.getOpenFileName(None, title, start, file_filter)
    return path or None


def ask_directory(title, folder):
    start = folder if folder and os.path.isdir(folder) else ""
    return QFileDialog.getExistingDirectory(None, title, start) or None


def _print_versions():
    """Print the library versions this session runs on, as one copyable line.

    Shape and texture features are computed through scikit-image, whose minor
    versions can return slightly different values for the same image, so a
    number is only interpretable next to the versions that produced it. Our own
    version comes from the source (installed metadata goes stale in an editable
    install); the rest is read from the metadata, so this does not import napari.
    """
    import platform
    from importlib.metadata import PackageNotFoundError, version

    from . import __version__

    def v(pkg):
        try:
            return version(pkg)
        except PackageNotFoundError:
            return "?"

    print(f"napari-TRACE {__version__} | python {platform.python_version()} "
          f"| numpy {v('numpy')} | pandas {v('pandas')} "
          f"| scikit-image {v('scikit-image')} | napari {v('napari')}",
          flush=True)


def main():
    from . import cli
    if len(sys.argv) > 1 and sys.argv[1] in cli.CLI_SUBCOMMANDS:
        raise SystemExit(cli.main(sys.argv[1:]))

    _ensure_qt_app()
    _print_versions()

    parser = argparse.ArgumentParser(description="Track curation tool (napari)")
    parser.add_argument("folder", nargs="?", default=None,
                        help="Folder holding the CSV, mask and image")
    parser.add_argument("--csv", default=None, help="Explicit CSV/TXT path")
    parser.add_argument("--mask", default=None, help="Explicit mask .tif path")
    parser.add_argument("--image", default=None, help="Explicit image .tif path")
    parser.add_argument("--channel", action="append", default=None,
                        metavar="PATH",
                        help="Extra fluorescence channel (TIF stack, frame "
                             "folder, or multi-channel TIF). Repeatable; "
                             "display-only, never modified or saved.")
    parser.add_argument("--auto-thresholds", action="store_true",
                        help="(default on) Derive jump/length thresholds from the dataset")
    parser.add_argument("--no-auto-thresholds", action="store_true",
                        help="Use fixed default thresholds instead of data-derived ones")
    args = parser.parse_args()

    # -- working directory --
    source_folder = args.folder or ask_directory("Select experiment folder", "")
    if not source_folder:
        print("Loading cancelled: no folder selected.")
        return

    meta = data_io.read_meta(source_folder)
    if meta.get("source_folder"):
        work_dir, is_first = source_folder, False
        print(f"Reopening curated folder: {work_dir}")
    else:
        work_dir, is_first = data_io.setup_working_directory(source_folder)
        print(f"{'First run -- working in place' if is_first else 'Reopening work folder'}: {work_dir}")
    log_mod.setup_logging(work_dir)

    # -- resolve inputs --
    csv_path, mask_path, image_path, mask_folder, image_folder = io_adapters.resolve_paths(work_dir)
    csv_path = args.csv or csv_path
    mask_path = args.mask or mask_path
    image_path = args.image or image_path
    # In-place folders: reopen the curated table/mask saved by an earlier session.
    cur_csv, cur_mask = data_io.existing_curated(work_dir)
    if cur_csv and not args.csv:
        csv_path = cur_csv
    if cur_mask and not args.mask:
        mask_path, mask_folder = cur_mask, None

    if not csv_path or not os.path.exists(csv_path):
        csv_path = ask_file("Select tracking CSV/TXT", work_dir, "Tables (*.csv *.txt)")

    if not mask_path and not mask_folder:
        choice = ask_stack_or_folder("Mask source", "label mask")
        if choice == "folder":
            mask_folder = ask_directory("Select mask frames folder", work_dir)
        elif choice == "stack":
            mask_path = ask_file("Select label mask stack", work_dir, "TIFF (*.tif *.tiff)")

    if not image_path and not image_folder:
        choice = ask_stack_or_folder("Image source", "raw image")
        if choice == "folder":
            image_folder = ask_directory("Select image frames folder", work_dir)
        elif choice == "stack":
            image_path = ask_file("Select raw image stack", work_dir, "TIFF (*.tif *.tiff)")

    if not csv_path:
        return print("Loading cancelled: no CSV selected.")
    if not (mask_path or mask_folder):
        return print("Loading cancelled: no mask selected.")
    if not (image_path or image_folder):
        return print("Loading cancelled: no image selected.")

    # -- column mapping (skip the dialog for headerless CTC .txt) --
    column_map = None
    if not csv_path.lower().endswith(".txt"):
        header = pd.read_csv(csv_path, nrows=0)
        existing_outcome, existing_parent = io_adapters.detect_existing_lineage(list(header.columns))
        if existing_outcome or existing_parent:
            print(f"Existing lineage detected -- outcome: '{existing_outcome}', "
                  f"parent: '{existing_parent}'. Preserving without reset.")
        dlg = ColumnMappingDialog(list(header.columns))
        if dlg.exec_() != QDialog.Accepted:
            return print("Loading cancelled at column mapping.")
        column_map = dlg.get_mapping()

    # -- load --
    try:
        df, masks, images, mask_path, image_path, warnings = data_io.load_data(
            csv_path, mask_path, image_path, column_map,
            mask_folder=mask_folder, image_folder=image_folder, work_dir=work_dir)
    except Exception as exc:
        return print(f"Failed to load files: {exc}")
    # Saves never overwrite the inputs: in place they go to *_curated files.
    csv_path, mask_path = data_io.curated_paths(
        work_dir, csv_path, mask_path, mask_built=mask_folder is not None)

    # Crash-recovery check: only triggers when an earlier session died with
    # unsaved edits (normal SAVE ALL clears the recovery folder).
    rec = autosave.recovery_info(work_dir, curated_csv=csv_path)
    if rec:
        box = QMessageBox(None)
        box.setWindowTitle("Recover unsaved session?")
        box.setIcon(QMessageBox.Question)
        box.setText(f"An autosaved table from {rec.get('saved_at', 'an earlier session')} "
                    f"({rec.get('rows', '?')} rows) is newer than the last saved CSV.")
        box.setInformativeText("Restore the autosaved tracking table?\n"
                               "(Choosing No discards the autosave and opens the saved file.)")
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        box.setDefaultButton(QMessageBox.Yes)
        if box.exec_() == QMessageBox.Yes:
            try:
                rec_df = autosave.load_autosave(work_dir)
                if rec_df is not None and not rec_df.empty:
                    df = rec_df
                    print(f"Restored autosaved table ({len(df)} rows).")
            except Exception as exc:
                print(f"Could not load autosave: {exc}")
        else:
            autosave.clear_autosave(work_dir)

    # -- image/mask coherence: warn (don't block) before going further --
    if warnings:
        box = QMessageBox(None)
        box.setWindowTitle("Image / mask mismatch")
        box.setIcon(QMessageBox.Warning)
        box.setText("The image and mask may not correspond:")
        box.setInformativeText("\n".join(warnings) +
                               "\n\nContinue loading anyway?")
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        box.setDefaultButton(QMessageBox.No)
        if box.exec_() != QMessageBox.Yes:
            return print("Loading cancelled: image/mask mismatch.")

    # -- mask <-> track_id correspondence: the whole tool assumes the mask's
    # pixel value equals the row's track_id (clicks, focus and every mask-derived
    # feature rely on it). When the mask is labelled differently, every
    # mask-derived feature comes out NaN and curation acts on the wrong cells.
    # Detect and offer to relabel the working copy so pixel value == track_id.
    from . import analysis
    import numpy as np
    corr = analysis.mask_track_correspondence(df, masks)
    if corr < 0.9:
        box = QMessageBox(None)
        box.setWindowTitle("Mask labels don't match the tracking table")
        box.setIcon(QMessageBox.Warning)
        box.setText(f"The mask's labels match the table's track_id for only "
                    f"{corr * 100:.0f}% of cells.")
        box.setInformativeText(
            "The curator needs the mask painted with each cell's track_id -- "
            "clicks, focus and every mask-derived feature (area, morphometry, "
            "fluorescence) rely on it, otherwise those features are NaN.\n\n"
            "Relabel the mask now so it matches the table? (Recommended. The "
            "relabelled mask is written as the curated mask; your original "
            "mask file is untouched.)")
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        box.setDefaultButton(QMessageBox.Yes)
        if box.exec_() == QMessageBox.Yes:
            masks, n = analysis.relabel_mask_to_track_ids(df, masks)
            new_corr = analysis.mask_track_correspondence(df, masks)
            try:
                data_io.atomic_write_tif(masks.astype(np.uint32), mask_path)
            except Exception as exc:
                print(f"Relabelled in memory but could not rewrite the mask "
                      f"file: {exc}")
            print(f"Relabelled {n} mask blob(s) to match track_id "
                  f"(correspondence {corr*100:.0f}% -> {new_corr*100:.0f}%).")

    # -- thresholds: data-derived by DEFAULT (the fixed 40px/20-frame values
    # mis-fire on higher-motility / shorter-track datasets). Pass
    # --no-auto-thresholds to force the fixed defaults.
    thresholds = Thresholds()
    if not args.no_auto_thresholds:
        thresholds = config.thresholds_from_dataset(df, base=thresholds)
        print(f"Auto thresholds (default): jump={thresholds.max_jump_px:.1f}px, "
              f"min_frames={thresholds.min_valid_frames}")
    else:
        print("Using fixed default thresholds (--no-auto-thresholds).")

    # -- treatment setup (restore saved multi-phase schedule when reopening) --
    max_frame = int(df[COL_FRAME].dropna().max()) if not df.empty else 0
    saved_treat = data_io.read_meta(work_dir).get("treatment_config")
    treatment_config = saved_treat if isinstance(saved_treat, dict) else treat.default_config()
    tdlg = TreatmentDialog(max_frame, config_dict=treatment_config)
    if tdlg.exec_() == QDialog.Accepted:
        treatment_config = tdlg.get_config()
        try:
            _m = data_io.read_meta(work_dir)
            _m["treatment_config"] = treatment_config
            data_io.write_meta(work_dir, _m)
        except Exception:
            pass
    df = treat.apply_treatment(df, treatment_config)

    # -- build state and launch UI --
    state = CuratorState(df, masks)

    # -- extra fluorescence channels (display-only) --
    from . import channels as channels_mod
    import tifffile as _tiff
    n_frames = images.shape[0] if getattr(images, "ndim", 0) >= 3 else 1

    # Channels persisted in earlier sessions (added via the in-app "Add channel"
    # button) reload automatically with their saved name/color/measure tags.
    meta_layers = []
    recorded_files = set()
    for spec in data_io.meta_channels(work_dir):
        fp = spec.get("file", "")
        fp = fp if os.path.isabs(fp) else os.path.join(work_dir, fp)
        recorded_files.add(os.path.abspath(fp))
        if not os.path.exists(fp):
            print(f"Recorded channel missing, skipping: {fp}")
            continue
        try:
            arr = data_io.lazy_imread(fp)
        except Exception as exc:
            print(f"Could not read recorded channel {fp}: {exc}")
            continue
        meta_layers.append(channels_mod.ChannelLayer(
            name=spec.get("name") or os.path.splitext(os.path.basename(fp))[0],
            data=arr, colormap=spec.get("color", "green"),
            color=spec.get("color", "green"),
            measure=bool(spec.get("measure", False))))

    channel_paths = list(args.channel or [])
    if not channel_paths:
        # The whole-cell mask is a label image, not fluorescence; its file name
        # can contain a channel token (C1_1..., _ch...), so exclude it by path.
        cell_file = (data_io.read_meta(work_dir).get("cell_mask") or {}).get("file")
        cell_path = os.path.join(work_dir, cell_file) if cell_file else None
        cur = data_io.read_meta(work_dir).get("curated") or {}
        originals = [os.path.join(work_dir, cur[k]) for k in ("orig_csv", "orig_mask")
                     if cur.get(k)]
        channel_paths = channels_mod.discover_channel_sources(
            work_dir, used_paths=(csv_path, mask_path, image_path, cell_path, *originals))
        if channel_paths:
            print(f"Auto-discovered {len(channel_paths)} extra channel(s): "
                  + ", ".join(os.path.basename(p) for p in channel_paths))
    # Don't reload a channel that is already recorded in the meta.
    channel_paths = [p for p in channel_paths
                     if os.path.abspath(p) not in recorded_files]
    disc_layers = channels_mod.load_channel_sources(channel_paths, n_frames)

    # Only the freshly discovered/CLI layers go through the color/measure dialog;
    # recorded layers already carry their saved tags.
    if disc_layers:
        from .dialogs import ChannelConfigDialog, apply_channel_config
        cdlg = ChannelConfigDialog(disc_layers)
        if cdlg.exec_() == QDialog.Accepted:
            disc_layers = apply_channel_config(disc_layers, cdlg.get_config())

    channel_layers = meta_layers + disc_layers
    if channel_layers:
        print(f"Loaded {len(channel_layers)} fluorescence channel layer(s) "
              f"({len(meta_layers)} recorded, {len(disc_layers)} discovered).")

    # Import the UI only now (after Qt + data are ready).
    from .ui import build_viewer
    build_viewer(state, images, csv_path, mask_path, work_dir,
                 treatment_config, thresholds, column_map,
                 channel_layers=channel_layers)


if __name__ == "__main__":
    _ensure_qt_app()
    main()
