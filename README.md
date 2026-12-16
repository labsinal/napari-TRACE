# Napari-TRACE
## Tracking Review and Correction Engine
[![DOI](https://zenodo.org/badge/1264173831.svg)](https://doi.org/10.5281/zenodo.20653779)

A [napari](https://napari.org)-based desktop tool for reviewing and correcting
automated cell-tracking results from time-lapse microscopy. It overlays the raw
movie, the segmentation mask and the tracking table, gives you a full set of
tools to fix identity swaps, merges, orphan masks and misassigned divisions,
lets you record each cell's outcome and build its lineage, and ships a
statistics panel that turns the curated data into publication-ready figures and
a per-track summary.

The design goal is **curation by exception**: on large datasets you do not
review every cell. The tool scores each track's confidence, sends you to the
least trustworthy ones first, lets you bulk-accept the rest, and lets you
validate that accepted batch with a random sample and an empirical error rate.

---

## Table of contents

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Project layout](#project-layout)
- [Running](#running)
- [Input data](#input-data)
- [The loading flow](#the-loading-flow)
- [Core concepts](#core-concepts)
- [Keyboard shortcuts](#keyboard-shortcuts)
- [Curation tools](#curation-tools)
- [Statistics tools](#statistics-tools)
- [Generated files](#generated-files)
- [Recommended first-time workflow](#recommended-first-time-workflow)
- [Headless CLI & batch workflows](#headless-cli--batch-workflows)
- [Known limitations](#known-limitations)
- [Changes in 0.14.2](#changes-in-0142)
- [Changes in 0.14.1](#changes-in-0141)
- [Changes in 0.14.0](#changes-in-0140)
- [Changes in 0.13.8](#changes-in-0138)
- [Changes in 0.13.7](#changes-in-0137)
- [Changes in 0.13.6](#changes-in-0136)

---

## Features

- Overlay of raw video, segmentation mask, trajectories and ID labels in napari.
- Optional extra **fluorescence channels** (apoptosis reporters such as cleaved
  Caspase-3, cell-cycle indicators such as FUCCI, viability dyes, ERK-KTR,
  53BP1) loaded as image layers, tagged at import with a display color and an
  optional **measure** flag. Unmarked channels are display-only context you
  flash on at the frame an anomaly is flagged, to turn an "Ambiguous"/"Death"
  call into a biological one; marked channels are additionally passed through
  the fluorescence engine to compute per-cell intensity, ratio and texture
  features. The tracking mask is always the only segmentation — channels
  never contribute to it, measured or not.
- Identity fixes: merge, swap, cut, relabel, delete (single frame or whole track).
- Mask reconciliation: sync the table to the mask, rescue orphan masks, split
  disconnected blobs, auto-track a single cell across the movie.
- Outcome flags: mitosis, exit, death, senescence, ambiguous.
- Lineage editing with a confirmation step so a manual link always wins, a visual
  per-cell lineage editor (parent + daughters), a topology validator and a
  re-sequencing pass that numbers families by generation.
- Diagnostics: distributions, flagged-cell lists, morphology outliers, an
  identity-swap detector for label exchanges that leave no jump or gap, and a
  mass-balance check for unexplained cell-count changes.
- Triage queue driven by within-track tracking-error signals, with biological
  outliers (cells far from the population) surfaced separately instead of being
  treated as errors; bulk-accept, and a random validation sample that yields an
  empirical error rate with a 95% confidence interval.
- Assisted gap relinking with a choice of predictor: linear extrapolation, or a
  clamped cubic **smoothing spline** fitted on the frames flanking the gap (for
  curved trajectories). A separate **gap-fill** tool synthesizes interpolated
  centroid rows in the missing frames (marked `interpolated`) so motility/MSD see
  a continuous path.
- Nuclear morphometry: per-frame Nuclear Irregularity Index (NII) and its
  components (aspect, area/box, radius ratio, roundness) computed from the mask,
  plottable and exported, plus variants with a less biased perimeter (Crofton)
  and an orientation-independent area/box (minimum rotated rectangle).
- Optional **whole-cell (cytoplasm) mask**: loaded, painted and saved like the
  nucleus mask. On save each nucleus is paired with the cell that holds most of
  it, the pairing is reviewed in a list (multinucleated cells, unpaired nuclei,
  orphan cells), links can be edited by hand, and the Cellular Irregularity
  Index (CII, CellMorph) of every cell goes to the table. With a cytoplasmic channel, the cytoplasm can also be
  measured as cell minus nucleus, next to the classic ring.
- **Assisted refine** after CloMA: open a painting session, paint thick over
  badly segmented cells (with their own ID) and over cells nobody segmented
  (with a fresh ID), then finish. Only the painted cells are refined: each keeps
  the pixels brighter than an Otsu threshold computed inside its own paint.
- **Multi-treatment & multi-cycle phase schedules:** define one or more
  sequential treatments (e.g., `starvation` followed by `TMZ`), repeated drug
  cycles with custom washout/recovery intervals, or overlapping co-treatments
  (`A + B`), persisted in `curator_meta.json` and automatically shaded and
  grouped across all plots and biostatistics (including `phase:<name>`
  event alignment).
- Statistics: lifetime, migration, motility, area, growth, outcomes, divisions,
  MSD, a temporal-gradient boxplot, per-cell trajectory plots, custom plots,
  automatic non-parametric statistical tests (**Mann-Whitney U**,
  **Kruskal-Wallis + Holm-Bonferroni**, **Wilcoxon paired**, **Cliff's δ**),
  right-censored **Kaplan-Meier survival** (+ Log-Rank test), **Competing Risks
  (Aalen-Johansen CIF)**, **Inter-Mitotic Time (IMT) & generation analysis**,
  **sister-cell correlation**, **event-aligned trajectories** (`t = 0` at
  mitosis, death, birth or treatment start), **paired phase transitions**,
  **signaling pulse detection**, and explicit **LoG nuclear foci counting**.
- Multi-experiment pooling & **SuperPlots** (Lord et al. 2020) preserving
  biological replicates, plus **inter-rater agreement** (Cohen's κ, division
  Precision/Recall/F1, parent-link concordance) — both in the GUI and via the
  headless CLI.
- **Undo / Redo (`Ctrl+Z` / `Ctrl+Y`)** unified across curation operations and
  mask brush edits (with lossless `zlib` compression for full-stack snapshots),
  periodic crash-recovery **autosave**, live **cell `[A]` summary card**, and a
  direct **Jump to next anomaly (`a`)** shortcut.
- Streaming video export (single cell or full screen), per-track CSV summary,
  **per-frame colony summary CSV** (one row per frame with population
  mean/std/median across all cells), **Cell Tracking Challenge (CTC)** export,
  **GEFF (`.zarr`)** tracking-graph export, optional **Parquet** export, and
  publication vector figure export (**SVG/PDF/PNG** at configurable DPI).
- Headless CLI (`napari-trace export | triage | summary | aggregate | compare`)
  requiring no display/Qt, plus an **`npe2` plugin manifest** (`napari.yaml`)
  for launching from napari's Plugins menu.
- Atomic saving (with an optional backup of the previous files) that never
  touches your original files, memory-mapped TIFF loading for large movies and
  channels, and derived export tables on save (per-frame features, accumulated
  time-windows, per-track summary, per-frame colony summary, plus a
  validated-cells copy of each).

---

## Requirements

Python dependencies (see [`requirements.txt`](requirements.txt)):

- `napari` with a Qt backend (`napari[all]`)
- `magicgui`, `qtpy`
- `numpy`, `pandas`
- `scikit-image`, `tifffile`
- `scipy` — used for the smoothing-spline gap predictor; if absent, the spline
  option falls back to linear automatically
- `matplotlib`
- `imageio[ffmpeg]` — optional, only for the video-export buttons
- `opencv-python-headless` — optional (the `align` extra), only for the
  channel-alignment check; without it that one check is skipped and says so
- `zarr` — optional (the `geff` extra), only for GEFF `.zarr` graph export
- `pyarrow` — optional (the `parquet` extra), only for `.parquet` table export

A working display is required: napari is an interactive GUI and will not run on
a headless server without a virtual display.

---

## Installation

### From PyPI (what most users want)

napari-TRACE is published on PyPI, and the install brings napari and its Qt
backend along with it, so this is the whole thing:

```bash
pip install napari-TRACE
```

Then launch it:

```bash
napari-trace
```

Install into a **fresh** environment (see the warnings below). With conda
providing the interpreter:

```bash
conda create -n trace python=3.11
```

```bash
conda activate trace
```

```bash
pip install napari-TRACE
```

### If you load extra fluorescence channels, add the `align` extra

```bash
pip install "napari-TRACE[align]"
```

The channel loader verifies, by phase correlation, that an extra channel really
is registered against the movie the mask was built on. That check -- and only
that check -- needs OpenCV, which is why it is optional. Without it the loader
still works, but it reports that the alignment was **not** verified. Install the
extra if you intend to *measure* a channel: one that sits a few pixels off
yields correlations that describe the misalignment rather than the biology.

### Five things that will bite you

- **Install into a clean environment.** napari-TRACE requires
  `napari>=0.5,<0.6`. If the environment already holds napari 0.6, pip
  **downgrades** it, which can break other napari plugins installed there.
- **Python 3.10, 3.11 or 3.12 only.** The napari 0.5 pin rules out 3.13+, and on
  3.13 pip fails with an unhelpful "could not find a version that satisfies the
  requirement napari-TRACE".
- **Do not install napari twice.** Let pip pull `napari[all]`; adding
  `conda install napari` on top of it commonly produces a broken Qt backend.
- **Despite the name, this is not a plugin-manager plugin.** napari-TRACE is a
  desktop application *built on* napari: it opens its own viewer and is launched
  from the command line. It registers no napari widget, so it does not appear
  under napari's Plugins menu or on the napari hub.
- **A real display is required.** napari is an interactive GUI and will not run
  on a headless server without a virtual display.

### Check that it worked

```bash
pip show napari-TRACE
```

Every launch also prints one line naming the versions actually in use:

```text
napari-TRACE 0.13.7 | python 3.11.9 | numpy 2.2.6 | pandas 2.3.3 | scikit-image 0.25.2 | napari 0.5.6
```

Keep that line with your results. Shape and texture features are computed
through scikit-image, and its minor versions can return slightly different
values for the same image -- which is why the dependency is capped at
`>=0.24,<0.26`. If you need identical numbers across two machines, pin the exact
version yourself in both.

### From source (development)

```bash
conda create -n trace python=3.11
```

```bash
conda activate trace
```

```bash
pip install -e .
```

`pip install -r requirements.txt` also works, but `requirements.txt` carries no
version bounds, whereas `pip install -e .` applies exactly the same pins as the
published package. Either way, launch with `napari-trace`, or with
`python run_curator.py` from the directory that contains `curator/`.

---

## Project layout

`run_curator.py` is a thin entry point that imports the `curator` package, so it
sits one level above the package folder. Run the command from the directory that
contains `curator/`.

```text
project/                       # run from here
├── run_curator.py             # entry point: from curator.app import main
├── requirements.txt
├── tests/                     # full pytest suite (unit, audit, legacy compat, UI)
└── curator/                   # the package
    ├── __init__.py
    ├── napari.yaml            # npe2 plugin manifest
    ├── npe2_widget.py         # napari Plugins-menu launcher dock widget
    ├── app.py                 # Qt bootstrap, CLI dispatch, load flow, crash recovery
    ├── cli.py                 # headless batch CLI (export, triage, summary, aggregate, compare)
    ├── log.py                 # structured console + session file logging
    ├── config.py              # column schema, vocabulary, thresholds, ID ranges
    ├── state.py               # session state, delta/compressed undo & redo, ID pool
    ├── autosave.py            # atomic crash-recovery autosave (.curator_autosave/)
    ├── workers.py             # background Qt/napari thread worker helper
    ├── data_io.py             # lazy memmap load & atomic versioned save
    ├── io_adapters.py         # TrackMate, CTC & GEFF (.zarr) adapters, streaming stacker
    ├── channels.py            # extra fluorescence channels (lazy memmap loading)
    ├── dialogs.py             # startup dialogs (column mapping, treatment)
    ├── treatment.py           # treatment-phase logic (control/treated/washout)
    ├── curation_ops.py        # curation operations (merge, swap, flags, lineage)
    ├── analysis.py            # centroids, anomalies, morphology, per-track summary
    ├── cells.py               # nucleus <-> whole-cell pairing and the CII table
    ├── refine.py              # assisted refine of a painted label (Otsu in the paint)
    ├── lineage.py             # genealogy (classification, validation, relinking)
    ├── triage.py              # confidence scoring and the triage queue
    ├── validation.py          # validation-sample session and reliability plot
    ├── validation_dialog.py   # Qt window for sample validation
    ├── review.py              # persistence of reviewed lineages
    ├── validated.py           # persistence of individually validated cells
    ├── triage_review.py       # persistence of triage checkboxes
    ├── fluorescence.py        # fast bbox-cropped intensity, C/N, Haralick & LBP engine
    ├── readout_cache.py       # per-frame incremental cache (C/N, texture, morphometry)
    ├── exports.py             # derived export tables (features, windows, summary, frame_summary)
    ├── biostats.py            # inferential tests, Kaplan-Meier, CIF, IMT, sisters, events, pulses, foci
    ├── aggregator.py          # multi-experiment pooling & SuperPlots (Lord et al. 2020)
    ├── inter_rater.py         # inter-rater agreement (Cohen's kappa, division F1)
    ├── audit.py               # action audit log
    ├── stats.py               # statistics, plots & publication vector export
    ├── tree_plot.py           # lineage tree plot
    ├── track_plots.py         # track-plot utilities
    ├── ui.py                  # napari viewer and workflow wiring
    ├── ui_panels.py           # auxiliary panels (diagnostics, triage, relink, timeline)
    ├── ui_dialogs.py          # SuperPlot, inter-rater & publication export dialogs
    ├── ui_widgets.py          # live cell [A] summary card & next-anomaly navigator
    └── ui_sections.py         # modular collapsible panel layout builder
```

Experiment data (CSV, mask, image) lives **outside** this tree, in the folder you
pass as an argument; the tool works inside that folder and never overwrites the
input files (curated results are saved as `*_curated` files next to them).

---

## Running

If you installed from PyPI, use the command the installer put on your PATH:

```bash
napari-trace /path/to/experiment_folder
```

From a clone, the equivalent entry point is `run_curator.py`, run from the
directory that contains `curator/`:

```bash
python run_curator.py /path/to/experiment_folder
```

The folder argument is optional. Without it, a folder-picker dialog opens and
you point it at the experiment folder:

```bash
napari-trace
```

From there the tool follows the loading flow described below: it finds the CSV,
mask and movie in that folder, asks you to confirm the column mapping and opens
napari. Nothing is copied: what the tool needs is added to the same folder, and
your original CSV and mask are never written to.

### Command-line arguments

| Argument | Description |
|---|---|
| `folder` (positional) | Folder containing the CSV, mask and image. |
| `--csv PATH` | Point at the CSV/TXT explicitly (skips auto-discovery). |
| `--mask PATH` | Point at the mask `.tif` explicitly. |
| `--image PATH` | Point at the image `.tif` explicitly. |
| `--channel PATH` | Add an extra fluorescence channel (TIF stack, frame folder, or multi-channel TIF). Repeatable; display-only, never modified or saved. |
| `--auto-thresholds` | Default. Derive jump/length thresholds from the dataset. |
| `--no-auto-thresholds` | Use fixed thresholds (40 px jump, 20-frame minimum). |

Pointing at each file directly:

```bash
napari-trace --csv tracks.csv --mask labels.tif --image raw.tif
```

---

## Input data

Three inputs from the same experiment (same frame count, same image size):

1. **Tracking table** — a `.csv` or `.txt`. Supported formats:
   - Generic CSV from any tracker (you map the columns at load time).
   - TrackMate CSV (auto-detected).
   - Cell Tracking Challenge `res_track.txt` (no header, columns `L B E P`:
     label, begin frame, end frame, parent).
2. **Segmentation mask** — a `.tif` stack (T×H×W, one integer label per cell) or
   a folder with one `.tif` per frame.
3. **Raw image** — the microscopy movie, also a `.tif` stack or a folder of frames.

**Optional — extra fluorescence channels.** Any number of additional channels
(e.g. a cleaved-Caspase-3 apoptosis reporter, a FUCCI cell-cycle indicator, a
viability dye, ERK-KTR, 53BP1) can be loaded alongside the movie. Two storage
conventions are accepted, and the tool handles either:

- **Separate files / folders, one per channel** — each its own TIF stack
  (T×H×W) or its own folder of per-frame TIFs. Auto-discovered inside the
  experiment folder when the file/folder name contains a channel token
  (`caspase`, `fucci`, `gfp`, `mcherry`, `dapi`, `_ch1`, …), or passed
  explicitly with `--channel`.
- **A single multi-channel TIF** — one stack carrying a channel axis (T×C×H×W
  or T×H×W×C); the channel axis is detected and split into one layer each.

Each channel is tagged at import (the "Fluorescence channels" dialog) with a
display **color** and an optional **measure** flag. These channels are
**never** treated as segmentation — the single nuclear mask (the tracking
mask) is always the segmentation, and channels stay out of the mask, the ID
pool and the tracking table regardless of the measure flag. An unmarked
channel is pure read-only context; a marked one is additionally passed
through the fluorescence engine to produce per-cell intensity/ratio/texture
columns in the export tables (see "Fluorescence channels & features" under
Statistics tools). They load hidden so they don't obscure the curation view;
toggle them with `v` (see shortcuts).

If your CSV already has an outcome column (`outcome`, `fate`, ...) or a parent
column (`parent_id`, `mother_id`, ...), it is detected and preserved.

---

## The loading flow

1. **Work in place.** The tool works inside the folder you open; nothing is
   copied, so large stacks are not duplicated on disk. It adds only what it
   needs there: `curator_meta.json`, the curated table and mask
   (`<csv>_curated.csv`, `<mask>_curated.tif`, written on the first save or
   relabel), a stack built once from a per-frame folder when the mask or image
   is given that way, and the `backups/` and `exports/` folders. The original
   CSV and mask are never overwritten; reopening the folder loads the curated
   files (recorded in `curator_meta.json`). A mask stack the tool built from a
   frame folder is already its own file, so it is saved directly. A
   `<name>_curated` folder made by an older version is still reused when you
   open the original folder, so earlier curation is not lost.
2. **File discovery.** The tool tries to find the CSV (names containing
   "track"), the mask (names containing "mask"/"label"/"seg") and the image (the
   remaining `.tif`). Anything it cannot resolve is requested through a dialog;
   for mask and image it asks whether the source is a **Stack** (one TIF file)
   or a **Folder** of per-frame TIFs. The same Stack / Folder question appears
   when adding a channel, a whole-cell mask or a raw source.
3. **Column mapping** (CSV only). The "Map CSV columns" dialog asks which of your
   columns are Track ID, Frame, X and Y, pre-filled with guesses from common
   names. CTC `.txt` files skip this step.
4. **Mismatch warning.** If image and mask differ in frame count or size you get
   a non-blocking warning. You can proceed, but area and centroid measurements
   will be wrong if the inputs are genuinely mismatched.
5. **Mask ↔ track_id check.** The tool needs each cell's mask painted with its
   `track_id` (clicks, focus and every mask-derived feature — area, morphometry,
   fluorescence — rely on it). If the mask instead uses per-frame segmentation
   labels, a dialog reports the low match and offers to relabel the mask (by each
   row's centroid) so pixel value == `track_id`; the corrected mask is written
   as the curated mask (the original mask file is untouched). Declining leaves the mask as-is (mask-derived features
   would be NaN).
6. **Automatic thresholds** (default). The anomaly thresholds are derived from
   the data: the maximum per-frame jump is the 99.5th percentile of observed
   displacement times 1.5, and the minimum valid track length is 5% of the movie
   (never below 3 frames). Use `--no-auto-thresholds` for fixed values.
7. **Treatment setup.** The "Treatment setup" dialog defines whether the movie is
   all control or has a treatment window.
8. **Automatic flags on load.** Before you touch anything: any track that is a
   parent of another is flagged Mitosis; a cell that touches the border and
   shrinks to nothing before the end is flagged Exit; legacy/foreign outcome
   labels are translated to the internal vocabulary. Automatic flags never
   overwrite an outcome you already set, but they are heuristics — review them.

---

## Core concepts

**Layers.** `raw_video` (grayscale image), `cell_mask` (colored labels),
`tracks` (trajectories), `ids` (numeric labels), plus one image layer per extra
fluorescence channel when supplied (hidden by default, toggled with `v`). Two
side tabs: **Curation tools** and **Statistics**.

Within each tab the tools are grouped into **titled, collapsible sections**
(SETUP, NAVIGATION & VIEW, BASIC CURATION, OUTCOME FLAGS, LINEAGE, DIAGNOSTICS &
EXPORT on the curation tab; QUICK STATISTICS, TEMPORAL GRADIENT, TRAJECTORY
PLOTS, CUSTOM PLOT, FLUORESCENCE on the statistics tab). Click a section title
to fold or unfold it, so the groups you are not using stay out of the way. The
selection inputs ([A]/[B], progress) and the statistics calibration/filters sit
in a fixed header above the sections and are always visible. The rarely-used
groups (SETUP, DIAGNOSTICS & EXPORT, and the advanced plot builders including
FLUORESCENCE) start collapsed.

**The two working IDs, [A] and [B].** Most operations act on one or two IDs in
the input boxes. [A] is the primary target / mother; [B] is the destination /
daughter. Fill them by clicking in the viewer:

- **Shift + click** → puts that cell's ID in **[A]**.
- **Ctrl + click** → puts that cell's ID in **[B]**.

**Outcomes.** Each cell can have one final outcome: Mitosis, Exit, Death,
Senescence (does not count as a cell leaving the field), or Ambiguous (a deliberate "reviewed but none of the
above"). An empty outcome means the cell is not curated yet. Tables flagged
before 0.12 used a single `Death/Senescence`; it is kept as it is (nothing can
tell which one it was), still counts as a cell leaving the field, appears under
both the Death and the Senescence filters, and is split by re-flagging the cell.

**Lineage.** The mother→daughter relationship is stored in `parent_id`. A family
is the whole connected genealogy; its root is the oldest ancestor. Linking a
mother to a daughter flags the mother as Mitosis.

**Reserved ID ranges.** Normal editable IDs: 1 to 999,999,999 (up to 9 digits,
so tables curated with the old "Re-sequence tree" op still fit). Quarantine
(evicted or flagged cells, ignored in diagnostics and exports; their table rows
are dropped on save, their mask pixels are kept): 1,000,000,000 to 1,499,999,999.
A transient offset from 2,000,000,000 is used only while relabelling and never
reaches disk. Unpaired whole-cell labels start at 3,500,000,000. Everything stays
below the uint32 mask limit (about 4.29e9).

**Nuclear morphometry (NII).** From the mask, the tool computes per cell and
frame the Nuclear Irregularity Index after Filippi-Chiela et al. (2012):
`NII = aspect − area/box + radius_ratio + roundness`, where aspect = major/minor
axis, area/box = object area ÷ bounding-box area, radius_ratio = max÷min
centroid-to-boundary radius, and roundness = perimeter² ÷ (4·π·area). A perfect
disc sits near 2.2; irregular, elongated or multilobed nuclei score higher. The
NII and its components are available as statistics (trajectory timeseries, custom
plot via the per-track summary) and in the export tables.

**NII variants.** Two biases of the classic columns are measured on shapes of
known perimeter. The default perimeter (scikit-image, 4-connectivity, numerically
equal to a polygon through the boundary pixel centres) reads +4.9 % on a disc of
radius 30 px and −5 % on a 20 px square; `perimeter_crofton` stays within 1 % on
discs of radius ≥ 30 px. Area/box uses the image-axis bounding box, so it drops
when an object turns diagonal without changing shape; `area_box_rot` uses the
minimum rotated rectangle. The variants are extra columns (`roundness_crofton`,
`area_box_rot`, `nii_crofton`, `nii_rot`, `nii_rot_crofton`) and never replace
the originals, so earlier NII values stay reproducible. Which perimeter
Image-Pro Plus uses is not stated in its manual beyond "polygonal outline";
compare on your own objects before mixing values from the two programs.

**Whole-cell mask and CII.** A second label mask, covering the whole cell, can be
added next to the nucleus mask. A nucleus is linked to the cell that contains
the largest share of its pixels, if that share is at least the *minimum nucleus
fraction* (default 0.5). A cell with one nucleus is **paired**; a cell with two
or more is **multinucleated** (a binucleated cell, a division before
cytokinesis, or two cells fused by the segmenter): it is listed for review, but
every nucleus stays linked to it. The cell takes the smallest `track_id` among
its nuclei, so a cell with one nucleus carries that nucleus's ID; a cell with no
nucleus gets an ID from 3,500,000,000 upward, so it can never collide with a
track. The cell itself has no trajectory: the nucleus tracks are not changed.
The link is stored in the table per frame and track (`cell_label`, and
`cell_link` = `auto` or `manual`): automatic links are recomputed from the
masks on every pairing, manual ones (set by hand) are kept. All of this exists
only when a whole-cell mask is loaded; without one the table gets no cell
columns. The Cellular Irregularity Index (Quaiato de Oliveira
et al. 2025, CellMorph) is the same formula as the NII applied to the cell:
`CII = aspect − area/box + radius_ratio + roundness`.

**Undo.** Every operation is undoable with **Ctrl+Z** or the Undo button; the
history holds the last 10 actions. Operations that rewrite the whole movie
snapshot the entire stack; the rest snapshot only the frames they touch.
Curator operations and brush edits share **one timeline**: Ctrl+Z undoes the
latest of either, in the order they happened, whichever layer is selected
(napari's own brush undo would otherwise take Ctrl+Z whenever a mask layer is
active). Brush redo (Ctrl+Shift+Z) is off on the mask layers, because a redone
stroke would be missing from that timeline.

---

## Keyboard shortcuts

Most-used tools have single-key shortcuts so you can curate without leaving the
canvas. They act on the current **[A]**/**[B]** selection and the current frame,
exactly like the matching buttons (selection still comes from Shift/Ctrl+click).

Each tool's button also shows its key in brackets (e.g. `Merge (...)  [g]`), so
the shortcut is discoverable from the panel.

The shortcuts are registered with `overwrite=True`, so they always fire even when
napari binds the same key. The **manual-painting keys are deliberately left to
napari**: the number row (Labels layer modes) and the brush keys keep their
napari meaning, so painting masks by hand is unaffected. The one change is `m`
(new label) on the nucleus layer: it gives the next unused track ID from the
curator's pool instead of napari's "largest label + 1", which would land in the
quarantine range once quarantined IDs exist.

| Key | Action |
|---|---|
| `Shift` + click | Set **[A]** (target / mother); on a whole-cell mask, the nucleus linked to that cell |
| `Ctrl` + click | Set **[B]** (destination / daughter); on a whole-cell mask, the nucleus linked to that cell |
| `d` | Flag **[A]** as Mitosis (division) |
| `w` | Flag **[A]** as Exit (left the field) |
| `k` | Flag **[A]** as Death |
| `h` | Flag **[A]** as Senescence |
| `b` | Flag **[A]** as Ambiguous |
| `c` | Clear flags of **[A]** |
| `g` | Merge **[A]** into **[B]** (whole movie) |
| `s` | Swap / cut from this frame onward |
| `Shift` + `s` | Local swap (this frame only) |
| `n` | Relabel **[A]** mask to a new ID |
| `y` | Sync masks (this frame) |
| `x` | Delete **[A]** (this frame) |
| `l` | Link mother **[A]** → daughter **[B]** |
| `f` | Toggle Focus mode |
| `Shift` + `f` | Toggle Lineage focus |
| `v` | Toggle extra fluorescence channels on/off (group) |
| `Shift` + `v` | Cycle which single channel is shown solo |
| `.` | Jump to next unreviewed lineage |
| `,` | Jump to next cell without lineage |
| `Ctrl` + `Z` | Undo (curator operations and brush edits, latest first) |
| `Ctrl` + `S` | Save all (atomic, optional backup) |

Because the shortcuts are single keys on the canvas, a stray keypress while a cell
is selected can apply an unintended edit; `Ctrl+Z` reverts it.

---

## Curation tools

### Setup

**Set treatment / phases.** Opens the treatment dialog. *Control* makes the whole
movie control. *Treated* takes a start and end frame: frames before the start are
`control`, between start and end are `treated`, after the end are `washout` (no
washout if the end is the last frame). Treatment bands are shaded in the
time-based statistics plots.

> Example: a 0–200 movie treated from frame 50 to 120 → frames 0–49 control,
> 50–120 treated, 121–200 washout.

### Navigation and view

**Focus mode.** Isolates **[A]** only: hides every other mask, shows just its
trajectory and label. Click again to turn it off.

**Lineage focus.** Like focus mode, but highlights the **whole family** of [A]:
the ancestral root and every descendant. Useful for auditing a division tree at
once.

**Show tracks layer.** The trajectory layer is the most expensive thing to draw.
Cycles AUTO (draw only in focus/lineage views or when the dataset fits, up to
~60,000 vertices) → ON (always) → OFF (never). Switch to OFF if the screen
freezes on a large dataset.

**Mark this lineage as reviewed.** Marks the family of [A] (by root) as reviewed;
this persists across sessions in `lineage_review.json`. The "Lineages reviewed:
X / Y" indicator tracks progress.

**Jump to next unreviewed lineage.** Moves the viewer to the oldest cell of the
first family not yet marked reviewed. The engine of the "review family by family"
workflow.

**Jump to next cell without lineage.** Moves to the next cell ahead of the
current frame that has no outcome and no lineage — i.e. one not yet touched.

**Shuffle colors.** Re-randomizes label colors. Purely visual.

**Undo.** Reverts the last operation (also Ctrl+Z).

### Basic curation

**Merge (A becomes B across the movie).** Merges track [A] into [B] across the
whole movie. Daughters that pointed at [A] are repointed to [B] so the lineage
follows the rename. Use it when the tracker split one cell into two IDs.

> Example: cell 8 becomes cell 19 mid-movie by mistake. [A]=8, [B]=19, Merge.

> Dissolving a false mitosis: if [A] and [B] are in a mother–daughter
> relationship (e.g. a "division" of cell 1 into 2 and 3 was really a
> segmentation artefact and 1 and 2 were the same cell), merging them proves the
> division never happened. The merge therefore **dissolves the whole division**:
> every other daughter (here cell 3) is detached (`parent_id = -1`) and the
> mother's Mitosis flag is cleared. Self-loops and divisions that an edit leaves
> impossible (mother gone, daughter born at/before the mother) are repaired the
> same way after every structural edit (merge, swap, relabel, exterminate).

**Swap / cut (from here onward).** From the current frame on, swaps labels [A]↔[B]
in every later frame. If [B] is empty, a new ID is reserved, turning the action
into a cut ("from here on this is a new identity"). Outcomes and parent of the
swapped segment are cleared from the cut point on, since the identity changed.
Daughters born at/after the cut frame follow the swap; daughters born earlier keep
their original mother.

> Swap example: at frame 60 the tracker swapped cells 4 and 7. Go to frame 60,
> [A]=4, [B]=7, Swap. Cut example: from frame 90 cell 4 is actually a new cell.
> Go to frame 90, [A]=4, [B]=0, Swap.

**Local swap (this frame only).** The same, but only on the current frame.

**Relabel mask (new ID).** Renames the whole [A] track to a fresh ID, clearing
outcome and parent. Daughters of [A] are repointed to the new ID.

**Sync masks (this frame).** Reconciles the table with the mask on the current
frame: recomputes centroids, updates X/Y, adds rows for masks present but not in
the table, and removes rows for table entries with no mask. Use it after editing
masks by hand in napari.

**Sync masks (whole movie).** The same across all frames. Can be slow on large
movies.

**Harmonize colors.** Two actions: (1) splits disconnected blobs — if a label
appears as two separate components in one frame, the largest keeps the ID and the
smaller pieces get new IDs (flagged for review); (2) forces the mask value to
match the track ID. Use it to clean up fragments after other operations.

**Delete cell [A] (this frame).** Deletes [A] from the current frame only.
Keyboard shortcut: **X**.

**Exterminate track [A] (whole movie).** Deletes [A] from every frame. Daughters
that pointed at it lose their mother (`parent_id = -1`). The napari tracks layer is
updated in place after every edit (including this one), so it no longer disappears
from the layer list when a track is exterminated.

**Rescue orphan masks.** Scans all frames for masks present in the
image but absent from the table and creates a new row with a new ID for each one.

**Auto-tracking (ID [A] only).** Consolidates [A] across the movie in three
phases: (1) where the mask of A splits into several components, identify which
island is A and which is another track B by recorded centroids and auto-swap, or
keep only the largest component; (2) absorb any track whose centroid falls on an A
pixel, merging it into A — daughters of an absorbed track are repointed to A so
they are not orphaned; (3) fill gaps and recompute the centroid frame by frame.
Use with care on large datasets: it iterates over every frame.

### Outcome flags (act on [A])

- **Mark: MITOSIS**
- **Mark: EXIT**
- **Mark: DEATH**
- **Mark: SENESCENCE**
- **Mark: AMBIGUOUS** — a deliberate "reviewed, none of the above".
- **Clear flags of ID [A]** — removes any outcome from [A].

> Example: you followed cell 22 and saw it die at frame 140. [A]=22, Mark: DEATH.

### Lineage / genealogy

**Link mother [A] → daughter [B].** Records [B] as a daughter of [A] and flags [A]
as Mitosis. Before linking it checks for impossible configurations (a cell cannot
be its own mother; both must exist; a daughter cannot be born at or before its
mother).

The manual link is the final word, but it confirms before overwriting. If the
daughter already has a different mother, or the mother already has two daughters,
a dialog explains exactly what will be overwritten and waits for OK. On OK the
daughter is reassigned (and, when over capacity, the latest-born existing daughter
is detached to make room); on Cancel nothing changes.

> Example: cell 5 divides into 12 and 13. Link [A]=5, [B]=12, then [A]=5, [B]=13.
> If you later link [A]=5, [B]=20 while 5 already has two daughters and 20 already
> has another mother, you get a confirmation listing both before it proceeds.

**Edit lineage of [A].** Opens a dialog that shows the
lineage of the cell in [A] and lets you edit it visually in one place, instead of
juggling the [A]/[B] boxes and separate buttons. It displays the cell's parent
(`Parent = <id>` or none) and the list of its daughters, and offers:

- **Add as daughter** — type an ID in "Target ID" and add it as a daughter of the
  current cell.
- **Remove selected daughter** — detach the daughter selected in the list.
- **Set as parent** — type an ID in "Target ID" and make it the parent of the
  current cell.
- **Remove parent** — detach the current cell from its mother.

Double-clicking the parent or a daughter jumps the viewer there and re-centers the
editor on that cell, so the dialog doubles as a small lineage browser. Every change
goes through the same operations as the buttons above, so the confirmation dialog
still appears when an edit would override an existing mother or a third daughter,
and undo/audit behave identically. Removing a parent does not clear the mother's
Mitosis flag (it may still have another daughter); clear it explicitly with "Clear
flags of ID [A]" if needed.

> Example: put 5 in [A], open the editor. You see `Parent = none` and daughters
> `12, 13`. Type 20 in Target ID and click "Add as daughter"; if that would exceed
> two daughters you get the confirmation. Double-click daughter 12 to jump to it and
> continue editing 12's own lineage.

**Cut post-mitosis ghosts.** After a mother divides it should not continue to
exist. This finds mothers still present from the frame a daughter was born and
cuts that ghost segment to a new ID (clearing outcome and parent).

**Show lineage tree plot.** Draws the genealogies, largest families first. Nodes
are labelled with a readable genealogy path derived from `parent_id` — the first
family is `1`, its daughters `1.1` and `1.2`, granddaughters `1.1.1`, `1.1.2`, and
so on (ordered by birth frame), with the real `track_id` shown small beside it.
The vertical axis is time (frames, or hours once the time axis is set): each dot
sits where the cell first appears, its line runs to its last frame, and divisions
are drawn with right angles. Dots and lines are coloured by how long the cell was
seen (blue short, red long). The end of each line says why it ends: an arrow
when the cell is still there in the last frame, a bar when it left the field
(both times are only a minimum: the cell was alive when it stopped being seen),
an X when it died, a square when it became senescent, a plus for a pre-0.12
`Death/Senescence` not yet re-flagged, nothing when it divided.
This is a display-only translation: no IDs or masks are rewritten (so nothing can
collide with the reserved ID ranges), and the labels always reflect the current
lineage. Side controls set the maximum number of families (default 60) and whether
to include single-cell families (flagged cells with no relatives, off by default).
Very large trees are truncated to stay legible.

**Validate lineage topology.** Reports biologically impossible configurations: a
mother with more than two daughters, a daughter appearing at/before its mother, or
a mother still alive after dividing. It only reports; it does not fix.

### Whole-cell mask and assisted refine

Both live in collapsed sections of the panel.

**WHOLE-CELL MASK.**

- **Add whole-cell mask...** takes a folder of per-frame masks
  (matched to the movie frames by file name, like extra channels) or a single
  stack, checks that its shape equals the nucleus mask, and copies it into the
  working folder. It is reloaded automatically when the session is reopened.
  **Focus mode, lineage focus and the flag x-ray** also apply to the cell layer:
  only the cells linked to the focused nuclei stay visible (a nucleus of a
  multinucleated cell shows that cell). This relies on the links, so run the
  pairing first.
- **Minimum nucleus fraction** sets the pairing rule (see Core concepts).
- **Pair nuclei <-> cells and review** links the nuclei to the cells (manual
  links kept), writes the links into the table and repaints the cell layer:
  each cell takes the smallest `track_id` among its nuclei in every frame, so a
  cell paired for the whole movie keeps one constant ID. A cell with no nucleus
  gets a temporary ID from 3,500,000,000 upwards, renumbered on each pairing.
  One Ctrl+Z puts the previous cell IDs and links back. It then opens a list of
  multinucleated cells (marked when they sit near a division), unpaired nuclei
  and orphan cells, with counts and the linked fraction per frame. Double-click
  jumps to that frame and nucleus and selects the cell's label on the cell
  layer, ready to repaint. Repaint the cell layer, then run the review again:
  automatic links are recomputed from the masks every time.
- **Edit cell <-> nuclei of [A]** opens a small window on the cell of nucleus
  [A] in the current frame, listing the nuclei linked to it (`auto` or
  `manual`; double-click jumps). Choose the range (**This frame**, **From this
  frame on**, **Whole movie**), then **Remove selected nucleus from this cell**,
  **Attach nucleus to this cell** (type its ID; frames where the cell is absent
  are skipped and counted) or **Back to automatic**. Each edit is stored as a
  manual link, survives later pairings and is undone with one Ctrl+Z.
- On **SAVE ALL** the table gains `cell_label`, `cell_link`, `pair_status`
  (`paired`, `multinucleated`, `unpaired`), `n_nuclei`, `cell_area_px`,
  `cyto_area_px` (cell minus every nucleus inside it),
  the cell shape columns (`cell_perimeter`, `cell_aspect`, `cell_area_box`,
  `cell_radius_ratio`, `cell_roundness`), `cell_cii` and its variants
  (`cell_roundness_crofton`, `cell_area_box_rot`, `cell_cii_crofton`,
  `cell_cii_rot`, `cell_cii_rot_crofton`). Each cell is measured once and its
  values repeat on the row of every nucleus linked to it: for statistics per
  cell, drop duplicates on (`frame`, `cell_label`). The relabelled cell mask is
  written back (backed up first when backup is on) and the pairing fraction is
  recorded in the measurement provenance.

**REFINE PAINTED CELL.** The principle comes from the reference
mode of CloMA (labsinal/CloMA).

1. Pick the layer (**Nucleus mask** or **Whole-cell mask**) and the **threshold
   image** (the channel where the object is bright). Changing the layer in that
   box selects it and turns on napari's *preserve labels*, so a thick brush
   paints only over background and does not eat the neighbours (tick it in the
   layer controls if you keep the default layer).
2. **Start painting session (this frame)** remembers the frame as it is now and
   switches the layer to paint mode. On the nucleus mask, if you Shift+clicked a
   cell before starting, the brush already carries its ID.
3. Paint as many cells as you want in that frame:
   - a **badly segmented cell**: paint thick over it with its own ID (set it with
     the picker button in the layer controls or the label box; the `l` key is
     the curator's Link shortcut, not napari's picker). It keeps its ID.
   - a **cell nobody segmented**: press **New cell ID** (or `m` on the
     nucleus layer) and paint it. On the nucleus mask the ID comes from the
     curator's pool, so it was never used by any track.

   Catch some background around each cell: the threshold needs both classes.
4. **Finish: refine the painted cells** compares the frame with the copy taken
   at Start and refines only the labels whose pixels changed. For each one it
   computes Otsu on that label's pixels only, keeps those above it, fills holes
   and keeps the largest connected piece; the rest of its paint goes back to
   background. Cells you did not touch are not changed. On the nucleus mask the
   frame is then synced with the table (centroids updated, new cells get a row).
   The panel lists each label as *fixed* or *new*, and any label that could not
   be refined (for example a flat paint) with the reason. One Ctrl+Z reverts the
   refine and the sync; further Ctrl+Z undo the brush strokes.

Painting done in other frames during a session is kept but not refined: run one
session per frame.

It assumes the object is brighter than its surroundings (fluorescence); on
phase contrast or bright field it is not expected to work.

### Diagnostics and export

**Open diagnostics panel.** A window with four tabs; double-clicking a listed cell
jumps to its frame and selects it.

- **Distributions** — histograms of track lifetime, per-frame displacement (with
  the jump-threshold line) and divisions per frame.
- **Flagged cells** — clickable lists of short tracks, tracks with temporal gaps,
  tracks with impossible jumps, and lineage violations. Tracks that already have a
  final outcome are not reported as short or gapped, which avoids a flood of false
  positives on a curated dataset.
- **Morphology** — cells with anomalous shape (see the morphology button).
- **Mass balance** — frame transitions where the change in cell count is not
  explained by divisions, exits/deaths or border entries. A positive residual
  suggests a spurious division or an appearing object; a negative one suggests a
  merge or a disappearing cell.

**Open triage queue.** Scores each track from 0 to 1 (1 =
trustworthy) and lists the worst cells first with score and reason. The queue is
driven by a **tracking-error score** built only from within-track inconsistencies
— an impossible single-frame jump (likely ID swap), a temporal gap, an abrupt area
step (fusion/leak, e.g. a merge-split that fakes a mitosis), or an outcome that
contradicts the trajectory. **Population deviation** (how far a track sits from the
dataset's own distribution in area, motility and lifetime, via robust median + MAD)
is computed as a **separate** score and is **not** mixed into the queue: a cell
that is merely unusual is not evidence that it is wrong, so atypicality alone never
sends a cell to review. Cells far from the population are instead listed in a
**Biological outliers** section of the dialog for inspection — this is where real
rare phenotypes (a giant cell, an unusually long-lived one, a hyper-motile one)
show up without being mislabelled as errors. Each review row has a **checkbox**:
tick it once you have triaged that cell. The ticks are **saved between sessions**
(in `triage_review.json`, created on first use, so old curations get it from the
first reopen) and the dialog shows a "triaged X / N" counter. You review the
worst, **bulk-accept**
the confident remainder (above the cutoff, default 0.85, non-destructive — it only
logs that those cells left the queue), then **draw a validation sample** to validate
that batch. The penalty weights, the cutoff and the deviation parameters are
defaults at the top of `triage.py`; pass `blend_deviation=True` to `triage_queue`
to fold deviation back into the score (the legacy combined behaviour). The
"no outcome yet" penalty is **scaled by annotation coverage**: on a mostly
uncurated dataset it is near zero (almost everything is uncurated, so it carries
no information) and it grows back to full as you curate, so a lone uncurated
straggler in a finished dataset becomes notable again. The dialog summary reports
the current coverage.

**Detect identity swaps.** Finds frame transitions where two nearby
tracks most likely exchanged labels. A clean swap leaves no jump, no gap and
conserves the cell count, so the per-track checks miss it; this looks instead for
two co-existing tracks whose next-frame assignment is cheaper when **swapped** (A
lands where B was and vice versa). When per-frame area is available, each row is
marked (★) when **area continuity corroborates** the swap (A inherits B's area and
vice versa), which separates a real label swap from two cells that merely cross
paths. It does **not** edit anything: double-click a row to jump to the transition
with the pair loaded into **[A]** and **[B]**, then fix it with Swap/cut (`s`) or
Local swap (`Shift+s`). Search radius and cost margin are in the thresholds
(`swap_search_radius_px`, `swap_cost_margin`).

**Validation sample.** Step through 50 randomly sampled cells from the accepted
batch. Mark each OK; if one was wrong, edit it (any edit is captured) and mark OK.
A cell counts as an error if it was edited. When all are reviewed, **Show
reliability plot** shows global calibration (confidence score vs observed error
rate against the ideal line) and per-feature reliability (error rate among cells
the tool flagged vs cells it considered clean, for area, motility, lifetime and
outcome). The result is an empirical error rate with a 95% Wilson confidence
interval — the defensible "we validated the auto-accepted set by random sampling"
argument for a paper.

**Assisted gap relinking.** For each track with a temporal gap, the tool
predicts where the cell should be in the missing frame and proposes the nearest
candidate within the search radius (60 px by default). Double-click previews;
Approve merges the candidate into the track across the gap. The **Gap predictor**
dropdown selects how the position is predicted:

- **linear** — extrapolation from the last two known points (the original
  behaviour).
- **spline** — a cubic **smoothing** spline fitted on up to five frames on each
  side of the gap. Because an unconstrained interpolating cubic overshoots on
  sparse, noisy points (it can fling the predicted centroid off-screen), this
  path is deliberately conservative: it smooths rather than interpolates, uses
  points on both sides of the gap, clamps every prediction to the flanking
  bounding box, and **falls back to linear** for long gaps (> 12 frames), when
  fewer than four flanking points exist, or when `scipy` is unavailable.

**Fill gaps.** A separate tool that, instead of
reconnecting an existing track, **synthesizes new centroid rows** for the same
track in the frames it was missing, using the same predictor (spline by
default). The synthesized rows carry a position but no mask and are marked with
an `interpolated` column, so area/morphometry stay blank for them and any
statistic that needs a real segmentation can exclude them; migration, MSD and
directionality, which only need centroids, become continuous across the gap.
Review per track (double-click to preview the first filled frame) and Approve
one, or Approve ALL. Gaps longer than the limit are skipped, on the assumption
that a long disappearance is more likely a genuine exit/re-entry than a dropout
worth inventing positions for.

**Detect segmentation errors.** Flags cells with anomalous shape:
area far above the frame median (robust median + MAD test, factor 3.5) suggesting a
merge; solidity below 0.85 suggesting a concave/leaked mask; eccentricity above
0.98 suggesting a thin fragment. Opens on the Morphology tab.

**Export cell [A] video.** Writes a cropped `.mp4` (a 50 px window around the
centroid) that follows [A] with its mask highlighted. Requires `imageio`.

**Export presentation.** Records an `.mp4` of the whole napari screen,
frame by frame, exactly as displayed. Requires `imageio`.

**SAVE ALL (atomic).** The final step. It runs a pre-save quality filter
(detects anomalous tracks and asks whether to quarantine and save clean -- the
rows leave the table, the masks are kept under quarantine IDs and can be brought
back with "Rescue orphan masks" -- ignore and save with errors, or cancel),
checks for duplicate IDs (same cell twice in one frame) and refuses to save if
any exist, backs up the current files to `backups/<timestamp>/` (unless "Keep a
backup of the previous files on save" is unticked), writes atomically (temp file + rename), recomputes border
contact and area against the final mask, and reloads from disk. It writes the
curated CSV and mask (`*_curated`), never your original files.

After saving, it also writes a set of **derived export tables** into an
`exports/` subfolder (best-effort: a failure here never affects the saved CSV).
For both the full dataset and the **validated subset**, it writes:

- `<base>_validated_cells.csv` — the main table restricted to validated tracks.
- `<base>_features.csv` (+ `_validated`) — one row per (track, frame) with
  per-frame nuclear morphometry (area_px, perimeter, circularity, aspect,
  area_box, radius_ratio, roundness, NII, plus shape descriptors eccentricity,
  solidity, extent, orientation, axis_major_length, axis_minor_length),
  per-step migration (step displacement, cumulative path, net-from-start,
  instantaneous speed) and, for every **measured** fluorescence channel, its
  per-compartment intensity/texture columns (see "Fluorescence channels &
  features" under Statistics tools). Also carries a per-track **`lifetime`**
  column (`(last_frame − first_frame + 1) × frame interval`, or the real elapsed
  hours once the time axis is set) written on a single
  row — the cell's **middle-of-life** frame — with NaN on every other row, so a
  mean of the column gives one value per cell and survives trimming of the
  first/last frames in a later cleanup.
- `<base>_fluorescence.csv` (full dataset only, written when at least one
  channel is marked "measure") — the same (track, frame) key restricted to
  just the fluorescence columns, for quick loading without the rest of the
  feature table.
- `<base>_windows.csv` (+ `_validated`) — one row per (track, frame), with a
  **sliding window of N frames centred on that frame** (**N set by "Window for
  accumulated export", default 7**). The window is N *frames*, not N rows: a
  track with a hole gets fewer rows in the windows that touch it, and
  `n_frames` says how many (it is also smaller near the track ends). The window
  accumulates the variation: displacement, delta path, persistence, area_cv,
  area_slope (per time unit, like speed_mean), path, net, speed_mean, and the
  per-window mean and delta of every feature (including NII). Neighbouring rows
  share most of their frames, so they are **not independent observations**: do
  not feed the rows of one cell to a test as if they were.
- `<base>_summary.csv` (+ `_validated`) — the per-track statistics summary.

**Time unit of the exports.** With the time axis set (frame times read from the
file names), every time column of `features`, `windows` and `summary` is in
**hours**: lifetime, speed, speed_mean, area_slope and the summary's
mean_speed from the real acquisition times; the motility metrics (diffusion,
persistence, turning angle, anomalous exponent) from the lag in frames times
the modal frame interval, which equals real time unless frames are missing
from the stack. Without the time axis, they are in the unit of **Frame
interval** (minutes in the Statistics tab). The provenance file
`<base>_measurement_provenance.json` records which one in `time_unit`, and the
Statistics tab's **Export per-track summary (CSV)** follows the same rule as
`<base>_summary.csv`; the on-screen plots stay in Frame-interval units. Up to
0.13.5 the summary stayed in frame-interval units even with the time axis set,
while `features` was in hours.

A cell is **validated** when its whole lineage was marked reviewed (all of the
family's cells are then included) or when it was individually confirmed in a
validation sample. This applies on the **next save** of any session, including
curations already in progress.

---

## Statistics tools

The **Statistics** tab. All figures open in separate matplotlib windows.

### Calibration and filters

- **Pixel size (µm/px)** — leave at 1.0 to work in pixels; set it to report
  distances and areas in micrometers. Affects every distance/area metric.
- **Frame interval (min/frame)** — leave at 1.0 to work in frames; set it to
  report time in minutes. Affects every temporal metric.
- **Exclude border-touching points** — when on, removes rows where the cell
  touches the frame border (partial measurements) from every plot.
- **Exclude interpolated frames** — when on, removes the
  synthesized centroid rows created by the gap-fill tool from every plot and from
  the per-track summary. Off by default (including them is the point of filling a
  gap). Toggle it to generate the same centroid-based figure — migration, MSD,
  directionality — with and without the imputed frames, e.g. to show that a fill
  did not distort a reported number, without leaving the tool. The two exclude
  boxes are independent and compose.
- **Window for accumulated export (default 7)** — the window length (in frames)
  used for the `<base>_windows.csv` accumulated table written on SAVE ALL.
- **Plot NMA** — a scatter of area (Y) against the
  Nuclear Irregularity Index (X) with **one point per (track, frame)**, so each
  nucleus contributes a point for every frame it lived; points are coloured by the
  track's final outcome. Only rows of the table are drawn (no orphan or
  quarantined masks), and the two exclude boxes above apply. This reproduces the area-versus-NII view of the NMA
  method and is handy for spotting senescent (large, regular), apoptotic (small,
  regular) and irregular (high-NII) populations.
- **Compare cell [A] vs dataset** — opens a **paginated** window with
  **one metric per page** (Previous/Next), so nothing is squished. Each page shows
  the distribution of that metric as **violin/density plots** for several groups
  (All cells, Mitotic, Non-mitotic, and Control/Treated/Washout when present),
  with the cell in [A] drawn as a red line and its **robust Z-score per group**
  under each violin. The page title flags the cell as an **OUTLIER** when its
  robust Z against all cells is ≥ 3, so you can tell at a glance, characteristic
  by characteristic, where the cell stands out. Covers migration, area and the
  nuclear-morphometry metrics (including NII).
- **Cell [A] over time** — a window with everything known about the cell in
  [A], one row per frame: the curation table, the nuclear shape (area,
  perimeter, NII and its terms), the whole-cell shape when a whole-cell mask is
  loaded (`cell_` columns, CII and its variants, for the cell linked to that
  nucleus in each frame) and any fluorescence measured but not yet saved. Shapes
  are computed from the current masks, not from the last save. Above the table,
  a line plot of the column picked in **Plot**, with the current frame marked
  and gap-filled frames as open dots. Click or drag on the plot, use the slider
  under it, or click a row to move the movie through the cell's frames, so the
  image changes together with the plot; with **Follow cell** on (default) the
  view stays centred on the cell. The window follows a new [A], the current
  frame and every edit. **Focus** turns the viewer's focus mode on for that
  cell (only its mask, ID and track are shown) and stays in step with the Focus
  mode button. **Save CSV**
  writes the table of that cell. Speed, MSD and other whole-trajectory measures
  stay in the exports.

### Quick statistics

Each button works on the per-track summary (one row per cell), except where noted.

- **Lifetime** — boxplots of lifetime by treatment phase and by mitotic vs
  non-mitotic.
- **Migration** — boxplots of mean speed, net displacement and directionality
  (net displacement / total path length; near 1 = straight) by treatment.
- **Motility** — boxplots of diffusion coefficient (from an MSD fit at short lags,
  2D convention MSD = 4·D·t), persistence time (from velocity autocorrelation
  decay), mean turning angle, and confinement ratio, by treatment. Every lag is
  a real frame difference: a track with a hole (a dropped detection, or rows
  removed by the exclude boxes) is no longer read as if its rows were
  consecutive frames, and turning angles only use one-frame steps.
- **Area** — boxplot of mean area by treatment plus a mean-area-over-time curve
  with treatment bands. Area is measured from the mask, for the rows of the
  table only (no orphan or quarantined masks), honouring the exclude boxes.
- **Population growth curve** — unique cells per frame over time, with treatment
  bands. Works on the raw table.
- **Outcome distribution** — bar chart of how many tracks ended in each outcome.
- **Division events over time** — divisions per frame, one event per mother at
  the birth frame of her daughters, with treatment bands. (Before 0.13.6 each
  daughter was counted, so totals were doubled.)
- **Mean squared displacement (MSD)** — ensemble MSD vs time lag (lags are real
  frame differences); the slope indicates diffusive, sub- or super-diffusive
  motion.
- **Export per-track summary (CSV)** — one row per cell with every computed metric
  (lifetime, total distance, net displacement, speed, directionality, mean/max
  area, diffusion, persistence, turning angle, confinement, `anomalous_exponent`
  (MSD power-law exponent: ~1 = normal diffusion, <1 = sub-, >1 = super-diffusive),
  outcome, mitotic flag, first/last frame, plus mean nuclear morphometry:
  `mean_nii` and the mean of each component). This is the file you take to
  external analysis.

### Temporal-gradient boxplot

**Plot boxplot + temporal gradient.** One box per group (median/quartiles over all
cell-frame pairs) with one point per cell per frame overlaid, jittered inside the
box and colored on a blue→red gradient by frame (blue = early, red = late), so any
temporal drift shows as a color trend inside each box. Choose the quantity (Y)
— area or any numeric column — and how to group the boxes (X): `final_outcome`,
`treatment`, `is_mitotic` or `time` (time windows). Area is read for the rows of
the table only, honouring the exclude boxes.

> Example: Y = area, X = final_outcome shows the area distribution of cells that
> ended in Mitosis vs Exit vs Death, and whether area drifts over time (by color)
> within each group.

### Trajectory plots (one line per cell)

**Plot trajectories.** One line per cell, colored by final outcome (Mitosis green,
Exit blue, Death red, Senescence purple, Ambiguous orange, old
`Death/Senescence` brown), with the treatment window shaded. The
type is set by **Plot type**:

- **timeseries** — one quantity (`area_px`, a velocity column, `perimeter`,
  `circularity`, the nuclear-morphometry columns `aspect`, `area_box`,
  `radius_ratio`, `roundness`, `nii`, ...) vs frame; `perimeter`, `circularity`
  and the morphometry/NII columns are computed from the mask on demand.
- **cumulative** — running accumulation along each track of the chosen quantity:
  with a quantity selected it shows the **cumulative change of that quantity**
  (including `nii` and the other morphometry columns, computed from the mask on
  demand); with no quantity it falls back to cumulative euclidean displacement
  (the distance odometer). Earlier builds ignored the quantity here and always
  drew the odometer — that is fixed.
- **spider** — each cell's X/Y trajectory translated to start at the origin.
- **window** — a centered rolling-window statistic. The window is N *frames*
  around each point, so it never stretches across a hole in the track;
  `speed_mean` divides each step by the frames it really spans.

The horizontal axis is the **frame** number (the treatment band is in frames
too), whatever the Frame interval; up to 0.13.5 it was labelled "min" while
showing frames. Smoothing is a centred moving average over the points that
exist (it used to pad the line ends with zeros and bend them down).

Auxiliary controls: window metric (`persistence`, `area_cv`, `area_slope`, `path`,
`net`, `speed_mean`, and the NII-variation metrics `nii_mean`, `nii_cv`,
`nii_slope` — the within-window mean, coefficient of variation and trend of the
Nuclear Irregularity Index), window size (default 11), smoothing (timeseries
only), max tracks (longest first, 0 = all), and label track IDs at line ends.
All plot titles, axes and legends (including outcome names) are in English, and
quantity titles are shown with friendly names (e.g. `nii` → "Nuclear Irregularity
Index").

### Custom plot

**Plot custom.** Free choice of axes and grouping. Pick the data source (per-frame
table or per-track summary), the X and Y columns, how to group (`none`, frame,
track_id, treatment, outcome, is_mitotic depending on source), the kind (scatter or
line), the line aggregation (mean, median, sum, count) and whether to show the
legend.

> Example: source = per-track summary, X = lifetime, Y = mean_speed, group by
> treatment, kind = scatter — shows whether longer-lived cells move slower, split
> by treatment phase.

Readouts measured in the session (**Compute C/N ratio**, **Measure nuclear
texture**) join the per-frame table of every plot as soon as they are computed:
their columns appear in the Y lists of the temporal gradient, the trajectory
timeseries and the custom plot, without saving first.

In every plot that draws one mark per cell (the boxplots of Lifetime,
Migration, Motility and Area, the NMA scatter, the temporal gradient, the
trajectories and the custom plot), hovering a line or point shows its track,
and the frame when the point is one cell in one frame.

**C/N ratio over time** and **Nuclear texture over time** (QUICK STATISTICS)
open a window with the readout of every cell over time, one line per cell; it
also opens by itself after each measurement. **Plot** picks the column.
Hovering a line shows its track; clicking a line puts that track in [A] and
highlights it; clicking or dragging elsewhere moves the movie, and the current
frame is marked on the plot. **Focus** turns on the focus mode for the
selected cell. Both readouts are cached per frame, so a new measurement
recomputes only the frames whose masks or links changed.

### Fluorescence channels & features

The **FLUORESCENCE** section (collapsed by default) drives the fluorescence
engine: for each marked channel and (track, frame), intensity/texture are
measured in three mask-derived compartments — **nuc** (the nuclear label
itself), **ring** (a cytoplasm annulus around it) and **cell** (nuc + ring).
The ring is grown outward from the nucleus and never overlaps the nucleus
itself or a neighboring cell's nucleus, so a tightly packed field does not
bleed one cell's signal into another's ring.

- **Add fluorescence channel…** — load an extra channel without restarting: pick
  a single TIF **stack** or a **folder of per-frame TIFs** (same as the mask and
  image), tag its color and "measure" flag, and it is added as a layer and
  **recorded in the experiment folder** (a stack picked from another folder is
  copied in; a frame folder becomes one stack), so it reloads automatically in
  later sessions (recorded in `curator_meta.json`).
- **Configure channels…** — re-open the tag dialog for the
  channels already loaded to change a color or toggle the "measure" flag on/off
  at any time (e.g. to stop a channel from dumping its full per-compartment set
  into `<base>_features.csv`). The change takes effect on the next **SAVE ALL**
  and is remembered across sessions for button-added channels. The interactive
  C/N ratio and nuclear texture buttons work regardless of this flag.
- **Cytoplasm channel** and **Nucleus channel** — two separate pickers so both
  roles are selected at once, whatever the markers are. The C/N ratio button and
  the ring preview use the cytoplasm channel; the nuclear texture button uses the
  nucleus channel.
- **Cytoplasm ring width (px)** (`dilation`) and **ring gap from nucleus (px)**
  (`gap`) — the ring starts `gap` px outside the nuclear boundary and is
  `dilation` px wide. Defaults are 2 px dilation, 1 px gap.
- **Background ROI (cell-free)** — a picker with two automatic strategies plus
  any Labels or Shapes layer:
  - `(auto: non-cell median)` (default) — median intensity of pixels outside
    every cell in that frame. Robust to a single bad pixel, but on a
    nucleus-only mask "outside every nucleus" still contains cytoplasm, so it
    can read a bit high in a confluent field.
  - `(auto: image min)` — the frame's single darkest pixel. Unaffected by
    confluence (it doesn't care how much of the frame is cytoplasm), but
    fragile to one hot/dead/noise pixel skewing the estimate.
  - any drawn Labels/Shapes layer over a genuinely empty region — the median
    inside it is used instead of either automatic strategy, and always wins
    when selected.
  Neither automatic strategy is strictly better; pick whichever matches the
  dataset's failure mode. The channel/ROI pickers refresh automatically as you
  add or remove layers.
- **Ring geometry: ellipse-fit** — a checkbox switching
  how the cytoplasm ring is built. Off (default) dilates the nucleus's real,
  possibly irregular contour. On, an ellipse is fitted to the nucleus
  (centroid, orientation and axis lengths) and the ring is built from the
  ellipse's boundary instead — more stable for concave or oddly-shaped nuclei,
  at the cost of ignoring the nucleus's real shape when sampling the
  surrounding cytoplasm. Either way the nucleus itself is always measured on
  its real segmentation; only the ring's geometry changes. Applies to the ring
  preview and both buttons below (harmless, with no effect, for the nuclear
  texture, which never reads the ring).
- **Preview ring on a random nucleus** — opens a small-multiples figure showing
  the ring growing (dilation = 1, 2, 3, ...) on one real nucleus from the
  movie, in the currently selected geometry, overlaid on the channel and with
  neighboring nuclei shaded, so you can sanity-check the parameters against the
  actual cell density before running a full measurement.
- **Compute C/N ratio** — for the selected
  **Cytoplasm channel**, computes the ring/nucleus (cytoplasm/nucleus) intensity
  ratio per (track, frame) — both median- and mean-based, and both directions
  (C/N and N/C) — plots the median-based C/N per track, adds all four ratio
  columns to the export, and writes `<base>_<channel>_cn_ratio.csv`. For a
  translocation reporter such as ERK-KTR, a high C/N (low N/C) indicates active
  signalling driving the reporter out of the nucleus, per the ring/annulus
  convention (Regot et al. 2014; Kudo et al. 2018).
  When a whole-cell mask is loaded, a second cytoplasm estimate is added next to
  the ring, never in its place: the paired cell minus every nucleus, giving
  `<channel>_cytocell_*` statistics and `<channel>_cn_ratio_cellmask` /
  `<channel>_cn_ratio_cellmask_mean`. Ring and cell mask sample different
  cytoplasm (a thin perinuclear band against the whole cell), so compare the two
  ratios on your data before adopting either.
- **Measure nuclear texture** — for the selected **Nucleus channel**, computes
  nuclear median intensity, its standard deviation and coefficient of variation,
  plus the Haralick texture set. For a foci marker such as 53BP1, a more
  textured (grainier) nucleus indicates more/brighter foci than a uniformly
  diffuse one. Writes `<base>_<channel>_nuclear_texture.csv`.

Both buttons accumulate their result in memory and merge it into
`<base>_features.csv` on the next **SAVE ALL**; they do not write to the main
tracking table.

**Only edited frames are recomputed.** Each readout CSV doubles as a cache: next
to it, `<same name>.cache.json` holds the parameters used and a fingerprint of
every frame (nucleus mask, paired whole-cell mask, channel image and the
nucleus-to-cell links). Clicking a button again, or **SAVE ALL**, recomputes
only the frames whose fingerprint changed and keeps the rest; changing any
parameter (channel, ring, background, ellipse, neighbour gap, ROI) recomputes
the whole movie. The unit is the frame, not the cell, because a cell's numbers
depend on its whole frame: the automatic background is measured outside every
nucleus and the ring keeps clear of neighbours, so editing one cell can change
another. Reopening a session loads the cached readouts back into the plots and
exports without recomputing; frames whose masks changed since the cache was
written are left blank until the next click or save. Measured on a synthetic
movie of 60 frames of 1024 × 1024 with 150 nuclei: 218 s for the first C/N, 1.6 s
when nothing changed, 5 s after editing one frame (the whole-cell pairing, when
a cell mask is loaded, adds its own time). Texture keeps the intensity range of
its last full run, so recomputed frames stay comparable with the kept ones;
delete the `.cache.json` to start from a fresh range. Signal drift is relative
to the first frame and is always recomputed on the whole movie.

The channels marked **measure** follow the same rule on **SAVE ALL**: their
features (intensity in every compartment, Haralick and LBP texture) are cached
per frame in `exports/<base>_<channel>_measure_cache.csv` and its `.cache.json`,
so a save re-measures only the frames edited since the previous save. Measured
on a synthetic movie of 20 frames of 1024 × 1024 with 150 nuclei: 141 s for the
first save, 7 s when nothing changed, 16 s after editing one frame (about 8 s of
that is the morphometry of the export, which is not cached). The intensity and
LBP columns match a fresh measurement exactly; Haralick keeps the range of the
last full run, as above.

Every per-compartment intensity statistic and every ratio is
**background-subtracted** first: a per-frame background is subtracted and
clipped at zero, using whichever strategy the **Background ROI** picker selects
(see above). Haralick texture is computed on the raw (not background-subtracted)
nuclear intensity, scaled by its own 1st/99th-percentile range.

The columns produced for every marked channel, in `<base>_features.csv` /
`<base>_fluorescence.csv`, are:

- `<channel>_<compartment>_<stat>` for `compartment` in `nuc`/`ring`/`cell` and
  `stat` in `mean`/`median`/`sum`/`min`/`max`/`std`/`p90`.
- `<channel>_cn_ratio` / `<channel>_cn_ratio_mean` — ring ÷ nucleus (the
  cytoplasm/nucleus ratio used by KTR reporters), median- and mean-based.
- `<channel>_nc_ratio` / `<channel>_nc_ratio_mean` — the reciprocal direction
  (nucleus ÷ ring). Each of the four ratio columns is computed directly (not as
  one another's reciprocal) with its own zero-guard, so a ring or nucleus
  reading of exactly 0 after background subtraction only blanks the ratio that
  actually divides by it.
- `<channel>_hara_contrast` / `_correlation` / `_energy` / `_homogeneity` /
  `_entropy` — Haralick texture (gray-level co-occurrence matrix, 16 gray
  levels, averaged over 4 angles) computed on the nuclear ROI.

---

## Generated files

Everything is added to the experiment folder itself (or to an older
`<experiment>_curated` folder, when one exists):

| File | Purpose |
|---|---|
| `<csv>_curated.csv`, `<mask>_curated.tif` | The curated table and mask, overwritten on each save. The original files stay as they are. |
| `<folder>_stack.tif` | Only when the mask or image was given as a folder of frames: the stack built from it once. |
| `curator_meta.json` | Marks the folder as a curation session. |
| `backups/<timestamp>/` | Copy of the files before each save (when "Keep a backup of the previous files on save" is ticked, the default). |
| `<base>_wholecell_stack.tif` or the copied cell-mask file | Working copy of the whole-cell mask, relabelled on save (paired cells carry the `track_id`). |
| `curation_audit.log.csv` | One row per action (timestamp, action, IDs, detail). |
| `lineage_review.json` | Which lineages (by root) you marked reviewed. |
| `cell_validation.json` | Which individual cells you confirmed in a validation sample. |
| `triage_review.json` | Which triage-queue cells you ticked off as triaged. |
| `exports/<base>_*.csv` | Derived tables. On SAVE ALL: `validated_cells`, `features`, `windows`, `summary`, `frame_summary` (per-frame colony mean/std/median across all cells, each also as a `_validated` copy), plus `fluorescence` when a channel is marked "measure". Written immediately by their buttons: `<channel>_cn_ratio`, `<channel>_nuclear_texture`, `<channel>_foci` (LoG foci count, mean intensity & area fraction, also merged into `features.csv` on save), each with a `.cache.json` of per-frame fingerprints where cached. |
| `curator_session.log` | Structured session log for troubleshooting errors or warnings. |
| `.curator_autosave/` | Temporary crash-recovery table snapshot written periodically when edits are unsaved; deleted automatically on SAVE ALL. |

The saved CSV uses the internal schema (`track_id`, `frame`, `pos_x`, `pos_y`,
`outcome`, `parent_id`, `continuous_label`, `treatment`, `at_border`, `area_px`)
and is read back as such when you reopen the folder. If you used the
gap-fill tool, an extra `interpolated` boolean column marks the synthesized rows
and round-trips with the file.

---

## Recommended first-time workflow

1. Run on the experiment folder and confirm the column mapping.
2. Set the treatment (or leave it as control).
3. Keep automatic thresholds.
4. Open **Diagnostics** to see distributions and flagged-cell lists. On a large
   dataset, go straight to the **Triage queue**.
5. Use Shift/Ctrl+click to select IDs and the basic/lineage tools to fix swaps,
   merges, orphans and lineages. Mark outcomes.
6. Use **Lineage focus** + **Mark reviewed** + **Jump to next unreviewed** to sweep
   family by family.
7. Run **Validate lineage topology** and the **Mass balance** tab to catch what
   slipped through.
8. (Large datasets) bulk-accept the confident batch and validate with the random
   sample.
9. **SAVE ALL.**
10. Open the **Statistics** tab, calibrate pixel/frame, then generate figures and
    export the summary.

---

## Headless CLI & batch workflows

All batch utilities run **without importing Qt or opening a display** (safe on headless servers and clusters):

```bash
# Re-run all derived exports (features, windows, summary, frame_summary) + optional Parquet / CTC / GEFF
napari-trace export ./exp_01 --pixel-size 0.65 --frame-interval 10 --parquet --ctc ./ctc_out --geff ./exp_01.zarr

# Score tracks and write a triage queue table
napari-trace triage ./exp_01 --cutoff 0.7 --out triage.csv

# Compute per-track summary, or per-frame colony summary (--by-frame)
napari-trace summary ./exp_01 --out summary.csv
napari-trace summary ./exp_01 --by-frame --out colony_by_frame.csv

# Pool multiple curated experiments preserving biological replicates and render a SuperPlot
napari-trace aggregate ./ctrl_1 ./ctrl_2 ./ctrl_3 ./tmz_1 ./tmz_2 ./tmz_3 \
  --condition Control --condition Control --condition Control \
  --condition TMZ --condition TMZ --condition TMZ \
  --metric lifetime --validated --out pooled.csv --plot superplot.svg

# Inter-rater agreement between two curated sessions of the same movie (Cohen's kappa & division F1)
napari-trace compare ./session_curator_A ./session_curator_B --frame-tol 2 --out agreement.json
```

---

## Known limitations

- **Performance on large movies.** Harmonize, auto-tracking, rescue orphans and
  whole-movie sync iterate over every frame and, in places, row by row; they can
  take minutes on long movies with many cells. The trajectory layer is the
  heaviest to draw — set it to OFF if the screen freezes.
- **Memory on full-movie operations.** Merge, exterminate and harmonize snapshot
  the whole stack for undo; the history keeps the last 10 steps.
- **Swap / cut clears outcomes** of the swapped segment from the cut point on. If
  you had already set an outcome there, set it again.
- **The pre-save quality filter removes tracks from the table** if you choose
  "Quarantine and save clean". Their masks are kept under quarantine IDs and can
  be brought back with "Rescue orphan masks" (one new ID per frame, so the track
  identity has to be rebuilt). Tracks with a final outcome are exempt from the
  short/gap checks, but the jump check still applies to any track.
- **Pairing is geometric only.** A nucleus belongs to the cell that covers most
  of it; nothing checks biology. Edits to either mask are per frame.
- **The orientation-independent area/box is slower without OpenCV.** With the
  `align` extra installed it uses `cv2.minAreaRect`; without it, a pure
  SciPy fallback roughly doubles the save time of the morphometry.
- **Automatic flags on load are heuristics.** Every mother becomes Mitosis and
  every cell that shrinks at the border becomes Exit. Review these; they do not
  overwrite outcomes you already set.
- **Sync masks cannot carry lineage.** It reconciles the table with the mask and
  has no record of identity changes. If you repaint a mask from ID 21 to 45 by
  hand, sync sees 21 disappear and 45 appear as unrelated, orphaning 21's
  daughters. To rename a cell and keep its lineage, use merge or relabel, which
  repoint the daughters.
- **Genealogy labels are display-only.** The lineage tree shows readable paths
  (`1.1.2`) derived from `parent_id` at plot time; the stored `track_id` is
  unchanged. Datasets curated with the removed "Re-sequence tree" op may still
  carry large baked-in IDs (up to 9 digits), which the reserved-range layout
  accommodates; IDs beyond that are not expected.
- **The mismatch warning does not block.** If you proceed with image and mask of
  different sizes, area and centroid measurements will be wrong.
- **Extra channels are not checked for alignment.** A fluorescence channel whose
  frame count or size differs from the movie is still loaded (with a printed
  warning), so a mismatched channel will overlay misaligned — and, if it is
  marked "measure", its per-cell features will be measured against the wrong
  frame/geometry too. Unmarked channels stay display-only and never enter any
  measurement, so they cannot corrupt the data. Trust the overlay, and any
  measured feature, only when the channel matches the movie.
- **Channel-axis detection is heuristic.** For a single multi-channel TIF the
  channel axis is inferred (the small non-time, non-spatial axis). An unusual
  layout — e.g. a genuine channel count above 8, or a movie with very few frames
  — can be guessed wrong; in that case split the channels into separate files and
  pass them with `--channel`.
- **Interpolated rows are positions without masks.** The gap-fill tool
  synthesizes centroids, not segmentation: those rows have `area_px`/morphometry
  blank (NaN) and are marked `interpolated`. They make centroid-only statistics
  (migration, MSD, directionality) continuous across a gap, but a spline fill is
  still a model of where the cell *probably* was, not a measurement — treat long
  fills with the same caution as any imputation. Gaps beyond the length limit are
  left unfilled on purpose.
- **The spline predictor degrades to linear silently.** On long gaps, sparse
  flanking data, or a missing `scipy`, the "spline" option returns the linear
  prediction. This is intended (it prevents overshoot), but it means choosing
  "spline" does not guarantee a curved fill — the status message names the method
  actually used per fill.

---

## Changes in 0.14.2

- **Multi-treatment & multi-cycle phase schedules:**
  - `TreatmentDialog` (both on folder load and via **Set treatment**) now accepts an editable table of **one or more treatment/phase windows** (`name`, `start frame`, `end frame`) with configurable labels before the first treatment (default: `control`) and between/after cycles (default: `washout`, or custom e.g. `recovery`).
  - Supports sequential protocols (e.g. `starvation` → `TMZ` → `washout`), repeated treatment cycles (`TMZ` → `recovery` → `TMZ`), and overlapping co-treatments (combined automatically as `A + B`).
  - Persists the full schedule in `curator_meta.json` (`treatment_config`) so reopening a curated folder restores every phase and cycle; legacy single-window dicts (`{mode, start, end}`) remain 100% backward-compatible.
  - All time-axis plots (`growth`, `divisions`, `trajectories`, `track_plots`), group boxplots (`lifetime`, `migration`, `motility`, `temporal gradient`, `Compare cell`) and biostatistics (`Align t=0 to: phase:<name>` and `Paired phase transition`) support arbitrary custom phase names with distinct, deterministic colors.

---

## Changes in 0.14.1

- **Linux Qt dock width fix:** long status lines and dropdown items no longer widen the Curation / Statistics dock panels sideways on Linux (`QSizePolicy.Ignored` horizontally on wrapping status labels and combo boxes in `curator/ui_sections.py`). No number changes.
- **CI full git history:** GitHub Actions checkout now uses `fetch-depth: 0` so the regression comparison against `0.13.5` (`test_03_contiguous_tracks_unchanged`) runs on CI instead of skipping.

---

## Changes in 0.14.0

Major feature, performance and memory release (fully backward-compatible with folders curated by every earlier version — pre-0.10 sibling `_curated` folders, 0.10–0.11 `treatment`/`Death/Senescence` sessions, and 0.12–0.13.x sessions with whole-cell masks, recorded channels and v1 caches):

- **~24× faster fluorescence quantification:** `measure_intensity`, `haralick_features` and `lbp_features` now operate on per-nucleus padded bounding boxes (`label_bboxes`, safe for quarantined IDs ≥ 10⁹) instead of running dilations on the full frame per cell.
- **Faster `SAVE ALL` with incremental morphometry cache:** `nuclear_morphometry` runs once per save (shared across `features`, `windows` and `summary`) instead of three times, and is cached per frame (`readout_cache.morphometry_readout`).
- **Major lossless RAM reductions (bit-identical numbers):**
  - `haralick_features` streams frame-by-frame instead of allocating two full 3-D `float64` copies of the channel stack.
  - Full-stack undo/redo snapshots are compressed losslessly with `zlib` (level 1), and `merge`/`relabel_new`/`delete_track` snapshot only the frames actually touched.
  - Read-only raw movie and extra fluorescence channels use memory-mapped TIFF loading (`data_io.lazy_imread`), `readout_cache` uses zero-copy `_FrameIndexView`, `LAYER_XRAY` / `_cell_focus` use lazy per-frame dask views, `build_stack_from_files` streams frames with `TiffWriter`, `cells.link_cells` supports `in_place=True`, and video exports stream via `imageio.get_writer`.
- **Gap-aware anomaly & triage fixes:** `thresholds_from_dataset`, `detect_anomalies` jump checks and `triage._per_track_metrics` now account for real frame gaps (`dt`) consistently with the 0.13.6 motility fixes.
- **New scientific & statistical analyses (`curator.biostats` + Statistics tab):**
  - Automatic non-parametric tests (**Mann-Whitney U**, **Kruskal-Wallis + Holm-Bonferroni**, **Wilcoxon paired**, **Cliff's δ**) annotated on group plots.
  - Right-censored **Kaplan-Meier survival** (+ Mantel-Cox Log-Rank test) and **Competing Risks (Aalen-Johansen CIF)**.
  - **Inter-Mitotic Time (IMT) & generation analysis**, **sister-cell correlation** (Spearman ρ + fate concordance), **event-aligned trajectories** (`t = 0` at mitosis, death, senescence, exit, birth or treatment start), and **paired phase transition** slopegraphs.
  - **Signaling pulse detection** (`detect_pulses` + plot) and explicit **LoG nuclear foci counting** (`Count nuclear foci (LoG)` → writes `exports/<base>_<channel>_foci.csv`, adds columns immediately to all plot selectors, and merges into `features.csv` on `SAVE ALL`).
- **Per-frame colony summary export:** new `exports/<base>_frame_summary.csv` (and `_validated.csv`) written automatically on `SAVE ALL`, plus a dedicated **Export per-frame colony summary (CSV)** button in Statistics and `napari-trace summary --by-frame` in the CLI — one row per frame with `n_cells`, `n_divisions`, `total_area_px`, `colony_spread_px`, and `mean`/`std`/`median` across all cells for every numeric feature.
- **Multi-experiment SuperPlots & Inter-Rater Agreement:** new GUI dialogs (`Multi-experiment SuperPlot...`, `Inter-rater agreement...`, `Save last plot (SVG/PDF/PNG)...`) and matching CLI commands (`aggregate`, `compare`).
- **Curation UX & reliability:** unified **Undo/Redo (`Ctrl+Z` / `Ctrl+Y`)** including mask brush edits, periodic crash-recovery **autosave** (`.curator_autosave/`), live **cell `[A]` summary card**, **Jump to next anomaly (`a`)** shortcut, cancellable background workers (`curator.workers`) for heavy operations, and structured session logging (`curator_session.log`).
- **Interoperability & engineering:** **CTC** (`Export CTC format...`) and **GEFF (`.zarr`)** (`Export GEFF (.zarr)...`) export + optional **Parquet** export, validated **`npe2` plugin manifest** (`curator/napari.yaml`), headless **CLI**, synchronized `requirements.txt` version pins, `tests/` test layout, and GitHub Actions CI (`pytest` + `ruff`).

---

## Changes in 0.13.8

**Reopening a folder before its first save crashed** with `could not convert
string 'man_track0000.tif' to int64`. Building a stack writes a
`<stack>.frames.txt` sidecar listing the source frames; folder discovery took it
for the tracking table (`seg_tracked_stack.tif.frames.txt` sorts first and
contains "track") and read it as a CTC `res_track.txt`. Sidecars are now skipped
when looking for the table. No number changes. Regression test in
`test_frame_matching.py`.

---

## Changes in 0.13.7

Two crashes with **pandas 3** (pandas 2 was not affected; no number changes):

1. **"Cell [A] over time" crashed** when the table had any text column (e.g. a
   `cito_status` column): pandas 3 stores text as its own string type, which the
   dialog's numeric-column check could not read. Nullable columns (`Int64`, with
   missing values) also plot now.
2. **Sync and refine crashed on tables with integer positions**: pandas 3 no
   longer turns an integer `pos_x`/`pos_y` column into decimals when a centroid
   is written. Positions are loaded as decimals.

The click-through UI scripts (`test_ui_smoke.py`, `test_all_plots.py`) now run
inside the test suite (`test_ui_scripts.py`); before, `pytest` never ran them.

---

## Changes in 0.13.6

Corrections from a numerical audit (every one has a regression test in
`test_auditoria.py`). Numbers produced with 0.13.5 or earlier are affected as
described; the curated CSV and mask themselves are not.

1. **Quarantined masks no longer freeze the save.** scikit-image's `regionprops`
   allocates by the largest label *value*, so one quarantine ID (≥ 1e9) cost
   about 8 GB and minutes per frame in every shape measurement — including the
   export of the same "Quarantine and save clean". Labels ≥ 1e9 are now skipped
   by every whole-mask shape measurement (`analysis.tracked_plane`).
2. **Division count.** "Division events over time" and its printed total counted
   each daughter, doubling every division. It now counts one event per mother.
3. **Motility with holes in a track.** Diffusion coefficient, anomalous exponent,
   persistence time, turning angle, the ensemble MSD, the trajectory windows and
   the `windows` export used the row offset as the time lag. A track with a
   dropped detection — or rows removed by "Exclude border-touching points" /
   "Exclude interpolated frames" — was read as if its rows were consecutive
   frames (a straight 1 px/frame track with a 15-frame hole gave α = 1.42 instead
   of 2). Lags and windows are now real frame differences. Tracks without holes
   give exactly the old numbers.
4. **One time unit per export.** With the time axis set, `summary.csv` is now in
   hours like `features.csv` (it stayed in frame-interval units: a factor of 60
   with minutes). `time_unit` is recorded in the provenance file.
5. **Trajectory plots.** The time axis said "min" while showing frames; it now
   says frame. Smoothing no longer bends both line ends down.
6. **Mask-based plots use the table.** The mean-area-over-time curve, the NMA
   scatter and the area gradient read every label of the mask (orphans,
   quarantined cells) and ignored the exclude boxes. They now use the table's
   rows only.
7. **Mask relabel on load** (`mask pixel ≠ track_id` repair) could merge an
   untracked blob into a track whose ID equalled the blob's label; the blob now
   gets a fresh ID.
8. **One phase per cell.** "Compare cell [A]" put a cell that crossed control →
   treated in its first phase, the summary plots in its most frequent one. Both
   use the most frequent phase now.
9. `measure_intensity` defaults to the `far_from_cells` background, as
   documented (every caller in the tool already passed it explicitly).
10. `windows` export: `area_slope` is per time unit (it was per frame); the
    documentation now says the windows overlap.
11. `track_plots` follows the same outcome colours and rules as the Statistics
    tab, and its speed respects holes in the track.
12. "Outcome distribution" colours each bar by its outcome, not by its rank.
13. The mitosis-lifetime check reads a track's outcome by the same rule as the
    rest of the tool (first non-empty flag), not from the last row only.
