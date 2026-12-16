"""
napari UI assembly.

Builds the viewer, layers, the curation panel, the statistics panel (with the
customizable plots and the temporal-gradient scatter) and wires the navigable
diagnostics panel and the relink dialog.

All heavy logic is delegated to the tested core modules; this file is wiring
and presentation only. It is imported only inside the napari environment.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pandas as pd

# The curator runs inside napari's Qt event loop, so matplotlib figures should
# open in interactive Qt windows. Pin the Qt backend before any pyplot import
# below pulls in a (possibly non-interactive) default, so every stats/preview
# plot can actually be shown.
import matplotlib
try:
    matplotlib.use("QtAgg", force=True)
except Exception:
    pass

import napari
from magicgui.widgets import Container, PushButton, SpinBox, FloatSpinBox, Label, ComboBox, CheckBox
from napari.utils.notifications import show_info, show_error
from qtpy.QtWidgets import (QFileDialog, QMessageBox, QScrollArea, QDialog,
                            QWidget, QVBoxLayout, QGroupBox, QInputDialog)

from . import config
from .config import (
    COL_TRACK, COL_FRAME, COL_X, COL_Y, COL_OUTCOME, COL_PARENT, COL_TREATMENT,
    OUTCOME_MITOSIS, OUTCOME_EXIT, OUTCOME_DEATH, OUTCOME_AMBIGUOUS,
    OUTCOME_SENESCENCE, OUTCOME_DEATH_OR_SENESCENCE, FILTER_SENESCENCE,
    FILTER_ALL, FILTER_MITOSIS, FILTER_EXIT, FILTER_DEATH, FILTER_AMBIGUOUS,
    LAYER_RAW, LAYER_MASK, LAYER_TRACKS, LAYER_IDS, LAYER_XRAY, LAYER_CELL,
    MAX_ID_LABELS, MAX_TRACK_VERTICES, SHORT_TAIL_LENGTH,
    Thresholds,
)
from . import analysis, biostats, lineage, stats, curation_ops as ops, treatment as treat
from . import autosave, fluorescence, io_adapters, ui_dialogs, ui_sections, ui_widgets, workers
from . import readout_cache as rc
from . import cells as cells_mod
from . import exports
from .audit import AuditLog
from .review import LineageReview
from .validated import CellValidation
from .triage_review import TriageReview
from .dialogs import TreatmentDialog, ask_stack_or_folder
from .tree_plot import lineage_tree_figure
from .ui_panels import (DiagnosticsDialog, RelinkDialog, GapFillDialog,
                        CellPairingDialog, CellNucleiDialog, CellTimelineDialog,
                        ReadoutPlotDialog,
                        TriageDialog, SwapDialog,
                        LineageEditorDialog, CompareCellDialog)
from .validation_dialog import ValidationDialog
from . import triage as triage_mod
from . import validation as validation_mod


def _notification_buttons_take_no_focus():
    """Work around a napari 0.5.6 crash: clicking a notification's X killed napari.

    Clicking the X gives the button keyboard focus; the notification is then
    destroyed, Qt reports the focus change, and napari's ``_focus_changed``
    (napari/_qt/qt_event_loop.py) calls ``findChildren`` on the window while that
    notification is half-destroyed: "Windows fatal exception: access violation",
    and the process ends with no Python traceback. A synthetic ``click()`` does
    not move focus, so tests must use ``QTest.mouseClick`` to see it. Buttons
    that never take focus never trigger that path. Remove once napari fixes it.
    """
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QPushButton
    from napari._qt.dialogs.qt_notification import NapariQtNotification
    if getattr(NapariQtNotification, "_trace_no_focus", False):
        return
    orig = NapariQtNotification.__init__

    def __init__(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        for b in self.findChildren(QPushButton):
            b.setFocusPolicy(Qt.NoFocus)
    NapariQtNotification.__init__ = __init__
    NapariQtNotification._trace_no_focus = True


def build_viewer(state, images, csv_path, mask_path, work_dir,
                 treatment_config, thresholds: Thresholds, column_map,
                 channel_layers=None):
    """Construct and run the napari viewer around a CuratorState."""
    _notification_buttons_take_no_focus()

    audit = AuditLog(work_dir)
    review = LineageReview(work_dir)
    cellval = CellValidation(work_dir)
    triage_review = TriageReview(work_dir)
    max_frame = int(state.df[COL_FRAME].dropna().max()) if not state.df.empty else 0

    viewer = napari.Viewer()
    viewer.add_image(images, name=LAYER_RAW, colormap="gray", blending="additive")
    labels_layer = viewer.add_labels(state.mask, name=LAYER_MASK, opacity=0.5)
    state.attach_mask_layer(labels_layer)

    # Extra fluorescence channels: display-only image layers. They are added
    # ABOVE the raw movie with additive blending so a reporter (Caspase-3, FUCCI,
    # a viability dye) can be toggled on at the exact frame an anomaly is flagged.
    # They are intentionally NOT registered in state, the ID pool, update_visuals
    # or any save path -- they are read-only context, not segmentation. They
    # start hidden so they never obscure the curation view until asked for.
    # Normalize to a mutable list so the in-app "Add channel" button can append
    # to it and on_save / the measure export see the newly added channels.
    channel_layers = list(channel_layers or [])
    # The movie the segmentation was run on IS the nucleus channel -- that is
    # what the nuclear mask was drawn from. It is already on screen (added
    # above), so it gets a ChannelLayer purely so it can be treated like any
    # other measurable channel: given a raw measurement source, validated, and
    # recorded in the provenance. Without this the nuclear marker was the one
    # channel that could never be pointed at its own raw frames.
    from .channels import ChannelLayer as _ChannelLayer
    main_nucleus_layer = _ChannelLayer(name=LAYER_RAW, data=images,
                                       colormap="gray", role="nucleus")
    channel_layer_names = []
    for ch in channel_layers:
        try:
            lyr = viewer.add_image(ch.data, name=ch.name, colormap=ch.colormap,
                                   blending="additive", visible=False)
            channel_layer_names.append(lyr.name)
        except Exception as exc:
            show_error(f"Could not add channel '{ch.name}': {exc}")
    # Whole-cell (cytoplasm) mask: an untracked per-frame segmentation curated
    # with napari's own brush/eraser/fill on its Labels layer. Pairing with the
    # nuclei is recomputed from the two stacks when needed (curator.cells), never
    # stored, so the nucleus curation ops never have to know this layer exists.
    from . import data_io as _dio_cell
    cell_mask = {"layer": None, "path": None}

    def _add_cell_layer(arr):
        return viewer.add_labels(arr, name=LAYER_CELL, opacity=0.35)

    _CELL_XRAY = LAYER_CELL + "_focus"
    cell_focus = {"hid": False}

    class _LazyXRayArray:
        """Per-frame lazy mask view showing only ``keep_ids`` (avoids 3-D uint32 copies).

        Slices on demand when napari displays a single frame ``t`` (~1 plane in
        RAM instead of a full 3-D uint32 duplicate), and supports ``np.asarray`` /
        ``np.unique`` cleanly for inspection and tests.
        """

        def __init__(self, arr, keep_ids):
            self._arr = arr
            self._keep = np.asarray(sorted({int(i) for i in keep_ids}), dtype=arr.dtype)
            self.shape = arr.shape
            self.ndim = arr.ndim
            self.dtype = arr.dtype
            self.size = arr.size

        def __len__(self):
            return len(self._arr)

        def __getitem__(self, key):
            sub = np.asarray(self._arr[key])
            if self._keep.size == 0:
                return np.zeros_like(sub)
            return np.where(np.isin(sub, self._keep), sub, np.asarray(0, dtype=self.dtype))

        def __array__(self, dtype=None, copy=None):
            out = np.empty(self.shape, dtype=dtype or self.dtype)
            for f in range(self.shape[0]):
                out[f] = self[f]
            return out

    def _lazy_xray(arr, keep_ids):
        if getattr(arr, "ndim", 0) == 3:
            return _LazyXRayArray(arr, keep_ids)
        keep = np.asarray(sorted({int(i) for i in keep_ids}), dtype=arr.dtype)
        return np.where(np.isin(arr, keep), arr, 0)

    def _cell_focus(ids=None):
        """Mirror the nucleus focus on the whole-cell layer. After pairing a
        cell carries its nucleus' track_id, so the same IDs select it.
        ids None = show everything; one ID = napari's show_selected_label;
        several = an x-ray layer holding only those cells."""
        L = cell_mask["layer"]
        if L is None:
            return
        if ids is not None and cells_mod.COL_CELL_LINK in state.df.columns:
            # a nucleus of a multinucleated cell points at a cell named after
            # another nucleus: follow the stored link, not ID equality. Tables
            # saved before 0.12 have no cell_link: there ID equality still holds.
            sel = state.df[state.df[COL_TRACK].isin([int(i) for i in ids])]["cell_label"]
            ids = sorted({int(c) for c in sel if c > 0})
        many = ids is not None and len(ids) != 1
        L.show_selected_label = ids is not None and not many
        if L.show_selected_label:
            L.selected_label = int(ids[0])
        if many:
            xray = _lazy_xray(L.data, ids)
            if _CELL_XRAY in viewer.layers:
                viewer.layers[_CELL_XRAY].data = xray
                viewer.layers[_CELL_XRAY].visible = True
            else:
                viewer.add_labels(xray, name=_CELL_XRAY, opacity=0.35)
            if L.visible:
                L.visible, cell_focus["hid"] = False, True
            return
        if _CELL_XRAY in viewer.layers:
            viewer.layers[_CELL_XRAY].visible = False
        if cell_focus["hid"]:   # only undo what focus did, not the user's own toggle
            L.visible, cell_focus["hid"] = True, False
    _cell_meta = _dio_cell.read_meta(work_dir).get("cell_mask") or {}
    if _cell_meta.get("file"):
        _cp = os.path.join(work_dir, _cell_meta["file"])
        if os.path.exists(_cp):
            import tifffile as _tf_cell
            cell_mask["layer"] = _add_cell_layer(_tf_cell.imread(_cp).astype(np.uint32))
            cell_mask["path"] = _cp
        else:
            print(f"Recorded whole-cell mask missing, skipping: {_cp}")
    focus_active = {"on": False}
    # Lineage-focus view: like focus mode, but highlights the WHOLE family
    # (root ancestor + every descendant) of the selected cell. ``ids`` caches
    # the family set so update_visuals doesn't recompute it on every refresh.
    lineage_active = {"on": False, "ids": set(), "root": 0}
    # The colored tracks layer is the single most expensive thing to RENDER on
    # the real GPU for a dense movie (thousands of trajectories drawn every
    # frame). ``mode`` is "auto" (draw only when subset is small / focus),
    # "on" (always draw, heavy), or "off" (never draw).
    tracks_show = {"mode": "auto"}

    # Subscribers notified after every successful curation op, as
    # hook(action, ids, detail). Used by the validation pass to flag which
    # sampled cells were edited (i.e. where the automatic call was wrong).
    action_hooks = []

    # Accumulated interactive fluorescence tables (ERK-KTR / 53BP1). Each is a
    # per-(track,frame) DataFrame; on the next save they merge into features.
    extra_feature_tables = []

    # Real acquisition time per frame (curator.timeaxis). None until the user
    # points at the frame folder; every export then uses real hours instead of
    # assuming the stack index is a uniform clock.
    time_axis = {"table": None, "source": ""}

    def _relink_cells(label, edit=None):
        """Re-pair nuclei and cells (manual links kept), write the links into the
        table and repaint the cell layer; one Ctrl+Z reverts table and layer.
        ``edit(df)`` runs on the table first (the cell <-> nuclei window)."""
        L = cell_mask["layer"]
        data = L.data
        state.save_state(frames=[], label=label)          # table only
        if undo_order and undo_order[-1] is state:
            undo_order.pop()                              # replaced by the joint entry
        if edit is not None:
            edit(state.df)
        mf = float(cell_min_frac.value)
        # ponytail: relinks the whole movie on every edit (~6 s for 150 frames of
        # 1024x1024, 200 cells); relink only the edited frames if that lags.
        new, links, orphans, maps = cells_mod.link_cells(
            state.mask, data, mf, cells_mod.manual_links(state.df), in_place=True)
        state.df = cells_mod.apply_links(state.df, links)
        if new is not data:
            data[...] = new
        L.refresh()

        def _undo():
            state.undo()
            cells_mod.undo_relabel(data, maps)
            L.refresh()
            update_visuals()
        undo_order.append(SimpleNamespace(undo=_undo, undo_label=label))
        audit.record("relink_cells", detail=f"{label}; min_frac={mf:g}")
        update_visuals()
        return links, orphans

    def _image_layer_choices(widget=None):
        return [ly.name for ly in viewer.layers
                if ly.__class__.__name__ == "Image"]

    def _channel_stack_by_name(name):
        for ly in viewer.layers:
            if ly.name == name and ly.__class__.__name__ == "Image":
                return np.asarray(ly.data)
        return None

    def _measurable_layers():
        """Every layer that can be quantified: the nucleus movie + extra channels.

        Built fresh on each call because ``channel_layers`` is appended to at
        runtime by the "Add channel" button.
        """
        return [main_nucleus_layer] + list(channel_layers)

    def _layer_by_name(name):
        """The ChannelLayer behind a display layer name, if there is one.

        Measurement must read ``ChannelLayer.quant`` (the raw source when one was
        set), not the display array -- see channels.ChannelLayer. Returns None
        for anything with no ChannelLayer behind it, and the caller then falls
        back to the plain display array.
        """
        for L in _measurable_layers():
            if L.name == name:
                return L
        return None

    def _quant_stack_by_name(name):
        """The array to QUANTIFY for a channel name (raw source if one was set)."""
        L = _layer_by_name(name)
        if L is not None:
            return np.asarray(L.quant)
        return _channel_stack_by_name(name)

    def _measure_note(name):
        """One line stating what a channel's numbers will actually come from."""
        L = _layer_by_name(name)
        if L is None:
            return f"'{name}': measured from the displayed layer."
        if L.measurement_is_display:
            return (f"'{name}': NO raw measurement source set - measuring the "
                    f"DISPLAYED array. If that layer is contrast-enhanced or "
                    f"normalised, intensity ratios from it are not quantitative.")
        return (f"'{name}': measured from {os.path.basename(L.measure_source)} "
                f"({np.asarray(L.quant).dtype}).")

    # Background-ROI layer choices: three "(auto)" strategies plus any
    # Labels/Shapes layer the user draws to mark a genuinely cell-free region.
    # "far from cells" leads because it is the only automatic estimate that does
    # not count perinuclear cytoplasm as background -- the others drift upward as
    # the field fills up, which over-subtracts more and more over a timelapse.
    _ROI_AUTO_FARCELL = "(auto: far from cells)"
    _ROI_AUTO_MEDIAN = "(auto: non-cell median)"
    _ROI_AUTO_IMGMIN = "(auto: image min)"

    def _roi_layer_choices(widget=None):
        names = [ly.name for ly in viewer.layers
                 if ly.__class__.__name__ in ("Labels", "Shapes")
                 and ly.name not in (LAYER_MASK, LAYER_CELL)]
        return [_ROI_AUTO_FARCELL, _ROI_AUTO_MEDIAN, _ROI_AUTO_IMGMIN] + names

    def _background_mode_from_choice(name):
        """The automatic background estimator behind the picker's "(auto)" entries.

        Only meaningful when no actual ROI layer is selected (an explicit ROI
        always wins in fluorescence.measure_intensity regardless of this mode).
        """
        if name == _ROI_AUTO_IMGMIN:
            return "image_min"
        if name == _ROI_AUTO_MEDIAN:
            return "non_cell_median"
        return "far_from_cells"

    def _roi_from_layer(name):
        """Boolean cell-free ROI (H x W or T x H x W) from a Labels/Shapes layer.

        Returns None for either "(auto)" choice so measure_intensity falls back
        to the automatic background (see _background_mode_from_choice).
        """
        if not name or name in (_ROI_AUTO_MEDIAN, _ROI_AUTO_IMGMIN):
            return None
        h, w = state.mask.shape[-2:]
        for ly in viewer.layers:
            if ly.name != name:
                continue
            cls = ly.__class__.__name__
            if cls == "Labels":
                return np.asarray(ly.data) > 0
            if cls == "Shapes":
                try:
                    masks = ly.to_masks(mask_shape=(h, w))
                    return (np.any(masks, axis=0) if len(masks)
                            else np.zeros((h, w), bool))
                except Exception as exc:
                    show_error(f"Could not read ROI from '{name}': {exc}")
                    return None
        return None

    def _exports_dir_and_base():
        """(exports_dir, csv_base_name), creating the exports dir if needed."""
        import os
        out_dir = os.path.join(work_dir, "exports")
        os.makedirs(out_dir, exist_ok=True)
        return out_dir, os.path.splitext(os.path.basename(csv_path))[0]

    # ------------------------------------------------------------------
    # Shared inputs
    # ------------------------------------------------------------------
    id_a_input = SpinBox(name="ID_A", label="ID [A]:", value=0, max=2_000_000_000)
    id_b_input = SpinBox(name="ID_B", label="ID [B]:", value=0, max=2_000_000_000)
    flag_filter = ComboBox(name="Filter", label="Flag x-ray:",
                           choices=[FILTER_ALL, FILTER_MITOSIS, FILTER_EXIT, FILTER_DEATH,
                                    FILTER_SENESCENCE, FILTER_AMBIGUOUS])

    def current_frame():
        return int(viewer.dims.current_step[0])

    def clear_inputs():
        if not focus_active["on"] and not lineage_active["on"]:
            id_a_input.value = 0
            id_b_input.value = 0

    def finish(result, action="", ids=None):
        """Handle an OpResult: notify, refresh, audit, fan-out, clear."""
        if not result.ok:
            return show_error(result.message)
        update_visuals()
        show_info(result.message)
        if action:
            audit.record(action, ids=ids, detail=result.message)
            for hook in list(action_hooks):
                try:
                    hook(action, ids, result.message)
                except Exception:
                    pass
        clear_inputs()

    def jump_to(frame, track_id=None):
        viewer.dims.current_step = (int(frame), 0, 0)
        if track_id is not None:
            id_a_input.value = int(track_id)
            labels_layer.selected_label = int(track_id)

    def jump_and_focus(frame, track_id=None):
        """Jump to a cell AND enter single-cell focus mode on it.

        Used by the triage / validation dialogs so double-clicking a listed cell
        isolates it immediately (drops any lineage focus first).
        """
        jump_to(frame, track_id)
        if track_id is None or int(track_id) <= 0:
            return
        if lineage_active["on"]:
            lineage_active.update(on=False, ids=set(), root=0)
            btn_lineage_focus.text = "Lineage focus: OFF  [Shift+F]"
        focus_active["on"] = True
        btn_focus.text = f"Focus mode: ON (ID {int(track_id)})  [f]"
        labels_layer.selected_label = int(track_id)
        _update_reviewed_button()
        update_visuals()

    # ------------------------------------------------------------------
    # Visual engine
    # ------------------------------------------------------------------
    def update_visuals():
        df = state.df
        # Refresh the curation progress indicator.
        try:
            progress_label.value = "Progress: " + analysis.curation_progress(df)["text"]
        except Exception:
            pass
        if not df.empty:
            df[COL_OUTCOME] = df[COL_OUTCOME].fillna("").astype(str)
            df.loc[df[COL_OUTCOME] == "Start", COL_OUTCOME] = ""
            real = ~df[COL_OUTCOME].isin(["", "nan", "None"])
            if real.any():
                flag_map = df[real].groupby(COL_TRACK)[COL_OUTCOME].last()
                df[COL_OUTCOME] = df[COL_TRACK].map(flag_map).fillna("")
            else:
                df[COL_OUTCOME] = ""

        for name in (LAYER_IDS,):
            if name in viewer.layers:
                viewer.layers.remove(name)

        dv = df.dropna(subset=[COL_TRACK, COL_FRAME, COL_X, COL_Y]).copy()
        dv[COL_TRACK] = dv[COL_TRACK].astype(int)
        dv = dv[dv[COL_TRACK] > 0]

        if lineage_active["on"]:
            # Recompute the family each refresh so that links/cuts made while in
            # lineage mode are reflected immediately (cheap: O(tracks)).
            root = lineage_active.get("root", 0)
            if root:
                fam = lineage.family_of(df, root)
                lineage_active["ids"] = fam
            else:
                fam = lineage_active["ids"]
            dv = dv[dv[COL_TRACK].isin(fam)]
            # Hide every OTHER cell's mask too (like single-cell focus). A lineage
            # is many IDs, so show_selected_label (one label only) can't isolate
            # it; instead render an x-ray of just the family's labels and hide the
            # full mask layer.
            fam_ids = [int(t) for t in fam]
            labels_layer.show_selected_label = False
            labels_layer.visible = False
            xray = _lazy_xray(labels_layer.data, fam_ids)
            if LAYER_XRAY in viewer.layers:
                viewer.layers[LAYER_XRAY].data = xray
                viewer.layers[LAYER_XRAY].visible = True
            else:
                viewer.add_labels(xray, name=LAYER_XRAY, opacity=0.7)
            _cell_focus(fam_ids)
        elif focus_active["on"]:
            dv = dv[dv[COL_TRACK] == id_a_input.value]
            labels_layer.show_selected_label = True
            labels_layer.visible = True
            if LAYER_XRAY in viewer.layers:
                viewer.layers[LAYER_XRAY].visible = False
            _cell_focus([id_a_input.value])
        else:
            labels_layer.show_selected_label = False
            # pre-0.12 "Death/Senescence" shows under both, until re-flagged
            target = {FILTER_MITOSIS: [OUTCOME_MITOSIS], FILTER_EXIT: [OUTCOME_EXIT],
                      FILTER_DEATH: [OUTCOME_DEATH, OUTCOME_DEATH_OR_SENESCENCE],
                      FILTER_SENESCENCE: [OUTCOME_SENESCENCE, OUTCOME_DEATH_OR_SENESCENCE],
                      FILTER_AMBIGUOUS: [OUTCOME_AMBIGUOUS]}.get(flag_filter.value)
            if target is not None:
                ids = list(df[df[COL_OUTCOME].str.lower().isin([t.lower() for t in target])]
                           [COL_TRACK].dropna().astype(int).unique())
                dv = dv[dv[COL_TRACK].isin(ids)]
                labels_layer.visible = False
                xray = _lazy_xray(labels_layer.data, ids)
                if LAYER_XRAY in viewer.layers:
                    viewer.layers[LAYER_XRAY].data = xray
                    viewer.layers[LAYER_XRAY].visible = True
                else:
                    viewer.add_labels(xray, name=LAYER_XRAY, opacity=0.7)
                _cell_focus(ids)
            else:
                labels_layer.visible = True
                if LAYER_XRAY in viewer.layers:
                    viewer.layers[LAYER_XRAY].visible = False
                _cell_focus(None)

        if dv.empty:
            if LAYER_TRACKS in viewer.layers:
                viewer.layers.remove(LAYER_TRACKS)
            return
        dv = dv.sort_values([COL_TRACK, COL_FRAME])
        track_data = dv[[COL_TRACK, COL_FRAME, COL_Y, COL_X]].values

        # The tracks layer is the heaviest thing to render for a dense movie.
        # mode "off" never draws it; "on" always draws it (heavy); "auto" draws
        # it for focus/lineage views or when the dataset is small enough.
        small_enough = len(track_data) <= MAX_TRACK_VERTICES
        mode = tracks_show["mode"]
        if mode == "off":
            want_tracks = False
        elif mode == "on":
            want_tracks = True
        else:  # auto
            want_tracks = focus_active["on"] or lineage_active["on"] or small_enough
        if want_tracks:
            # Build the lineage graph for the tracks layer. Vectorized: restrict
            # mother links to mothers that are actually present in the view.
            graph = {}
            if COL_PARENT in dv.columns:
                present_tracks = set(dv[COL_TRACK].to_numpy().tolist())
                daughters = dv[dv[COL_PARENT] > 0].groupby(COL_TRACK)[COL_PARENT].first()
                for d_id, m_id in daughters.items():
                    if int(m_id) in present_tracks:
                        graph[int(d_id)] = [int(m_id)]
            tail = SHORT_TAIL_LENGTH if not small_enough else 40
            if LAYER_TRACKS in viewer.layers:
                # Update in place so the layer never disappears or loses its slot
                # in the layer list (e.g. after exterminating a track).
                tl = viewer.layers[LAYER_TRACKS]
                tl.data = track_data
                tl.graph = graph
                tl.tail_length = tail
                tl.visible = True
            else:
                viewer.add_tracks(track_data, name=LAYER_TRACKS, tail_width=2,
                                  tail_length=tail,
                                  color_by="track_id", colormap="turbo", graph=graph)
        else:
            if LAYER_TRACKS in viewer.layers:
                viewer.layers.remove(LAYER_TRACKS)

        # ID labels. Drawing one text label per cell per frame is both illegible
        # and very slow once there are tens of thousands of them, which shows up
        # as napari hanging on a white screen. So when the full set would exceed
        # MAX_ID_LABELS we label only the cells in the current frame (the ones
        # the user is actually looking at). Focus / lineage / x-ray views are
        # already small, so they keep full labels. The tracks and masks are
        # always shown in full regardless.
        dlabel = dv
        thinned = False
        if not (focus_active["on"] or lineage_active["on"]) and len(dv) > MAX_ID_LABELS:
            cf = current_frame()
            dlabel = dv[dv[COL_FRAME] == cf]
            thinned = True

        if len(dlabel):
            pts = dlabel[[COL_FRAME, COL_Y, COL_X]].to_numpy()
            tid_arr = dlabel[COL_TRACK].to_numpy().astype(int)
            oc = dlabel[COL_OUTCOME].astype(str).to_numpy() if COL_OUTCOME in dlabel \
                else np.array([""] * len(dlabel))
            has_flag = ~np.isin(oc, ["", "nan", "None"])
            texts = np.where(
                has_flag,
                np.char.add(np.char.add(tid_arr.astype(str), " - "), oc.astype(str)),
                tid_arr.astype(str)).tolist()
            viewer.add_points(pts, name=LAYER_IDS,
                              properties={"label": texts},
                              text={"string": "{label}", "color": "yellow", "size": 12},
                              size=0.1, face_color="transparent", border_color="transparent")
            if thinned:
                try:
                    show_info(f"{len(dv):,} cell-frames: showing ID labels for the "
                              f"current frame only (paths/masks shown in full). "
                              f"Use Focus or Lineage focus for full labels on a subset.")
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Undo / mouse / keys
    # ------------------------------------------------------------------
    def _refresh_frame_labels(event=None):
        """Redraw ID labels for the current frame only, in thinned (large) mode.

        Connected to the frame slider so that, on big datasets where labels are
        capped to the current frame, scrubbing keeps the visible IDs in sync
        without paying for a full update_visuals(). No-op for small datasets
        (where all labels are already shown) and for focus/lineage views.
        """
        if focus_active["on"] or lineage_active["on"]:
            return
        df = state.df
        dv = df.dropna(subset=[COL_TRACK, COL_FRAME, COL_X, COL_Y])
        if len(dv) <= MAX_ID_LABELS or LAYER_IDS not in viewer.layers:
            return
        cf = current_frame()
        sub = dv[dv[COL_FRAME] == cf]
        if sub.empty:
            return
        tid_arr = sub[COL_TRACK].astype(int).to_numpy()
        oc = sub[COL_OUTCOME].astype(str).to_numpy() if COL_OUTCOME in sub \
            else np.array([""] * len(sub))
        has_flag = ~np.isin(oc, ["", "nan", "None"])
        texts = np.where(
            has_flag,
            np.char.add(np.char.add(tid_arr.astype(str), " - "), oc),
            tid_arr.astype(str)).tolist()
        layer = viewer.layers[LAYER_IDS]
        layer.data = sub[[COL_FRAME, COL_Y, COL_X]].to_numpy()
        layer.properties = {"label": texts}

    try:
        viewer.dims.events.current_step.connect(_refresh_frame_labels)
    except Exception:
        pass

    # ONE Ctrl+Z for curator operations and brush edits, in the order they
    # happened. napari resolves a key in the active layer's INSTANCE keymap,
    # then the Labels CLASS keymap (its brush undo), then the viewer: with a mask
    # layer selected the viewer's Ctrl+Z never fired, so a merge followed by
    # Ctrl+Z was silently not undone. ``undo_order`` gets ``state`` on every
    # curator snapshot and the layer on every napari paint/fill; Ctrl+Z, bound on
    # the viewer AND on each mask layer's instance keymap, pops the latest.
    # Brush redo (Ctrl+Shift+Z) is disabled on those layers: a redone paint
    # would not be on the timeline.
    from napari.utils.key_bindings import bind_key as _bind_key
    undo_order = []
    redo_order = []
    dirty = {"flag": False}
    _snapshot = state.save_state

    def _save_state_on_timeline(*a, **k):
        _snapshot(*a, **k)
        undo_order.append(state)
        redo_order.clear()
        dirty["flag"] = True
    state.save_state = _save_state_on_timeline

    def do_undo(*_):
        while undo_order:
            who = undo_order.pop()
            if who is state:
                if state.can_undo():          # older snapshots may have been capped
                    label = state.undo()
                    redo_order.append(state)
                    dirty["flag"] = True
                    update_visuals()
                    return show_info(f"Undone: {label} (Ctrl+Z).")
            else:
                who.undo()
                if hasattr(who, "redo"):
                    redo_order.append(who)
                else:
                    redo_order.clear()
                dirty["flag"] = True
                what = getattr(who, "undo_label", None) or f"brush edit on '{who.name}'"
                return show_info(f"Undone: {what} (Ctrl+Z).")
        show_info("Nothing to undo.")

    def do_redo(*_):
        while redo_order:
            who = redo_order.pop()
            if who is state:
                if state.can_redo():
                    label = state.redo()
                    undo_order.append(state)
                    dirty["flag"] = True
                    update_visuals()
                    return show_info(f"Redone: {label} (Ctrl+Y).")
            elif hasattr(who, "redo"):
                who.redo()
                undo_order.append(who)
                dirty["flag"] = True
                what = getattr(who, "undo_label", None) or f"brush edit on '{who.name}'"
                return show_info(f"Redone: {what} (Ctrl+Y).")
        show_info("Nothing to redo.")

    def _on_paint(L):
        undo_order.append(L)
        redo_order.clear()
        dirty["flag"] = True

    def _put_on_timeline(L):
        L.events.paint.connect(lambda e, L=L: _on_paint(L))
        _bind_key(L.keymap, "Control-Z", do_undo, overwrite=True)
        _bind_key(L.keymap, "Control-Y", do_redo, overwrite=True)
        _bind_key(L.keymap, "Control-Shift-Z", do_redo, overwrite=True)

    def _reset_timeline():
        """After a save/reload the arrays are new: old brush atoms are stale."""
        undo_order.clear()
        redo_order.clear()
        dirty["flag"] = False
        for L in (labels_layer, cell_mask["layer"]):
            if L is not None:
                L._reset_history()   # ponytail: private napari API (0.5.6)

    _put_on_timeline(labels_layer)
    if cell_mask["layer"] is not None:
        _put_on_timeline(cell_mask["layer"])

    @viewer.bind_key("Control-Z")
    def _undo_key(viewer):
        do_undo()

    @viewer.bind_key("Control-Y")
    def _redo_key(viewer):
        do_redo()

    # Periodic crash-recovery autosave (writes only when dirty, never touches
    # original files, cleared automatically on SAVE ALL).
    try:
        from qtpy.QtCore import QTimer as _QTimer
        _autosave_timer = _QTimer()
        _autosave_timer.setInterval(120_000)

        def _autosave_tick():
            if dirty["flag"] and work_dir:
                try:
                    autosave.write_autosave(work_dir, state.df, csv_path)
                    dirty["flag"] = False
                except Exception:
                    pass

        _autosave_timer.timeout.connect(_autosave_tick)
        _autosave_timer.start()
        try:
            viewer.window._qt_window.destroyed.connect(_autosave_timer.stop)
        except Exception:
            pass
    except Exception:
        _autosave_timer = None

    @viewer.mouse_drag_callbacks.append
    def on_click(viewer, event):
        if "Shift" in event.modifiers or "Control" in event.modifiers:
            coords = tuple(int(np.round(p)) for p in event.position)
            d = labels_layer.data
            if (0 <= coords[0] < d.shape[0] and 0 <= coords[1] < d.shape[1]
                    and 0 <= coords[2] < d.shape[2]):
                cid = int(d[coords])
                C = cell_mask["layer"]
                if cid == 0 and C is not None:
                    # outside the nucleus, on its whole-cell mask: take the
                    # nucleus linked to that cell
                    c = int(C.data[coords])
                    cid = cells_mod.nucleus_of_cell(state.df, coords[0], c)
                    if c and not cid:
                        show_info(f"Cell {c} has no paired nucleus in this frame.")
                if "Shift" in event.modifiers:
                    id_a_input.value = cid
                    show_info(f"ID [A]: {cid}")
                else:
                    id_b_input.value = cid
                    show_info(f"ID [B]: {cid}")

    # ==================================================================
    # CURATION WIDGETS
    # ==================================================================
    instruction = Label(value="Shift+click = [A] | Ctrl+click = [B]")
    progress_label = Label(value="Progress: -")
    lbl_setup = Label(value="--- SETUP ---")
    btn_treatment = PushButton(text="Set treatment / phases")
    lbl_view = Label(value="--- NAVIGATION & VIEW ---")
    btn_focus = PushButton(text="Focus mode: OFF  [f]")
    btn_tracks = PushButton(text="Show tracks layer: AUTO")
    btn_lineage_focus = PushButton(text="Lineage focus: OFF  [Shift+F]")
    lineage_progress = Label(value="Lineages reviewed: -")
    btn_lineage_reviewed = PushButton(text="Mark this lineage as reviewed")
    btn_next_unreviewed = PushButton(text="Jump to next unreviewed lineage  [.]")
    btn_skip_single = PushButton(text="Jump to next cell without lineage  [,]")
    btn_next_anomaly = PushButton(text="Jump to next anomaly  [a]")
    btn_shuffle = PushButton(text="Shuffle colors")
    btn_undo = PushButton(text="Undo  [Ctrl+Z]")
    btn_redo = PushButton(text="Redo  [Ctrl+Y]")
    cell_summary_card = ui_widgets.build_cell_summary_label()

    def _refresh_cell_card(*_):
        try:
            cell_summary_card.setText(
                ui_widgets.format_cell_summary(state.df, id_a_input.value, thresholds))
        except Exception:
            pass

    id_a_input.changed.connect(_refresh_cell_card)
    action_hooks.append(lambda *_: _refresh_cell_card())
    lbl_curation = Label(value="--- BASIC CURATION ---")
    btn_merge = PushButton(text="Merge [A] into [B]  [g]")
    btn_swap_future = PushButton(text="Swap / cut (from here onward)  [s]")
    btn_swap_local = PushButton(text="Local swap (this frame only)  [Shift+S]")
    btn_new_track = PushButton(text="Relabel mask (new ID)  [n]")
    btn_sync_frame = PushButton(text="Sync masks (this frame)  [y]")
    btn_sync_all = PushButton(text="Sync masks (whole movie)")
    btn_harmonize = PushButton(text="Harmonize colors")
    btn_delete = PushButton(text="Delete cell [A] (this frame)  [x]")
    btn_delete_track = PushButton(text="Exterminate track [A] (whole movie)")
    btn_rescue = PushButton(text="Rescue orphan masks")
    btn_autotrack = PushButton(text="Auto-tracking (ID [A] only)")
    lbl_flags = Label(value="--- OUTCOME FLAGS (on ID [A]) ---")
    btn_flag_mitosis = PushButton(text="Mark: MITOSIS  [d]")
    btn_flag_exit = PushButton(text="Mark: EXIT  [w]")
    btn_flag_death = PushButton(text="Mark: DEATH  [k]")
    btn_flag_senescence = PushButton(text="Mark: SENESCENCE  [h]")
    btn_flag_ambiguous = PushButton(text="Mark: AMBIGUOUS  [b]")
    btn_flag_clear = PushButton(text="Clear flags of ID [A]  [c]")
    lbl_lineage = Label(value="--- LINEAGE / GENEALOGY ---")
    btn_link_parent = PushButton(text="Link mother [A] -> daughter [B]  [l]")
    btn_lineage_editor = PushButton(text="Edit lineage of [A]")
    btn_cut_ghosts = PushButton(text="Cut post-mitosis ghosts")
    btn_tree_plot = PushButton(text="Show lineage tree plot")
    tree_max_families = SpinBox(label="Tree: max families", value=60, min=1, max=100000)
    tree_include_singles = CheckBox(text="Tree: include single-cell families", value=False)
    btn_validate = PushButton(text="Validate lineage topology")
    lbl_diag = Label(value="--- DIAGNOSTICS & EXPORT ---")
    btn_diagnose = PushButton(text="Open diagnostics panel")
    btn_triage = PushButton(text="Open triage queue")
    btn_relink = PushButton(text="Assisted gap relinking")
    gap_method = ComboBox(name="GapMethod", label="Gap predictor:",
                          choices=["linear", "spline"], value="spline")
    btn_fill_gaps = PushButton(text="Fill gaps")
    btn_swaps = PushButton(text="Detect identity swaps")
    btn_morph = PushButton(text="Detect segmentation errors")
    btn_export_cell = PushButton(text="Export cell [A] video")
    btn_export_video = PushButton(text="Export presentation")
    btn_export_ctc = PushButton(text="Export CTC format...")
    btn_export_geff = PushButton(text="Export GEFF (.zarr)...")
    btn_save = PushButton(text="SAVE ALL  [Ctrl+S]")
    save_backup_cb = CheckBox(text="Keep a backup of the previous files on save", value=True)

    # ---- setup ----
    @btn_treatment.clicked.connect
    def on_set_treatment():
        dlg = TreatmentDialog(max_frame, config_dict=treatment_config)
        if dlg.exec_() == QDialog.Accepted:
            state.save_state(frames=[], label="set treatment")
            treatment_config.clear()
            treatment_config.update(dlg.get_config())
            treat.apply_treatment(state.df, treatment_config)
            try:
                from . import data_io
                meta = data_io.read_meta(work_dir)
                meta["treatment_config"] = dict(treatment_config)
                data_io.write_meta(work_dir, meta)
            except Exception:
                pass
            update_visuals()
            try:
                ev_align_event_cb.reset_choices()
            except Exception:
                pass
            desc = treat.describe_config(treatment_config)
            audit.record("set_treatment", detail=desc)
            show_info(f"Treatment updated: {desc}")

    @flag_filter.changed.connect
    def on_filter(value):
        update_visuals()
        show_info("X-ray off." if value == FILTER_ALL else f"X-ray: {value}.")

    # ---- flags ----
    @btn_flag_mitosis.clicked.connect
    def _fm(): finish(ops.apply_flag(state, id_a_input.value, OUTCOME_MITOSIS), "flag_mitosis", [id_a_input.value])

    @btn_flag_exit.clicked.connect
    def _fe(): finish(ops.apply_flag(state, id_a_input.value, OUTCOME_EXIT), "flag_exit", [id_a_input.value])

    @btn_flag_death.clicked.connect
    def _fd(): finish(ops.apply_flag(state, id_a_input.value, OUTCOME_DEATH), "flag_death", [id_a_input.value])

    @btn_flag_senescence.clicked.connect
    def _fsn(): finish(ops.apply_flag(state, id_a_input.value, OUTCOME_SENESCENCE), "flag_senescence", [id_a_input.value])

    @btn_flag_ambiguous.clicked.connect
    def _fa(): finish(ops.apply_flag(state, id_a_input.value, OUTCOME_AMBIGUOUS), "flag_ambiguous", [id_a_input.value])

    @btn_flag_clear.clicked.connect
    def _fc(): finish(ops.clear_flag(state, id_a_input.value), "flag_clear", [id_a_input.value])

    # ---- lineage ----
    @btn_link_parent.clicked.connect
    def _link():
        a, b = id_a_input.value, id_b_input.value
        res = ops.link_parent(state, a, b)
        if getattr(res, "needs_confirm", False):
            confirm = QMessageBox.question(
                None, "Confirm lineage link", res.message,
                QMessageBox.Ok | QMessageBox.Cancel, QMessageBox.Cancel)
            if confirm != QMessageBox.Ok:
                return show_info("Link cancelled.")
            res = ops.link_parent(state, a, b, force=True)
        finish(res, "link", [a, b])

    def _ed_link(mother, daughter):
        """Add/change a lineage link from the editor, honoring confirmation.

        Mirrors the main Link button: runs link_parent, shows the same OK/Cancel
        dialog when an override needs confirmation, then refreshes visuals and
        audits without clearing the [A]/[B] inputs. Returns (ok, message) for the
        editor's status line.
        """
        res = ops.link_parent(state, int(mother), int(daughter))
        if getattr(res, "needs_confirm", False):
            confirm = QMessageBox.question(
                None, "Confirm lineage link", res.message,
                QMessageBox.Ok | QMessageBox.Cancel, QMessageBox.Cancel)
            if confirm != QMessageBox.Ok:
                return False, "Link cancelled."
            res = ops.link_parent(state, int(mother), int(daughter), force=True)
        if res.ok:
            update_visuals()
            audit.record("link", ids=[int(mother), int(daughter)], detail=res.message)
            _refresh_lineage_progress()
            _update_reviewed_button()
        else:
            show_error(res.message)
        return res.ok, res.message

    def _ed_unlink(child):
        """Detach a parent/daughter link from the editor; refresh + audit."""
        res = ops.unlink_parent(state, int(child))
        if res.ok:
            update_visuals()
            audit.record("unlink", ids=[int(child)], detail=res.message)
            _refresh_lineage_progress()
            _update_reviewed_button()
        else:
            show_error(res.message)
        return res.ok, res.message

    @btn_lineage_editor.clicked.connect
    def _edit_lineage():
        a = id_a_input.value
        if a in (0, None) or int(a) <= 0:
            return show_error("Put a cell ID in [A] first, then open the editor.")
        if state.df[state.df[COL_TRACK] == int(a)].empty:
            return show_error(f"Cell {int(a)} does not exist in the table.")
        dlg = LineageEditorDialog(None, state, int(a), _ed_link, _ed_unlink, jump_to)
        open_dialogs["lineage_editor"] = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    @btn_validate.clicked.connect
    def _validate():
        v = lineage.validate_lineage(state.df)
        if v.is_empty():
            return show_info("Lineage topology OK: no violations.")
        for m in v.messages():
            print("LINEAGE VIOLATION:", m)
        show_error(f"{len(v.messages())} lineage violation(s); see console / diagnostics panel.")

    @btn_cut_ghosts.clicked.connect
    def _ghosts(): finish(ops.cut_ghosts(state), "cut_ghosts")

    @btn_tree_plot.clicked.connect
    def _tree():
        fig = lineage_tree_figure(
            state.df,
            max_families=int(tree_max_families.value),
            include_singles=bool(tree_include_singles.value),
            time_table=time_axis["table"])
        if fig is None:
            return show_error("No lineage or flagged cells to plot.")
        stats.show(fig)

    @btn_skip_single.clicked.connect
    def _skip():
        df = state.df
        if df.empty:
            return show_info("Dataset empty.")
        groups = lineage.classify_lineage(df)
        pending = df[~df[COL_TRACK].isin(groups.all_nodes)]
        if pending.empty:
            return show_info("All cells curated or flagged.")
        frames = np.sort(pending[COL_FRAME].unique())
        ahead = frames[frames > current_frame()]
        if len(ahead) == 0:
            return show_info("No pending cells ahead.")
        nf = int(ahead[0])
        tid = int(pending[pending[COL_FRAME] == nf][COL_TRACK].iloc[0])
        jump_to(nf, tid)
        show_info(f"Frame {nf}; cell {tid} uncurated.")

    @btn_tracks.clicked.connect
    def _toggle_tracks():
        # Cycle AUTO -> ON -> OFF -> AUTO. AUTO draws tracks only when the view
        # is small (focus/lineage or small dataset); ON forces them (heavy on
        # big movies); OFF never draws them.
        order = {"auto": "on", "on": "off", "off": "auto"}
        tracks_show["mode"] = order[tracks_show["mode"]]
        btn_tracks.text = f"Show tracks layer: {tracks_show['mode'].upper()}"
        if tracks_show["mode"] == "off" and LAYER_TRACKS in viewer.layers:
            viewer.layers.remove(LAYER_TRACKS)
        update_visuals()

    @btn_focus.clicked.connect
    def _focus():
        a = id_a_input.value
        if not focus_active["on"]:
            if a == 0:
                return show_error("Select ID [A] to focus.")
            focus_active["on"] = True
            btn_focus.text = f"Focus mode: ON (ID {a})  [f]"
            labels_layer.selected_label = a
        else:
            focus_active["on"] = False
            btn_focus.text = "Focus mode: OFF  [f]"
        update_visuals()
        for key in ("timeline", "readout_cn", "readout_texture"):   # keep Focus boxes in step
            tl = open_dialogs.get(key)
            if tl is not None and tl.isVisible():
                tl.set_focus(focus_active["on"])

    @id_a_input.changed.connect
    def _id_a_changed(value):
        if focus_active["on"] and value > 0:
            btn_focus.text = f"Focus mode: ON (ID {value})  [f]"
            labels_layer.selected_label = value
            update_visuals()
        # Keep the "mark reviewed" button label in sync with the selected cell's
        # lineage, even when neither focus mode is active.
        if not lineage_active["on"]:
            _update_reviewed_button()

    # ---- lineage focus + review tracking ----
    def _refresh_lineage_progress():
        try:
            total = len(lineage.lineage_roots(state.df))
            lineage_progress.value = "Lineages reviewed: " + review.progress_text(total)
        except Exception:
            lineage_progress.value = "Lineages reviewed: -"

    def _current_root():
        """Root ID of the lineage the selected cell [A] belongs to (0 if none)."""
        a = id_a_input.value
        if a <= 0 or state.df.empty:
            return 0
        try:
            return int(lineage.root_of(state.df, int(a)))
        except Exception:
            return 0

    def _update_reviewed_button():
        root = lineage_active["root"] if lineage_active["on"] else _current_root()
        if root and review.is_reviewed(root):
            btn_lineage_reviewed.text = f"Unmark lineage (root {root}) reviewed ✓"
        elif root:
            btn_lineage_reviewed.text = f"Mark lineage (root {root}) as reviewed"
        else:
            btn_lineage_reviewed.text = "Mark this lineage as reviewed"

    @btn_lineage_focus.clicked.connect
    def _lineage_focus():
        if not lineage_active["on"]:
            a = id_a_input.value
            if a == 0:
                return show_error("Select ID [A] to focus its lineage.")
            fam = lineage.family_of(state.df, int(a))
            root = int(lineage.root_of(state.df, int(a)))
            lineage_active.update(on=True, ids=fam, root=root)
            # Turn off single-cell focus so the two modes don't fight.
            if focus_active["on"]:
                focus_active["on"] = False
                btn_focus.text = "Focus mode: OFF  [f]"
            n = len(fam)
            btn_lineage_focus.text = f"Lineage focus: ON (root {root}, {n} cells)  [Shift+F]"
            show_info(f"Lineage of {a}: root {root}, {n} cell(s) "
                      f"{'✓ reviewed' if review.is_reviewed(root) else 'not yet reviewed'}.")
        else:
            lineage_active.update(on=False, ids=set(), root=0)
            btn_lineage_focus.text = "Lineage focus: OFF  [Shift+F]"
        _update_reviewed_button()
        update_visuals()

    @btn_lineage_reviewed.clicked.connect
    def _toggle_reviewed():
        root = lineage_active["root"] if lineage_active["on"] else _current_root()
        if not root:
            return show_error("Select a cell (ID [A]) whose lineage to mark.")
        now_reviewed = review.toggle(root)
        audit.record("lineage_reviewed" if now_reviewed else "lineage_unreviewed",
                     ids=[root])
        _update_reviewed_button()
        _refresh_lineage_progress()
        show_info(f"Lineage root {root} marked "
                  f"{'reviewed ✓' if now_reviewed else 'NOT reviewed'} (saved).")

    @btn_next_unreviewed.clicked.connect
    def _next_unreviewed():
        df = state.df
        if df.empty:
            return show_info("Dataset empty.")
        roots = lineage.lineage_roots(df)
        pending = {r for r in roots if not review.is_reviewed(r)}
        if not pending:
            return show_info("All lineages reviewed. 🎉")
        # Map every track to its lineage root once (cheap, memoized), then find
        # the earliest-appearing cell whose root is still pending. This avoids
        # rebuilding each family in a loop (which is slow with many lineages).
        dvalid = df.dropna(subset=[COL_TRACK, COL_FRAME])
        if dvalid.empty:
            return show_info("No cells to navigate.")
        p_of = lineage.parent_of(df)
        cache = {}
        # First frame per track, sorted so the earliest comes first.
        firsts = (dvalid.groupby(dvalid[COL_TRACK].astype(int))[COL_FRAME]
                  .min().astype(int).sort_values())
        best = None
        for tid, f0 in firsts.items():
            root = lineage._root_in_map(p_of, int(tid), cache)
            if root in pending:
                best = (int(f0), root, int(tid))
                break  # firsts is sorted ascending, so this is the earliest
        if best is None:
            return show_info("No pending lineage with visible cells.")
        f0, root, tid0 = best
        id_a_input.value = tid0
        if lineage_active["on"]:
            lineage_active.update(ids=lineage.family_of(df, root), root=root)
            btn_lineage_focus.text = (f"Lineage focus: ON (root {root}, "
                                      f"{len(lineage_active['ids'])} cells)  [Shift+F]")
        jump_to(f0, tid0)
        _update_reviewed_button()
        show_info(f"Next unreviewed lineage: root {root} (cell {tid0}, frame {f0}). "
                  f"{len(pending)} pending.")

    # ---- basic curation ----
    def _next_anomaly():
        hit = ui_widgets.next_anomaly_target(state.df, thresholds, id_a_input.value)
        if hit is None:
            return show_info("No anomalies detected.")
        tid, f0, reason = hit
        jump_to(f0, tid)
        _refresh_cell_card()
        show_info(f"Next anomaly: cell {tid} ({reason}, frame {f0}).")

    btn_next_anomaly.clicked.connect(_next_anomaly)

    @btn_undo.clicked.connect
    def _u():
        do_undo(); clear_inputs(); _refresh_cell_card()

    @btn_redo.clicked.connect
    def _r():
        do_redo(); clear_inputs(); _refresh_cell_card()

    @btn_shuffle.clicked.connect
    def _shuffle():
        import random
        try:
            labels_layer.new_colormap()
        except Exception:
            try:
                labels_layer.seed = random.random()
            except Exception:
                pass
        show_info("Colors shuffled.")

    @btn_merge.clicked.connect
    def _merge():
        finish(ops.merge(state, id_a_input.value, id_b_input.value),
               "merge", [id_a_input.value, id_b_input.value])

    @btn_swap_future.clicked.connect
    def _sf():
        finish(ops.swap_future(state, id_a_input.value, id_b_input.value, current_frame()),
               "swap_future", [id_a_input.value, id_b_input.value])

    @btn_swap_local.clicked.connect
    def _sl():
        finish(ops.swap_local(state, id_a_input.value, id_b_input.value, current_frame()),
               "swap_local", [id_a_input.value, id_b_input.value])

    @btn_new_track.clicked.connect
    def _nt(): finish(ops.relabel_new(state, id_a_input.value), "relabel", [id_a_input.value])

    @btn_sync_frame.clicked.connect
    def _syncf(): finish(ops.sync_masks(state, [current_frame()], treatment_config), "sync_frame")

    @btn_sync_all.clicked.connect
    def _synca():
        show_info("Recomputing centroids across all frames...")
        finish(ops.sync_masks(state, range(state.mask.shape[0]), treatment_config), "sync_all")

    @btn_harmonize.clicked.connect
    def _harm():
        workers.run_in_background(
            ops.harmonize, state, treatment_config,
            title="Harmonizing masks and tracking table...",
            on_done=lambda res: finish(res, "harmonize"),
            on_error=lambda exc: show_error(f"Harmonize failed: {exc}"),
        )

    @btn_delete.clicked.connect
    def _del():
        finish(ops.delete_here(state, id_a_input.value, current_frame()),
               "delete_frame", [id_a_input.value])

    @viewer.bind_key("x", overwrite=True)
    @viewer.bind_key("X", overwrite=True)
    def _del_key(viewer):
        finish(ops.delete_here(state, id_a_input.value, current_frame()),
               "delete_frame", [id_a_input.value])

    @btn_delete_track.clicked.connect
    def _delt(): finish(ops.delete_track(state, id_a_input.value), "delete_track", [id_a_input.value])

    @btn_rescue.clicked.connect
    def _rescue(): finish(ops.rescue_orphans(state, treatment_config), "rescue")

    @btn_autotrack.clicked.connect
    def _autotrack():
        tid = int(id_a_input.value or 0)
        if tid == 0:
            return show_error("Select ID [A].")
        show_info(f"Auto-tracking with conflict resolution for ID {tid}...")
        workers.run_in_background(
            ops.autotrack, state, tid, treatment_config,
            title=f"Auto-tracking cell {tid}...",
            on_done=lambda res: finish(res, "autotrack", [tid]),
            on_error=lambda exc: show_error(f"Auto-track failed: {exc}"),
        )

    # ---- diagnostics ----
    # Keep references to open dialogs so they are not garbage-collected
    # (a non-parented QDialog with no Python reference can vanish immediately).
    open_dialogs = {}

    def _open_diagnostics(initial_tab=0):
        rep = analysis.detect_anomalies(state.df, thresholds)
        summary = analysis.compute_track_summary(
            state.df, state.mask, pixel_size_input.value, frame_interval_input.value)
        dlg = DiagnosticsDialog(None, state, rep, summary, thresholds, jump_to,
                                initial_tab=initial_tab)
        open_dialogs["diag"] = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    @btn_diagnose.clicked.connect
    def _diag():
        _open_diagnostics(initial_tab=0)

    def _open_triage():
        res = triage_mod.triage_queue(state.df, thresholds, mask=state.mask,
                                      cutoff=0.85)
        if not res.scores:
            return show_info("No cells to triage.")

        def _accept(ids):
            # Non-destructive: log the bulk-accept so it is traceable, without
            # fabricating outcomes. The value of accept is that these cells leave
            # the review queue; their existing (auto/CSV) state is kept.
            audit.record("bulk_accept", ids=list(ids),
                         detail=f"Accepted {len(ids)} confident cells via triage.")
            show_info(f"Bulk-accepted {len(ids)} cells (logged in the audit). "
                      f"Draw a validation sample to confirm the error rate.")
            return len(ids)

        def _sample(accept_ids):
            sample_ids = triage_mod.validation_sample(accept_ids, n=50)
            if not sample_ids:
                return show_info("Nothing accepted to sample.")

            by_id = res.score_by_id()
            scored = [by_id[i] for i in sample_ids if i in by_id]
            audit.record("validation_sample", ids=sample_ids,
                         detail=f"Random validation sample of {len(sample_ids)} cells.")

            session = validation_mod.ValidationSession(scored, n_total=len(res.accept))

            def _plot(sess):
                stats.show(validation_mod.reliability_figure(sess))

            dlg = ValidationDialog(None, state, session, jump_and_focus, _plot,
                                   validate_cb=lambda tid, ok: cellval.set(tid, ok))
            open_dialogs["validation"] = dlg

            def _hook(action, ids, detail):
                if session.note_action(action, ids, detail):
                    dlg.refresh()
            action_hooks.append(_hook)
            # Detach the hook when the dialog closes so it can't leak / double-fire.
            dlg.finished.connect(
                lambda *_: action_hooks.remove(_hook) if _hook in action_hooks else None)

            dlg.show(); dlg.raise_(); dlg.activateWindow()
            show_info(f"Validation sample of {len(sample_ids)} cells drawn. "
                      f"Step through them one by one, fix what's wrong, tick OK, "
                      f"then plot the reliability.")

        dlg = TriageDialog(None, state, res, jump_and_focus, _accept, _sample,
                           triage_review=triage_review)
        open_dialogs["triage"] = dlg
        dlg.show(); dlg.raise_(); dlg.activateWindow()

    @btn_triage.clicked.connect
    def _triage():
        _open_triage()

    @btn_morph.clicked.connect
    def _morph():
        me = analysis.detect_morphology_errors(state.mask, thresholds)
        if me.empty:
            return show_info("No morphology anomalies found.")
        show_info(f"{len(me)} morphology anomalies found; opening the diagnostics panel.")
        _open_diagnostics(initial_tab=2)  # Morphology tab

    @btn_relink.clicked.connect
    def _relink():
        method = gap_method.value
        sugs = lineage.suggest_relinks(state.df, thresholds, method=method)
        if not sugs:
            return show_info("No gap-relink suggestions found.")

        def approve(s):
            finish(ops.apply_relink(state, s), "relink", [s.track_id, s.candidate_id])

        dlg = RelinkDialog(None, state, sugs, jump_to, approve)
        open_dialogs["relink"] = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    @btn_fill_gaps.clicked.connect
    def _fill_gaps():
        method = gap_method.value
        fills = lineage.suggest_gap_fills(state.df, thresholds, method=method)
        if not fills:
            return show_info("No fillable gaps found (within the length limit).")

        def approve(fl):
            finish(ops.fill_gap(state, fl, treatment_config),
                   "fill_gap", [fl.track_id])

        dlg = GapFillDialog(None, state, fills, jump_to, approve)
        open_dialogs["gapfill"] = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def jump_pair(frame, a, b):
        """Jump to a frame and load a pair of tracks into [A] and [B]."""
        id_a_input.value = int(a)
        id_b_input.value = int(b)
        viewer.dims.current_step = (int(frame), 0, 0)
        labels_layer.selected_label = int(a)
        show_info(f"Frame {frame}: [A]={a}, [B]={b}. Use Swap/cut (s) or "
                  f"Local swap (Shift+S) to fix.")

    @btn_swaps.clicked.connect
    def _swaps():
        sw = analysis.detect_identity_swaps(state.df, thresholds)
        if sw.empty:
            return show_info("No suspected identity swaps found.")
        n_corr = int(sw["area_corroborates"].sum())
        show_info(f"{len(sw)} suspected swap(s); {n_corr} corroborated by area.")
        dlg = SwapDialog(None, sw, jump_pair)
        open_dialogs["swaps"] = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    # ---- export ----
    @btn_export_cell.clicked.connect
    def _exp_cell():
        try:
            import imageio
        except ImportError:
            return show_error("Install imageio: pip install imageio[ffmpeg]")
        a = id_a_input.value
        if a == 0:
            return show_error("Select the ID in box [A].")
        cell = state.df[state.df[COL_TRACK] == a].sort_values(COL_FRAME)
        if cell.empty:
            return show_error(f"ID {a} has no frames.")
        path, _ = QFileDialog.getSaveFileName(
            None, "Save cell video", f"cell_{a}.mp4", "MP4 Files (*.mp4)")
        if not path:
            return
        show_info(f"Recording cell {a}...")
        window = 50
        with imageio.get_writer(path, fps=10) as writer:
            for _, row in cell.iterrows():
                f = int(row[COL_FRAME]); cx, cy = int(row[COL_X]), int(row[COL_Y])
                img = images[f]; mask = state.mask[f]
                y1, y2 = max(0, cy - window), min(img.shape[0], cy + window)
                x1, x2 = max(0, cx - window), min(img.shape[1], cx + window)
                ci = img[y1:y2, x1:x2]; cm_ = mask[y1:y2, x1:x2]
                lo, hi = ci.min(), ci.max()
                norm = ((ci - lo) / (hi - lo) * 255).astype(np.uint8) if hi > lo else np.zeros_like(ci, np.uint8)
                rgb = np.stack([norm, norm, norm], axis=-1)
                rgb[cm_ == a] = [0, 255, 255]
                writer.append_data(rgb)
        show_info(f"Video saved: {path}")

    @btn_export_video.clicked.connect
    def _exp_video():
        try:
            import imageio
        except ImportError:
            return show_error("Install imageio: pip install imageio[ffmpeg]")
        path, _ = QFileDialog.getSaveFileName(
            None, "Export presentation", "presentation.mp4", "MP4 Files (*.mp4)")
        if not path:
            return
        show_info("Recording canvas; do not touch the mouse...")
        original = viewer.dims.current_step
        try:
            with imageio.get_writer(path, fps=10) as writer:
                for f in range(images.shape[0]):
                    viewer.dims.current_step = (f, 0, 0)
                    writer.append_data(viewer.screenshot(canvas_only=True, flash=False))
        finally:
            viewer.dims.current_step = original
        show_info("Presentation exported.")

    @btn_export_ctc.clicked.connect
    def _exp_ctc():
        out_dir = QFileDialog.getExistingDirectory(
            None, "Select folder for Cell Tracking Challenge (CTC) export", work_dir)
        if not out_dir:
            return
        try:
            res = io_adapters.export_ctc(state.df, out_dir, mask=state.mask)
            audit.record("export_ctc", detail=f"{res['n_tracks']} tracks -> {out_dir}")
            show_info(f"CTC exported: {res['n_tracks']} tracks, {res['n_masks']} masks -> {out_dir}")
        except Exception as exc:
            show_error(f"CTC export failed: {exc}")

    @btn_export_geff.clicked.connect
    def _exp_geff():
        out_dir = QFileDialog.getExistingDirectory(
            None, "Select destination folder for GEFF (.zarr) export", work_dir)
        if not out_dir:
            return
        base = os.path.splitext(os.path.basename(csv_path))[0]
        dest = os.path.join(out_dir, f"{base}_geff.zarr")
        try:
            res = io_adapters.export_geff(state.df, dest)
            audit.record("export_geff",
                         detail=f"{res['n_nodes']} nodes, {res['n_edges']} edges -> {dest}")
            show_info(f"GEFF exported: {res['n_nodes']} nodes, {res['n_edges']} edges -> {dest}")
        except Exception as exc:
            show_error(f"GEFF export failed: {exc}")

    # ---- save (backup + unified anomaly filter) ----
    @btn_save.clicked.connect
    def on_save():
        from . import data_io
        df_clean = state.df.dropna(subset=[COL_TRACK, COL_FRAME, COL_X, COL_Y]).copy()
        df_clean[COL_TRACK] = df_clean[COL_TRACK].astype(int)
        df_clean = df_clean[df_clean[COL_TRACK] > 0]

        rep = analysis.detect_anomalies(df_clean, thresholds, include_outcome_checks=False)
        flagged = rep.flagged_ids
        if flagged:
            msg = QMessageBox(None)
            msg.setWindowTitle("Pre-save quality filter")
            msg.setIcon(QMessageBox.Warning)
            msg.setText(f"Detected {len(flagged)} cells with anomalous tracking "
                        f"(short < {thresholds.min_valid_frames} frames, gaps, or "
                        f"jumps > {thresholds.max_jump_px:.0f}px).")
            msg.setInformativeText("What do you want to do with these tracks?")
            b_clean = msg.addButton("Quarantine and save clean", QMessageBox.AcceptRole)
            msg.addButton("Ignore and save with errors", QMessageBox.RejectRole)
            b_cancel = msg.addButton("Cancel save", QMessageBox.DestructiveRole)
            msg.exec_()
            choice = msg.clickedButton()
            if choice == b_cancel:
                return show_info("Save cancelled.")
            if choice == b_clean:
                # Quarantine instead of erasing: the rows leave the table (and
                # every export, which skips quarantined IDs), but the mask pixels
                # survive under a quarantine ID, so a wrongly flagged cell can be
                # recovered with "Rescue orphan masks" (new ID per frame).
                df_clean = df_clean[~df_clean[COL_TRACK].isin(flagged)]
                moved = {}
                for tid in flagged:
                    hit = state.mask == tid
                    if hit.any():
                        moved[int(tid)] = qid = state.reserve_quarantine_id()
                        state.mask[hit] = qid
                labels_layer.refresh()
                audit.record("quarantine_on_save", ids=sorted(moved),
                             detail=f"track -> quarantine id: {moved}")
                show_info(f"{len(flagged)} defective tracks left the table; their "
                          f"masks were kept under quarantine IDs (see audit log).")

        dup = df_clean[df_clean.duplicated(subset=[COL_FRAME, COL_TRACK], keep=False)]
        if not dup.empty:
            print("\nERROR REPORT: DUPLICATE CELLS")
            for fr, g in dup.groupby(COL_FRAME):
                ids = ", ".join(str(int(i)) for i in g[COL_TRACK].unique())
                print(f"  Frame {int(fr)}: IDs [{ids}]")
            return show_error("Could not save: duplicate IDs. Check the console.")

        show_info("Backing up and saving atomically...")
        df_clean[COL_FRAME] = df_clean[COL_FRAME].astype(int)
        if COL_PARENT in df_clean.columns:
            df_clean[COL_PARENT] = df_clean[COL_PARENT].fillna(-1).astype(int)
        # Refresh the border-contact flag against the final mask so the saved
        # CSV reflects the curated state, not the state at load time.
        df_clean = analysis.annotate_border_contact(df_clean, state.mask)
        # Refresh the per (frame, track) mask area (pixels) against the final mask.
        df_clean = analysis.annotate_area(df_clean, state.mask)

        # Whole-cell mask: re-pair against the final nucleus mask, relabel paired
        # cells to their track_id, and carry pairing + CII into the curated CSV.
        cell_tbl = cell_relab = cell_links = None
        cell_min = float(cell_min_frac.value)
        if cell_mask["layer"] is not None:
            try:
                cell_arr = np.asarray(cell_mask["layer"].data)
                cell_relab, links, _, _ = cells_mod.link_cells(
                    state.mask, cell_arr, cell_min, cells_mod.manual_links(df_clean))
                df_clean = cells_mod.apply_links(df_clean, links)
                cell_tbl = cells_mod.cell_table(cell_relab, links, state.mask)
                cell_links = cells_mod.links_dict(links)
            except Exception as exc:
                return show_error(f"Save cancelled: whole-cell pairing failed: {exc}")
            df_clean = df_clean.drop(columns=[c for c in cells_mod.CELL_COLS
                                              if c in df_clean.columns])
            df_clean = df_clean.merge(cell_tbl, on=[COL_TRACK, COL_FRAME], how="left")
        state.df = df_clean

        try:
            bdir = data_io.save_session(state.df, state.mask, csv_path, mask_path,
                                        work_dir, backup=save_backup_cb.value)
        except Exception as exc:
            return show_error(f"Save failed (originals untouched): {exc}")

        audit.record("save", detail=f"backup={bdir}")

        if cell_relab is not None:
            try:
                if save_backup_cb.value:
                    data_io.backup_files([cell_mask["path"]], work_dir)
                data_io.atomic_write_tif(cell_relab, cell_mask["path"])
                cell_mask["layer"].data = cell_relab
                meta = data_io.read_meta(work_dir)
                meta.setdefault("cell_mask", {})["min_frac"] = cell_min
                data_io.write_meta(work_dir, meta)
                counts = cell_tbl["pair_status"].value_counts().to_dict()
                audit.record("save_cell_mask",
                             detail=f"min_frac={cell_min}, {counts}")
            except Exception as exc:
                show_error(f"CSV saved, but the whole-cell mask was not: {exc}")

        # Reload from disk to guarantee integrity and refresh the view.
        # IMPORTANT: the CSV we just wrote is ALREADY in the internal schema
        # (track_id, pos_x, ...), so it must be read back as-is. Re-applying the
        # original column_map here would look for the source file's column names
        # (which no longer exist) and drop track_id, breaking update_visuals.
        current = viewer.dims.current_step
        reloaded = pd.read_csv(csv_path)
        # Coerce the core numeric columns and restore defaults defensively.
        for col in (COL_TRACK, COL_FRAME, COL_X, COL_Y):
            if col in reloaded.columns:
                reloaded[col] = pd.to_numeric(reloaded[col], errors="coerce")
        if COL_OUTCOME not in reloaded.columns:
            reloaded[COL_OUTCOME] = ""
        reloaded[COL_OUTCOME] = reloaded[COL_OUTCOME].fillna("").astype(str)
        if COL_PARENT not in reloaded.columns:
            reloaded[COL_PARENT] = -1
        reloaded[COL_PARENT] = pd.to_numeric(
            reloaded[COL_PARENT], errors="coerce").fillna(-1).astype(int)
        state.df = reloaded
        import tifffile
        state.mask = tifffile.imread(mask_path).astype(np.uint32)
        labels_layer.data = state.mask
        state.clear_history()
        _reset_timeline()
        autosave.clear_autosave(work_dir)
        update_visuals()
        viewer.dims.current_step = current
        show_info(f"Saved. Backup at: {bdir}" if bdir else "Saved (no backup).")

        _refresh_readouts()        # only the frames edited since the last measure

        # Derived export tables (full + validated copies). Best-effort: the core
        # save already succeeded, so a failure here never loses curation work.
        try:
            import os
            existing = set(state.df[COL_TRACK].dropna().astype(int).unique())
            cellval.prune(existing)
            triage_review.prune(existing)
            review.prune(lineage.lineage_roots(state.df))
            base = os.path.splitext(os.path.basename(csv_path))[0]
            # Quantify the raw source when one was set; L.quant falls back to the
            # display array (and the provenance file records which it was).
            marked = {L.name: np.asarray(L.quant) for L in _measurable_layers()
                      if getattr(L, "measure", False)}
            ring_opts = {"dilation": int(ring_dilation.value),
                         "gap": int(ring_gap.value),
                         "neighbor_gap": int(neighbor_gap.value),
                         "background_mode": _background_mode_from_choice(bg_roi_layer.value),
                         "use_ellipse": bool(use_ellipse_cb.value)}
            provenance = {
                "channels": {
                    L.name: {
                        "display": getattr(L, "name", ""),
                        "measured_from": L.measure_source or "(display array)",
                        "measurement_is_display": bool(L.measurement_is_display),
                        "dtype": str(np.asarray(L.quant).dtype),
                        "role": getattr(L, "role", ""),
                    } for L in _measurable_layers()
                    if getattr(L, "measure", False) or not L.measurement_is_display
                },
                "ring": ring_opts,
                "pixel_size_um_px": float(pixel_size_input.value),
                "frame_interval": float(frame_interval_input.value),
                "time_source": (time_axis["table"].attrs.get("time_source")
                                if time_axis["table"] is not None
                                else "assumed_interval"),
                "time_folder": time_axis["source"],
            }
            if cell_tbl is not None:
                provenance["whole_cell_mask"] = {
                    "file": cell_mask["path"],
                    "pairing_min_nucleus_fraction": cell_min,
                    "cii": "aspect - area_box + radius_ratio + roundness on the "
                           "whole-cell mask (Quaiato de Oliveira et al. 2025, "
                           "doi:10.1111/febs.70339); axis-aligned bounding box",
                }
            res = exports.write_all(
                work_dir, state.df, state.mask,
                reviewed_roots=review.reviewed_roots(),
                validated_cells=cellval.ids(),
                base_name=base, window=int(export_window.value),
                pixel_size=pixel_size_input.value,
                frame_interval=frame_interval_input.value,
                channels=marked or None,
                ring_opts=ring_opts,
                extra_tables=(list(extra_feature_tables)
                              + ([cell_tbl] if cell_tbl is not None else [])) or None,
                time_table=time_axis["table"], provenance=provenance,
                cell_mask=cell_relab, cell_links=cell_links,
                cache=True)    # marked channels: only edited frames re-measured
            audit.record("export_tables",
                         detail=f"{len(res['files'])} tables, "
                                f"{res['n_validated_tracks']} validated tracks -> {res['dir']}")
            show_info(f"Exported {len(res['files'])} tables "
                      f"({res['n_validated_tracks']} validated tracks) to {res['dir']}.")
        except Exception as exc:
            show_error(f"Main save OK, but export tables failed: {exc}")

        clear_inputs()

    # ==================================================================
    # STATISTICS WIDGETS
    # ==================================================================
    lbl_stats = Label(value="--- QUICK STATISTICS ---")
    pixel_size_input = FloatSpinBox(label="Pixel size (um/px):", value=1.0, min=0.0001, step=0.05)
    frame_interval_input = FloatSpinBox(label="Frame interval (min/frame):", value=1.0, min=0.0001, step=0.5)
    exclude_border_cb = CheckBox(label="Exclude border-touching points", value=False)
    exclude_interp_cb = CheckBox(label="Exclude interpolated frames", value=False)
    export_window = SpinBox(label="Window for accumulated export:", value=7, min=2, max=1000)

    # --- Fluorescence: ring params, preview, ERK-KTR, 53BP1 ---
    ring_dilation = SpinBox(label="Cytoplasm ring width (px):", value=2, min=1, max=20)
    ring_gap = SpinBox(label="Ring gap from nucleus (px):", value=1, min=0, max=10)
    use_ellipse_cb = CheckBox(
        label="Ring geometry: ellipse-fit", value=False)
    # Two explicit channel roles so both can be set at once: the cytoplasm/reporter
    # channel drives ERK-KTR C/N and the ring preview; the nucleus channel drives
    # the 53BP1 nuclear-texture measure. Each button uses the right one.
    cyto_channel = ComboBox(label="Cytoplasm channel:",
                            choices=_image_layer_choices)
    nuc_channel = ComboBox(label="Nucleus channel:",
                           choices=_image_layer_choices, value=LAYER_RAW)
    bg_roi_layer = ComboBox(label="Background ROI:", choices=_roi_layer_choices)
    neighbor_gap = SpinBox(label="Keep ring clear of neighbours (px):", value=0,
                           min=0, max=20)
    btn_add_channel = PushButton(text="Add fluorescence channel...")
    btn_measure_source = PushButton(text="Set RAW measurement source for a channel...")
    btn_ring_preview = PushButton(text="Preview ring on a random nucleus")
    btn_ring_sweep = PushButton(text="Sweep ring width")
    btn_time_axis = PushButton(text="Set time axis from frame folder...")
    lbl_measure_src = Label(value="Measurement source: (display array)")
    lbl_time_axis = Label(value="Time axis: assuming a uniform frame interval")

    # Keep the channel/ROI dropdowns in sync as the user adds/removes layers
    # (e.g. draws a Shapes layer for the background ROI, or adds a channel).
    def _refresh_layer_combos(event=None):
        for cb in (cyto_channel, nuc_channel, bg_roi_layer):
            try:
                cb.reset_choices()
            except Exception:
                pass
    viewer.layers.events.inserted.connect(_refresh_layer_combos)
    viewer.layers.events.removed.connect(_refresh_layer_combos)

    def _add_channel():
        """Load an extra channel (stack file OR per-frame folder), persist it into
        the working copy, tag it, add it as a layer, and record it for reuse."""
        import os
        import shutil
        import tifffile
        from .channels import ChannelLayer
        from .dialogs import ChannelConfigDialog, apply_channel_config
        from . import io_adapters, data_io as _dio
        choice = ask_stack_or_folder("Channel source", "channel")
        if choice is None:
            return
        if choice == "folder":
            path = QFileDialog.getExistingDirectory(
                None, "Select channel frames folder", work_dir)
        elif choice == "stack":
            path, _ = QFileDialog.getOpenFileName(
                None, "Select channel TIF stack", work_dir, "TIFF (*.tif *.tiff)")
        if not path:
            return
        base = os.path.splitext(os.path.basename(path.rstrip("/\\")))[0]
        try:
            if os.path.isdir(path):
                saved_file = base + "_stack.tif"
                dest = os.path.join(work_dir, saved_file)
                arr = io_adapters.build_stack_from_folder(path, dest, lazy=True)
            else:
                saved_file = os.path.basename(path)
                dest = os.path.join(work_dir, saved_file)
                if os.path.abspath(path) != os.path.abspath(dest):
                    shutil.copy2(path, dest)
                arr = _dio.lazy_imread(dest)
        except Exception as exc:
            return show_error(f"Could not load channel: {exc}")

        n_frames = state.mask.shape[0]
        ch_frames = arr.shape[0] if getattr(arr, "ndim", 0) >= 3 else 1
        if ch_frames != n_frames:
            show_error(f"Note: channel has {ch_frames} frames, movie has "
                       f"{n_frames}; overlay/measures may be misaligned.")

        layer_obj = ChannelLayer(name=base, data=arr, colormap="green")
        dlg = ChannelConfigDialog([layer_obj])
        if dlg.exec_() == QDialog.Accepted:
            apply_channel_config([layer_obj], dlg.get_config())
        try:
            viewer.add_image(layer_obj.data, name=layer_obj.name,
                             colormap=layer_obj.colormap, blending="additive",
                             visible=True)
        except Exception as exc:
            return show_error(f"Could not add channel layer: {exc}")
        channel_layers.append(layer_obj)
        _dio.add_channel_to_meta(work_dir, layer_obj.name, saved_file,
                                 color=layer_obj.colormap, measure=layer_obj.measure)
        _refresh_layer_combos()
        show_info(f"Channel '{layer_obj.name}' added and saved to the working "
                  f"folder (reloads automatically next session).")
    btn_add_channel.clicked.connect(_add_channel)

    # ---- whole-cell (cytoplasm) mask ----
    lbl_cell = Label(value=("Whole-cell mask: " + os.path.basename(cell_mask["path"])
                            if cell_mask["path"] else "Whole-cell mask: none loaded"))
    btn_add_cell = PushButton(text="Add whole-cell mask...")
    cell_min_frac = FloatSpinBox(label="Pairing: min nucleus fraction in cell:",
                                 value=float(_cell_meta.get("min_frac", 0.5)),
                                 min=0.05, max=1.0, step=0.05)
    btn_pair_review = PushButton(text="Pair nuclei <-> cells and review")
    btn_cell_nuclei = PushButton(text="Edit cell <-> nuclei of [A]")

    @btn_add_cell.clicked.connect
    def _add_cell_mask():
        """Load an untracked whole-cell mask (stack file or frame folder) into
        the working copy and record it in the meta so it reloads next session."""
        import shutil
        import tifffile
        from . import io_adapters, channels as chmod, data_io as _dio
        choice = ask_stack_or_folder("Whole-cell mask source", "whole-cell mask")
        if choice is None:
            return
        if choice == "folder":
            path = QFileDialog.getExistingDirectory(
                None, "Select whole-cell mask frames folder", work_dir)
        elif choice == "stack":
            path, _ = QFileDialog.getOpenFileName(
                None, "Select whole-cell mask TIF stack", work_dir, "TIFF (*.tif *.tiff)")
        if not path:
            return
        n_mask = state.mask.shape[0]
        base = os.path.splitext(os.path.basename(path.rstrip("/\\")))[0]
        saved_file = base + "_wholecell_stack.tif"
        dest = os.path.join(work_dir, saved_file)
        try:
            if os.path.isdir(path):
                files = io_adapters.tif_files_in_folder(path)
                if len(files) != n_mask:
                    # Same trap as the raw channels: pair frames by NAME.
                    ref_names, _ = _reference_frame_names()
                    if not ref_names:
                        return show_error(
                            f"This folder has {len(files)} frames but the movie has "
                            f"{n_mask}, and the mask's frame names are unknown. "
                            f"Use 'Set time axis from frame folder...' first.")
                    files, missing = chmod.match_frames_by_name(files, ref_names)
                    if missing:
                        return show_error(
                            f"{len(missing)} mask frames have no whole-cell file "
                            f"(e.g. {missing[0]}).")
                arr = io_adapters.build_stack_from_files(files, dest)
            else:
                if os.path.abspath(path) != os.path.abspath(dest):
                    shutil.copy2(path, dest)
                arr = tifffile.imread(dest)
        except Exception as exc:
            return show_error(f"Could not load the whole-cell mask: {exc}")
        arr = np.asarray(arr).astype(np.uint32)
        if arr.shape != state.mask.shape:
            return show_error(f"Whole-cell mask shape {arr.shape} does not match "
                              f"the nucleus mask {state.mask.shape}.")
        if cell_mask["layer"] is not None:
            cell_mask["layer"].data = arr
        else:
            cell_mask["layer"] = _add_cell_layer(arr)
            _put_on_timeline(cell_mask["layer"])
        cell_mask["path"] = dest
        meta = _dio.read_meta(work_dir)
        meta["cell_mask"] = {"file": saved_file, "source": path,
                             "min_frac": float(cell_min_frac.value)}
        _dio.write_meta(work_dir, meta)
        lbl_cell.value = "Whole-cell mask: " + saved_file
        audit.record("add_cell_mask", detail=f"{path} -> {saved_file}")
        show_info("Whole-cell mask loaded. Paint/erase it on the "
                  f"'{LAYER_CELL}' layer; press M for a new label to split a cell.")

    # ---- refine a coarsely painted cell (CloMA-style assistant) ----
    _REF_NUC, _REF_CELL = "Nucleus mask", "Whole-cell mask"
    refine_target = ComboBox(label="Refine on:", choices=[_REF_NUC, _REF_CELL],
                             value=_REF_NUC)
    refine_image = ComboBox(label="Threshold image:", choices=_image_layer_choices,
                            value=LAYER_RAW)
    btn_refine = PushButton(text="Start painting session (this frame)")
    btn_new_cell = PushButton(text="New cell ID")
    lbl_refine = Label(value="Start, paint, then Finish: only painted cells are refined.")
    _START, _FINISH = btn_refine.text, "Finish: refine the painted cells"
    ref_sess = {}   # layer, frame, before (plane copy), is_nuc while a session is open

    def _refine_layer():
        is_nuc = refine_target.value == _REF_NUC
        return is_nuc, (labels_layer if is_nuc else cell_mask["layer"])

    def _fresh_id(is_nuc, L):
        # Nucleus: the curator pool, never napari's max+1 (that lands in the
        # quarantine range once quarantined IDs exist). Cells: max+1 is fine,
        # pairing renumbers them anyway.
        return state.reserve_id() if is_nuc else int(np.asarray(L.data).max()) + 1

    def _new_track_id_key(layer):   # napari's "m" on the nucleus layer
        layer.selected_label = state.reserve_id()
    _bind_key(labels_layer.keymap, "m", _new_track_id_key, overwrite=True)

    @refine_target.changed.connect
    def _on_refine_target(value=None):
        # A thick brush must not eat the neighbours: paint over background only.
        _, L = _refine_layer()
        if L is not None:
            L.preserve_labels = True
            viewer.layers.selection.active = L

    @btn_new_cell.clicked.connect
    def _new_cell():
        is_nuc, L = _refine_layer()
        if L is None:
            return show_error("Load a whole-cell mask first.")
        L.selected_label = _fresh_id(is_nuc, L)
        L.mode = "paint"
        viewer.layers.selection.active = L
        lbl_refine.value = f"Painting new cell {L.selected_label}."

    @btn_refine.clicked.connect
    def _refine():
        """Toggle: open a painting session on this frame, or close it and refine
        every label whose pixels changed (Otsu inside each label's paint).
        Existing labels keep their ID; new ones keep the ID they were painted with."""
        from .refine import refine_painted
        if not ref_sess:
            is_nuc, L = _refine_layer()
            if L is None:
                return show_error("Load a whole-cell mask first.")
            f = current_frame()
            ref_sess.update(layer=L, frame=f, is_nuc=is_nuc,
                            before=np.asarray(L.data[f]).copy())
            if is_nuc and id_a_input.value > 0:   # Shift+clicked before Start
                L.selected_label = int(id_a_input.value)
            L.preserve_labels = True
            L.mode = "paint"
            viewer.layers.selection.active = L
            refine_target.enabled = False
            btn_refine.text = _FINISH
            lbl_refine.value = (f"Frame {f}: repaint a bad cell with its own ID "
                                f"(layer picker), or press 'New cell ID'. Then Finish.")
            return
        L, f, before, is_nuc = (ref_sess[k] for k in ("layer", "frame", "before", "is_nuc"))
        ref_sess.clear()
        refine_target.enabled = True
        btn_refine.text = _START
        img = _channel_stack_by_name(refine_image.value)
        if img is None:
            return show_error("Pick the image to threshold.")
        now = np.asarray(L.data[f])
        touched = [int(v) for v in np.unique(now[now != before]) if v > 0]
        if not touched:
            lbl_refine.value = f"Frame {f}: nothing was painted."
            return
        drop = np.zeros(now.shape, bool)
        done, failed = [], []
        for lab in touched:
            try:
                keep, thr = refine_painted(now, np.asarray(img[f]), lab)
            except ValueError as exc:
                failed.append(f"{lab} ({exc})")
                continue
            drop |= (now == lab) & ~keep
            kind = "fixed" if (before == lab).any() else "new"
            done.append(f"{lab} {kind}: {int(keep.sum())} px, Otsu {thr:.0f}")
        ys, xs = np.nonzero(drop)
        if is_nuc:   # one curator snapshot: one Ctrl+Z reverts mask AND table
            state.save_state(frames=[f], label=f"refine painted {touched}")
            state.mask[f][ys, xs] = 0
            ops.sync_masks(state, [f], treatment_config, snapshot=False)
            labels_layer.refresh()
            update_visuals()
        elif ys.size:   # brush history of the cell layer: one Ctrl+Z reverts it
            L.data_setitem((np.full(ys.shape, f), ys, xs), 0)
        audit.record("refine_painted", ids=touched,
                     detail=f"{refine_target.value}, frame {f}, image "
                            f"{refine_image.value}; " + "; ".join(done + failed))
        lbl_refine.value = (f"Frame {f}: " + "; ".join(done)
                            + (f". Not refined: {', '.join(failed)}" if failed else ""))

    def _paired_cell_mask():
        """(relabelled cell stack, {(frame, track): cell}) or (None, None)."""
        if cell_mask["layer"] is None:
            return None, None
        relab, links, _, _ = cells_mod.link_cells(
            state.mask, np.asarray(cell_mask["layer"].data), float(cell_min_frac.value),
            cells_mod.manual_links(state.df))
        return relab, cells_mod.links_dict(links)

    def _pick_pairing(frame, nid, cid):
        jump_to(frame, nid if nid else None)
        if cid and cell_mask["layer"] is not None:
            cell_mask["layer"].selected_label = int(cid)

    @btn_pair_review.clicked.connect
    def _pair_review():
        L = cell_mask["layer"]
        if L is None:
            return show_error("Load a whole-cell mask first.")
        mf = float(cell_min_frac.value)
        pairs, orphans = _relink_cells("pair nuclei <-> cells")
        frac = cells_mod.paired_fraction_per_frame(pairs)
        items = []
        multi = pairs[pairs["pair_status"] == cells_mod.MULTI]
        for (f, c), g in multi.groupby(["frame", "cell_label"]):
            ids = sorted(int(t) for t in g["track_id"])
            near = cells_mod.near_division(state.df, ids, f)
            items.append((int(f), ids[0], int(c),
                          f"frame {f}: cell {c} holds nuclei {ids} (multinucleated)"
                          + ("  (near a division)" if near else "")))
        for r in pairs[pairs["pair_status"] == cells_mod.UNPAIRED].itertuples():
            items.append((int(r.frame), int(r.track_id), 0,
                          f"frame {r.frame}: nucleus {r.track_id} has no cell"))
        for r in orphans.itertuples():
            items.append((int(r.frame), 0, int(r.cell_label),
                          f"frame {r.frame}: cell {r.cell_label} has no nucleus"))
        items.sort(key=lambda t: t[0])
        n = pairs["pair_status"].value_counts().to_dict()
        worst = (f"lowest frame {int(frac.idxmin())} ({frac.min():.0%}), "
                 f"median {frac.median():.0%}" if len(frac) else "-")
        header = (f"min nucleus fraction = {mf:g}.  Paired {n.get('paired', 0)}, "
                  f"multinucleated {n.get('multinucleated', 0)}, unpaired {n.get('unpaired', 0)}, "
                  f"orphan cells {len(orphans)}.\nNuclei paired per frame: {worst}. "
                  f"A whole-frame drop means the masks are misaligned, not biology.\n"
                  f"Double-click to jump. Split a cell by painting a new label, or "
                  f"edit links with 'Edit cell <-> nuclei of [A]'.")
        lbl_cell.value = (f"Whole-cell: {n.get('paired', 0)} paired, "
                          f"{n.get('multinucleated', 0)} multinucleated, "
                          f"{n.get('unpaired', 0)} unpaired")
        dlg = CellPairingDialog(header, items, _pick_pairing)
        open_dialogs["cell_pairing"] = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _cell_edit(action, nucleus, cell, scope, f):
        """One link edit from the cell <-> nuclei window, over the chosen frames."""
        df = state.df
        mine = set(df[df[COL_TRACK] == nucleus][COL_FRAME].astype(int))
        frames = ([f] if scope == CellNucleiDialog.SCOPES[0] else
                  [g for g in mine if g >= f] if scope == CellNucleiDialog.SCOPES[1]
                  else list(mine))
        frames = sorted(g for g in frames if g in mine)
        skipped = 0
        if action == "attach":
            data = cell_mask["layer"].data
            keep = [g for g in frames if (data[g] == cell).any()]
            skipped, frames = len(frames) - len(keep), keep
        if not frames:
            return f"Nothing to change (nucleus {nucleus} in no frame of that range)."

        def edit(d):
            sel = (d[COL_TRACK] == nucleus) & d[COL_FRAME].isin(frames)
            if cells_mod.COL_CELL_LINK not in d.columns:
                d[cells_mod.COL_CELL_LINK] = "auto"
            if action == "auto":
                d.loc[sel, cells_mod.COL_CELL_LINK] = "auto"
            else:
                d.loc[sel, "cell_label"] = cell if action == "attach" else 0
                d.loc[sel, cells_mod.COL_CELL_LINK] = "manual"
        _relink_cells(f"cell link: {action} nucleus {nucleus} ({len(frames)} frames)", edit)
        return (f"{action}: nucleus {nucleus}, {len(frames)} frame(s)"
                + (f"; {skipped} skipped (cell {cell} absent there)" if skipped else "") + ".")

    @btn_cell_nuclei.clicked.connect
    def _open_cell_nuclei():
        if cell_mask["layer"] is None:
            return show_error("Load a whole-cell mask first.")
        a = int(id_a_input.value or 0)
        if a <= 0:
            return show_error("Select ID [A] (Shift+click a nucleus).")
        if cells_mod.COL_CELL_LINK not in state.df.columns:   # new or pre-0.12 table
            _relink_cells("pair nuclei <-> cells")
        dlg = CellNucleiDialog(None, state, a, current_frame, _cell_edit, jump_to)
        open_dialogs["cell_nuclei"] = dlg
        dlg.show()
        dlg.raise_()

    def _refresh_measure_labels():
        names = [n for n in (cyto_channel.value, nuc_channel.value) if n]
        lbl_measure_src.value = ("Measurement source:\n  "
                                 + "\n  ".join(_measure_note(n) for n in names)
                                 if names else "Measurement source: (none picked)")

    def _reference_frame_names():
        """The filenames of the frames the mask was built on, best effort.

        A raw channel folder usually holds more frames than the segmentation ran
        on, so the raw frames have to be matched to the mask BY NAME. That needs
        the mask's own frame names, which are looked for in the order they are
        most likely to be right: the time axis the user pointed at, then the
        provenance sidecars written next to any stack this tool built.
        """
        from . import io_adapters, data_io as _dio
        tt = time_axis["table"]
        if tt is not None and "filename" in tt.columns:
            names = [n for n in tt["filename"].tolist() if n]
            if len(names) == state.mask.shape[0]:
                return names, "the loaded time axis"
        for path in [mask_path] + [os.path.join(work_dir, c.get("file", ""))
                                   for c in _dio.meta_channels(work_dir)]:
            if not path:
                continue
            names = io_adapters.stack_frame_names(path)
            if len(names) == state.mask.shape[0]:
                return names, os.path.basename(path) + ".frames.txt"
        return [], ""

    def _set_measure_source():
        """Point a channel's QUANTIFICATION at the raw acquisition.

        The display array is whatever a human can see best; the numbers have to
        come from the unprocessed frames. Keeping them separate is the only way
        both stay right, so this never touches what is on screen.
        """
        import tifffile
        from . import io_adapters, channels as chmod, data_io as _dio
        opts = [L.name for L in _measurable_layers()]
        name, ok = QInputDialog.getItem(
            None, "Raw measurement source",
            "Which channel is this raw source for?\n"
            f"('{LAYER_RAW}' is the movie the nuclei were segmented from.)",
            opts, 0, False)
        if not ok or not name:
            return
        L = _layer_by_name(name)
        choice = ask_stack_or_folder("Raw source", "raw (unprocessed) source")
        if choice is None:
            return
        if choice == "folder":
            path = QFileDialog.getExistingDirectory(
                None, "Select RAW frames folder (unprocessed)", work_dir)
        elif choice == "stack":
            path, _ = QFileDialog.getOpenFileName(
                None, "Select RAW TIF stack (unprocessed)", work_dir,
                "TIFF (*.tif *.tiff)")
        if not path:
            return
        n_mask = state.mask.shape[0]
        picked_note = ""
        try:
            if os.path.isdir(path):
                dest = os.path.join(
                    work_dir, os.path.basename(path.rstrip("/\\")) + "_measure_stack.tif")
                files = io_adapters.tif_files_in_folder(path)
                if len(files) == n_mask:
                    arr = io_adapters.build_stack_from_files(files, dest)
                else:
                    # More raw frames than the segmentation ran on is the normal
                    # case (frames dropped for focus, interrupted acquisition).
                    # Pair them by NAME; taking the first n_mask, or trusting
                    # position, would mis-pair every frame after the first drop.
                    ref_names, ref_from = _reference_frame_names()
                    if not ref_names:
                        return show_error(
                            f"This folder has {len(files)} frames but the movie "
                            f"has {n_mask}, and I don't know which frames the "
                            f"mask was built from.\n\nUse 'Set time axis from "
                            f"frame folder...' first, pointing at the folder "
                            f"that was segmented -- then its filenames can be "
                            f"used to pick the matching raw frames.")
                    chosen, missing = chmod.match_frames_by_name(files, ref_names)
                    if missing:
                        return show_error(
                            f"{len(missing)} of the {len(ref_names)} frames the "
                            f"mask was built on have no file in this folder "
                            f"(e.g. {missing[0]}). Wrong folder, or a different "
                            f"naming convention.")
                    arr = io_adapters.build_stack_from_files(chosen, dest, lazy=True)
                    picked_note = (f"\nMatched by filename against {ref_from}: "
                                   f"kept {len(chosen)} of {len(files)} frames.")
            else:
                from . import data_io as _dio_raw
                arr = _dio_raw.lazy_imread(path)
        except Exception as exc:
            return show_error(f"Could not read the raw source: {exc}")

        errors, warnings = chmod.check_measurement_source(
            arr, mask_frames=state.mask.shape[0],
            reference=np.asarray(L.data), display=np.asarray(L.data),
            source_path=path)
        if errors:
            return show_error("Cannot use this as a measurement source:\n- "
                              + "\n- ".join(errors))
        if warnings:
            proceed = QMessageBox.warning(
                None, "Suspicious measurement source",
                "This source may already be processed:\n- "
                + "\n- ".join(warnings)
                + "\n\nUse it anyway?",
                QMessageBox.Yes | QMessageBox.No)
            if proceed != QMessageBox.Yes:
                return
        L.measure_data = arr
        L.measure_source = path
        _refresh_measure_labels()
        # Frame names carry the acquisition clock; offer the time axis for free.
        if os.path.isdir(path) and time_axis["table"] is None and not picked_note:
            _time_axis_from_folder(path, announce=False)
        show_info(f"'{name}' will be QUANTIFIED from {os.path.basename(path)} "
                  f"({arr.dtype}); the display stays as it is." + picked_note)
    btn_measure_source.clicked.connect(_set_measure_source)

    def _time_axis_from_folder(folder=None, announce=True):
        from . import timeaxis
        if folder is None:
            folder = QFileDialog.getExistingDirectory(
                None, "Select the frame folder (filenames carry the timestamps)",
                work_dir)
        if not folder:
            return
        try:
            table = timeaxis.time_table_from_folder(folder)
        except Exception as exc:
            return show_error(f"Could not build the time axis: {exc}")
        if len(table) != state.mask.shape[0]:
            return show_error(f"That folder has {len(table)} frames, the movie "
                              f"has {state.mask.shape[0]}. Pick the folder the "
                              f"mask was built from.")
        time_axis["table"] = table
        time_axis["source"] = folder
        lbl_time_axis.value = "Time axis: " + timeaxis.summarize(table)
        if announce:
            show_info(timeaxis.summarize(table))
    btn_time_axis.clicked.connect(lambda: _time_axis_from_folder())

    def _ring_sweep():
        """Measure C/N against ring width so the width can be chosen, not guessed.

        A ring only a couple of pixels wide sits inside the nucleus's own
        out-of-focus halo, where it re-measures the nucleus instead of the
        cytoplasm. The ratio therefore keeps changing with width until the ring
        clears the halo -- so the width to use is where the curve flattens.
        """
        name = cyto_channel.value
        stack = _quant_stack_by_name(name)
        if stack is None:
            return show_error("Pick a valid Cytoplasm channel.")
        try:
            sweep = fluorescence.ring_sweep(
                stack, state.mask, gap=int(ring_gap.value),
                neighbor_gap=int(neighbor_gap.value),
                background_mode=_background_mode_from_choice(bg_roi_layer.value),
                use_ellipse=bool(use_ellipse_cb.value))
        except Exception as exc:
            return show_error(f"Ring sweep failed: {exc}")
        if sweep.empty:
            return show_error("Ring sweep produced no rows.")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        ax[0].plot(sweep["dilation"], sweep["cn_median"], "o-", color="#C44E52")
        ax[0].set_xlabel("Ring width (px)"); ax[0].set_ylabel("median C/N")
        ax[0].set_title("Pick where this flattens", fontweight="bold")
        ax[0].grid(alpha=0.3)
        ax[1].plot(sweep["dilation"], sweep["ring_px_median"], "o-", color="#4C72B0",
                   label="ring px")
        ax[1].plot(sweep["dilation"], sweep["nuc_px_median"], "--", color="#888",
                   label="nucleus px")
        ax[1].set_xlabel("Ring width (px)"); ax[1].set_ylabel("pixels")
        ax[1].legend(); ax[1].grid(alpha=0.3)
        ax[1].set_title("Ring size vs nucleus", fontweight="bold")
        fig.tight_layout()
        stats.show(fig)
        out_dir, base = _exports_dir_and_base()
        sweep.to_csv(os.path.join(out_dir, f"{base}_ring_sweep.csv"), index=False)
    btn_ring_sweep.clicked.connect(_ring_sweep)

    btn_config_channels = PushButton(text="Configure channels...")

    def _config_channels():
        """Re-open the channel dialog to toggle 'measure' (and color) live."""
        if not channel_layers:
            return show_info("No extra fluorescence channels loaded.")
        from .dialogs import ChannelConfigDialog, apply_channel_config
        from . import data_io as _dio
        old_names = [L.name for L in channel_layers]
        dlg = ChannelConfigDialog(channel_layers)
        if dlg.exec_() != QDialog.Accepted:
            return
        apply_channel_config(channel_layers, dlg.get_config())
        for old_name, L in zip(old_names, channel_layers):
            for ly in viewer.layers:
                if ly.name == old_name and ly.__class__.__name__ == "Image":
                    ly.name = L.name
                    try:
                        ly.colormap = L.colormap
                    except Exception:
                        pass
            _dio.set_channel_measure(work_dir, L.name, L.measure, color=L.colormap)
        _refresh_layer_combos()
        marked = [L.name for L in channel_layers if L.measure]
        show_info("Channel settings updated. Measured on next SAVE ALL: "
                  + (", ".join(marked) if marked else "none") + ".")
    btn_config_channels.clicked.connect(_config_channels)

    def _ring_preview():
        # Preview the ring geometry over the cytoplasm channel (fallback: nucleus).
        name = cyto_channel.value or nuc_channel.value
        stack = _quant_stack_by_name(name)
        try:
            fig = fluorescence.ring_preview_figure(
                state.mask, stack, track_id=None,
                dilations=tuple(range(1, int(ring_dilation.value) + 1)) or (1,),
                gap=int(ring_gap.value), use_ellipse=use_ellipse_cb.value,
                neighbor_gap=int(neighbor_gap.value))
            stats.show(fig)
        except Exception as exc:
            show_error(f"Ring preview failed: {exc}")
    btn_ring_preview.clicked.connect(_ring_preview)

    btn_erk = PushButton(text="Compute C/N ratio")
    btn_53bp1 = PushButton(text="Measure nuclear texture")
    btn_foci = PushButton(text="Count nuclear foci (LoG)")

    # ---- fluorescence readouts, cached per frame next to their CSV in exports/
    # (readout_cache): a click or a save recomputes only the frames whose masks,
    # links or image changed; a reopened session loads them back.
    readout_specs = {}      # csv path -> (kind, params)
    readout_tables = {}     # csv path -> table; mirrored into extra_feature_tables

    def _measure_source(name):
        """File the channel is quantified from (None = the displayed array)."""
        L = _layer_by_name(name)
        return None if L is None or L.measurement_is_display else str(L.measure_source)

    def _readout_params(name):
        return dict(channel=name, source=_measure_source(name),
                    dilation=int(ring_dilation.value),
                    gap=int(ring_gap.value),
                    background_mode=_background_mode_from_choice(bg_roi_layer.value),
                    ellipse=bool(use_ellipse_cb.value),
                    neighbor_gap=int(neighbor_gap.value), roi_layer=bg_roi_layer.value)

    def _set_readout(path, table):
        readout_tables[path] = table
        extra_feature_tables[:] = list(readout_tables.values())
        _refresh_plot_columns()
        for kind in ("cn", "texture"):
            dlg = _readout_dlg(kind)
            if dlg is not None:
                dlg.refresh(_readout_columns(kind))

    # ---- a readout over time, one line per cell, tied to the viewer ----
    def _readout_dlg(kind):
        dlg = open_dialogs.get(f"readout_{kind}")
        return dlg if dlg is not None and dlg.isVisible() else None

    def _readout_columns(kind):
        cols = []
        for path, (k, _p) in readout_specs.items():
            t = readout_tables.get(path)
            if k == kind and t is not None:
                cols += [c for c in t.columns
                         if c not in (COL_TRACK, COL_FRAME) and c not in cols]
        return cols

    def _readout_table():
        return analysis.with_extra_tables(state.df[[COL_TRACK, COL_FRAME]],
                                          extra_feature_tables)

    def _open_readout_plot(kind, default=None):
        cols = _readout_columns(kind)
        if not cols:
            return show_error("Compute the C/N ratio first." if kind == "cn"
                              else "Measure the nuclear texture first.")
        dlg = _readout_dlg(kind)
        if dlg is None:
            def _select(tid):
                id_a_input.value = int(tid)

            def _focus_on(on, tid):
                if on and tid:
                    id_a_input.value = int(tid)
                if bool(on) != focus_active["on"]:
                    _focus()
                d = _readout_dlg(kind)
                if d is not None:
                    d.set_focus(focus_active["on"])
            title = "C/N ratio over time" if kind == "cn" else "Nuclear texture over time"
            dlg = ReadoutPlotDialog(None, title, _readout_table, cols, default,
                                    lambda f: jump_to(f), _select, _focus_on)
            open_dialogs[f"readout_{kind}"] = dlg
        else:
            dlg.refresh(cols, default)
        dlg.set_selected(int(id_a_input.value or 0))
        dlg.set_frame(current_frame())
        dlg.set_focus(focus_active["on"])
        dlg.show()
        dlg.raise_()
        return dlg

    def _readouts_follow(event=None):
        for kind in ("cn", "texture"):
            dlg = _readout_dlg(kind)
            if dlg is not None:
                dlg.set_frame(current_frame())
                dlg.set_selected(int(id_a_input.value or 0))
    viewer.dims.events.current_step.connect(_readouts_follow)
    id_a_input.changed.connect(_readouts_follow)

    def _run_readout(kind, params, stack):
        """(table, frames computed) for one readout, updating its cache."""
        out_dir, base = _exports_dir_and_base()
        roi = _roi_from_layer(params["roi_layer"])
        if kind == "cn":
            path = os.path.join(out_dir, f"{base}_{params['channel']}{rc.CN_SUFFIX}")
            _cm, _cl = _paired_cell_mask()
            view = None if _cm is None else np.asarray(cell_mask["layer"].data)
            table, n = rc.cn_readout(path, params, stack, state.mask, roi=roi,
                                     cell_mask=_cm, links=_cl, view_cell=view,
                                     on_warning=show_error)
        else:
            path = os.path.join(out_dir, f"{base}_{params['channel']}{rc.TEXTURE_SUFFIX}")
            table, n = rc.texture_readout(path, params, stack, state.mask, roi=roi,
                                          on_warning=show_error)
        readout_specs[path] = (kind, params)
        _set_readout(path, table)
        return table, n

    def _readout_note(what, name, table, n):
        T = state.mask.shape[0]
        how = ("all frames computed" if n == T else
               "nothing changed, taken from the cache" if n == 0 else
               f"{n} of {T} frames recomputed, the rest from the cache")
        return (f"{what} of '{name}' for {table['track_id'].nunique()} cells: {how}; "
                f"added to next export.")

    def _erk_ktr():
        name = cyto_channel.value
        stack = _quant_stack_by_name(name)
        if stack is None:
            return show_error("Pick a valid Cytoplasm channel.")
        show_info(_measure_note(name))
        params = _readout_params(name)

        def _done(res):
            keep, n = res
            if keep is None or keep.empty:
                return show_error("No cells measured.")
            show_info(_readout_note("C/N ratio", name, keep, n))
            _open_readout_plot("cn", f"{name}_cn_ratio")

        workers.run_in_background(
            _run_readout, "cn", params, stack,
            title=f"Computing C/N ratio on '{name}'...",
            on_done=_done,
            on_error=lambda exc: show_error(f"C/N ratio failed: {exc}"),
        )
    btn_erk.clicked.connect(_erk_ktr)

    def _dsb_53bp1():
        name = nuc_channel.value
        stack = _quant_stack_by_name(name)
        if stack is None:
            return show_error("Pick a valid Nucleus channel.")
        show_info(_measure_note(name))
        params = _readout_params(name)

        def _done(res):
            merged, n = res
            if merged is None or merged.empty:
                return show_error("No cells measured.")
            show_info(_readout_note("Nuclear texture", name, merged, n))
            _open_readout_plot("texture", f"{name}_nuc_median")

        workers.run_in_background(
            _run_readout, "texture", params, stack,
            title=f"Measuring nuclear texture on '{name}'...",
            on_done=_done,
            on_error=lambda exc: show_error(f"Nuclear texture failed: {exc}"),
        )
    btn_53bp1.clicked.connect(_dsb_53bp1)

    def _count_foci():
        name = nuc_channel.value
        stack = _quant_stack_by_name(name)
        if stack is None:
            return show_error("Pick a valid Nucleus channel.")
        show_info(_measure_note(name))
        bg_mode = _background_mode_from_choice(bg_roi_layer.value)

        def _done(tbl):
            if tbl is None or tbl.empty:
                return show_error("No cells measured.")
            out_dir, base = _exports_dir_and_base()
            path = os.path.join(out_dir, f"{base}_{name}_foci.csv")
            tbl.to_csv(path, index=False)
            _set_readout(path, tbl)
            show_info(f"Counted nuclear foci on '{name}' ({tbl['track_id'].nunique()} cells); "
                      f"saved to {os.path.basename(path)} and added to next export.")

        workers.run_in_background(
            biostats.count_nuclear_foci, stack, state.mask,
            channel_name=name, background_mode=bg_mode,
            title=f"Counting nuclear foci on '{name}'...",
            on_done=_done,
            on_error=lambda exc: show_error(f"Foci counting failed: {exc}"),
        )
    btn_foci.clicked.connect(_count_foci)

    def _refresh_readouts():
        """Bring every readout of the session up to date (changed frames only)."""
        for path, (kind, params) in list(readout_specs.items()):
            stack = _quant_stack_by_name(params["channel"])
            roi_ok = (params["roi_layer"] in (None, "", _ROI_AUTO_FARCELL, _ROI_AUTO_MEDIAN,
                                              _ROI_AUTO_IMGMIN)
                      or params["roi_layer"] in viewer.layers)
            if stack is None or not roi_ok:
                show_info(f"Fluorescence of '{params['channel']}' not updated: its "
                          f"channel or background ROI is not loaded.")
                continue
            if _measure_source(params["channel"]) != params.get("source"):
                # the RAW source is not kept between sessions: never swap RAW
                # numbers for display ones behind the user's back
                show_info(f"Fluorescence of '{params['channel']}' not updated: it was "
                          f"measured from {params.get('source') or 'the displayed layer'}; "
                          f"set that measurement source again, then save or click.")
                continue
            try:
                _run_readout(kind, params, stack)
            except Exception as exc:
                show_error(f"Fluorescence of '{params['channel']}' not updated: {exc}")

    def _load_cached_readouts():
        import glob
        out_dir, base = _exports_dir_and_base()
        view = None if cell_mask["layer"] is None else np.asarray(cell_mask["layer"].data)
        notes = []
        for meta_file in sorted(glob.glob(os.path.join(out_dir, glob.escape(base) + "_*.cache.json"))):
            path = meta_file[:-len(".cache.json")] + ".csv"
            table, meta, stale = rc.load_at_open(path, state.mask, view)
            if table is None:
                continue
            p = meta["params"]
            suffix = rc.CN_SUFFIX if p.get("kind") == "cn" else rc.TEXTURE_SUFFIX
            if os.path.basename(path) != f"{base}_{p.get('channel')}{suffix}":
                continue                # another session sharing this exports/ folder
            readout_specs[path] = (p["kind"], p)
            _set_readout(path, table)
            notes.append(f"{p['channel']} {'C/N' if p['kind'] == 'cn' else 'texture'}"
                         + (f" ({len(stale)} edited frames left blank until the next "
                            f"click or save)" if stale else ""))
        if notes:
            show_info("Fluorescence loaded from the cache: " + ", ".join(notes) + ".")

    btn_nma = PushButton(text="Plot NMA")
    btn_compare = PushButton(text="Compare cell [A] vs dataset")
    btn_timeline = PushButton(text="Cell [A] over time")
    btn_cn_plot = PushButton(text="C/N ratio over time")
    btn_texture_plot = PushButton(text="Nuclear texture over time")
    btn_cn_plot.clicked.connect(lambda: _open_readout_plot("cn"))
    btn_texture_plot.clicked.connect(lambda: _open_readout_plot("texture"))

    btn_stats_lifetime = PushButton(text="Lifetime")
    btn_stats_migration = PushButton(text="Migration")
    btn_stats_motility = PushButton(text="Motility")
    btn_stats_area = PushButton(text="Area")
    btn_stats_growth = PushButton(text="Population growth curve")
    btn_stats_outcomes = PushButton(text="Outcome distribution")
    btn_stats_division = PushButton(text="Division events over time")
    btn_stats_msd = PushButton(text="Mean squared displacement (MSD)")
    btn_stats_export = PushButton(text="Export per-track summary (CSV)")
    btn_stats_export_frame = PushButton(text="Export per-frame colony summary (CSV)")

    # --- Survival, genealogy & event-aligned analyses ---
    km_event_cb = ComboBox(label="Survival event:",
                           choices=[OUTCOME_DEATH, OUTCOME_MITOSIS,
                                    OUTCOME_SENESCENCE, OUTCOME_EXIT])
    btn_stats_km = PushButton(text="Kaplan-Meier survival")
    btn_stats_cif = PushButton(text="Competing risks (CIF)")
    btn_stats_imt = PushButton(text="Cell cycle (IMT) & generations")
    btn_stats_sisters = PushButton(text="Sister-cell correlation")
    def _ev_align_event_choices(_widget=None):
        opts = list(biostats.EVENT_CHOICES)
        for p in treat.phases_from_config(treatment_config):
            key = f"phase:{p['name']}"
            if key not in opts:
                opts.append(key)
        return opts

    ev_align_event_cb = ComboBox(label="Align t=0 to:",
                                 choices=_ev_align_event_choices)
    ev_align_col_cb = ComboBox(label="Aligned metric:",
                               choices=["area_px", "nii", "circularity", "roundness", "aspect"])
    btn_stats_ev_align = PushButton(text="Event-aligned trajectory")
    btn_stats_paired = PushButton(text="Paired phase transition")
    btn_stats_pulses = PushButton(text="Detect signaling pulses")

    # --- Multi-experiment, inter-rater & publication export ---
    btn_superplot = PushButton(text="Multi-experiment SuperPlot...")
    btn_inter_rater = PushButton(text="Inter-rater agreement...")
    btn_pub_export = PushButton(text="Save last plot (SVG/PDF/PNG)...")

    # ---- new: temporal-gradient boxplot ----
    lbl_gradient = Label(value="--- TEMPORAL GRADIENT ---")
    # Quantity for the Y axis: area (from the mask) plus any numeric per-frame
    # column (e.g. area_px, perimeter once merged, x/y, speed columns).
    _grad_cols = ["area"] + [c for c in state.df.columns
                             if pd.api.types.is_numeric_dtype(state.df[c])
                             and c not in (COL_TRACK, COL_FRAME)]
    gradient_value = ComboBox(label="Quantity (Y):", choices=_grad_cols, value="area")
    gradient_group = ComboBox(
        label="Group boxes by (X):",
        choices=["final_outcome", COL_TREATMENT, "is_mitotic", "time"],
        value="final_outcome")
    btn_gradient = PushButton(text="Plot boxplot + temporal gradient")

    # ---- new: per-track trajectory plots (one line per cell) ----
    lbl_traj = Label(value="--- TRAJECTORY PLOTS ---")
    traj_mode = ComboBox(
        label="Plot type:",
        choices=["timeseries", "cumulative", "spider", "window"],
        value="timeseries")
    # Y choices for the timeseries mode: any numeric per-frame column, plus the
    # mask-derived perimeter/circularity (computed on demand).
    _traj_ts_cols = [c for c in state.df.columns
                     if pd.api.types.is_numeric_dtype(state.df[c])
                     and c not in (COL_TRACK, COL_FRAME)]
    _traj_ts_cols = (["area_px"] if "area_px" not in _traj_ts_cols else []) + _traj_ts_cols
    # Mask-derived columns computable on demand: perimeter/circularity, the NII
    # morphometry and the shape descriptors (eccentricity, solidity,
    # orientation, axis lengths). Deduped against columns already in the table.
    _extra_traj = ["perimeter", "circularity"] + list(analysis.MORPHOMETRY_COLS)
    _traj_ts_cols += [c for c in _extra_traj if c not in _traj_ts_cols]
    traj_y = ComboBox(label="Quantity (Y):", choices=_traj_ts_cols,
                      value=_traj_ts_cols[0])
    traj_window_kind = ComboBox(label="Window metric:",
                                choices=list(stats.WINDOW_MODES.keys()),
                                value="persistence")
    traj_window = SpinBox(label="Window size (frames):", value=11, min=3, max=999)
    traj_smooth = SpinBox(label="Smoothing (frames):", value=1, min=1, max=99)
    traj_maxtracks = SpinBox(label="Max tracks (0 = all):", value=0, min=0, max=100000)
    traj_labels = CheckBox(label="Label track IDs at line ends", value=True)
    btn_traj = PushButton(text="Plot trajectories")

    def _on_traj_mode_changed(value):
        # Show the relevant Y selector depending on mode.
        is_ts = value == "timeseries"
        is_win = value == "window"
        traj_y.visible = is_ts or value == "cumulative"
        traj_window_kind.visible = is_win
        traj_window.visible = is_win
        traj_smooth.visible = is_ts
    traj_mode.changed.connect(_on_traj_mode_changed)

    # ---- new: customizable plot ----
    lbl_custom = Label(value="--- CUSTOM PLOT ---")
    # Per-track summary columns (area, displacement, speed, etc.) the user can
    # plot in addition to the raw per-frame columns.
    SUMMARY_COLS = ["lifetime", "n_frames", "total_distance", "net_displacement",
                    "mean_speed", "directionality", "mean_area", "max_area",
                    "diffusion_coeff", "persistence_time", "mean_turning_angle",
                    "confinement_ratio", "first_frame", "last_frame"]
    raw_numeric = [c for c in state.df.columns
                   if pd.api.types.is_numeric_dtype(state.df[c])] or [COL_FRAME, COL_X, COL_Y]
    custom_source = ComboBox(label="Data source:",
                             choices=["per-frame table", "per-track summary"],
                             value="per-frame table")
    custom_x = ComboBox(label="X axis:", choices=raw_numeric,
                        value=COL_FRAME if COL_FRAME in raw_numeric else raw_numeric[0])
    custom_y = ComboBox(label="Y axis:", choices=raw_numeric,
                        value=COL_X if COL_X in raw_numeric else raw_numeric[0])
    custom_group = ComboBox(label="Group by:", choices=["(none)"] + list(stats.GROUPING_KEYS),
                            value="(none)")
    custom_kind = ComboBox(label="Kind:", choices=["scatter", "line"], value="scatter")
    custom_agg = ComboBox(label="Line aggregation:", choices=["mean", "median", "sum", "count"],
                          value="mean")
    custom_legend = CheckBox(label="Show legend", value=True)
    btn_custom = PushButton(text="Plot custom")

    @custom_source.changed.connect
    def _on_source_changed(value):
        # Swap the axis choices to match the selected data source.
        if value == "per-track summary":
            cols = SUMMARY_COLS + [COL_TRACK]
            grp = ["(none)", COL_TREATMENT, "final_outcome", "is_mitotic"]
        else:
            cols = raw_numeric
            grp = ["(none)"] + list(stats.GROUPING_KEYS)
        custom_x.choices = cols
        custom_y.choices = cols
        custom_group.choices = grp
        if cols:
            custom_x.value = cols[0]
            custom_y.value = cols[1] if len(cols) > 1 else cols[0]
        custom_group.value = "(none)"

    def stats_df():
        """The dataframe statistics should use, honoring the filter checkboxes.

        Two independent, composable filters: border-touching rows (partial
        measurements) and interpolated rows (gap-filled centroids with no real
        segmentation). Toggling the interpolated box lets you generate the same
        centroid-based figure (migration, MSD, directionality) with and without
        the synthesized frames, straight from the panel.
        """
        from .config import COL_INTERPOLATED
        df = state.df
        if exclude_border_cb.value:
            df = analysis.exclude_border_rows(df)
        if exclude_interp_cb.value and COL_INTERPOLATED in df.columns:
            df = df[~df[COL_INTERPOLATED].fillna(False).astype(bool)]
        # fluorescence measured in this session is plottable before any export
        return analysis.with_extra_tables(df, extra_feature_tables)

    def _refresh_plot_columns():
        """Offer newly measured columns in every plot's dropdowns."""
        new = []
        for t in extra_feature_tables:
            new += [c for c in t.columns if c not in state.df.columns and c not in new
                    and c not in (COL_TRACK, COL_FRAME)
                    and pd.api.types.is_numeric_dtype(t[c])]
        if not new:
            return

        def _extend(combo, extra):
            keep = combo.value
            choices = list(combo.choices)
            full = tuple(choices + [c for c in extra if c not in choices])
            # a callable becomes magicgui's default, so a later reset_choices
            # (e.g. when the panel is docked) keeps the new columns
            combo.choices = lambda _w, full=full: full
            if keep in combo.choices:
                combo.value = keep
        raw_numeric.extend(c for c in new if c not in raw_numeric)
        _extend(gradient_value, new)
        _extend(traj_y, new)
        _extend(ev_align_col_cb, new)
        if custom_source.value == "per-frame table":
            _extend(custom_x, new)
            _extend(custom_y, new)
        _timeline_after_edit(None, None, None)        # an open cell window too

    def get_summary():
        return analysis.compute_track_summary(
            stats_df(), state.mask,
            pixel_size=pixel_size_input.value,
            frame_interval=frame_interval_input.value)

    @btn_stats_lifetime.clicked.connect
    def _s_life():
        s = get_summary()
        if s.empty:
            return show_error("No valid tracks to analyze.")
        stats.show(stats.lifetime_figure(s, frame_interval_input.value))

    @btn_stats_migration.clicked.connect
    def _s_mig():
        s = get_summary()
        if s.empty:
            return show_error("No valid tracks to analyze.")
        stats.show(stats.migration_figure(s, pixel_size_input.value, frame_interval_input.value))

    @btn_stats_motility.clicked.connect
    def _s_motil():
        s = get_summary()
        if s.empty:
            return show_error("No valid tracks to analyze.")
        stats.show(stats.motility_figure(s, pixel_size_input.value, frame_interval_input.value))

    @btn_stats_area.clicked.connect
    def _s_area():
        s = get_summary()
        if s.empty or s["mean_area"].isna().all():
            return show_error("No area data available from the mask.")
        stats.show(stats.area_figure(s, stats_df(), state.mask, pixel_size_input.value,
                                     treatment_config, max_frame))

    @btn_stats_growth.clicked.connect
    def _s_growth():
        try:
            stats.show(stats.growth_figure(stats_df(), treatment_config, max_frame))
        except Exception as exc:
            show_error(str(exc))

    @btn_stats_outcomes.clicked.connect
    def _s_out():
        s = get_summary()
        if s.empty:
            return show_error("No valid tracks to analyze.")
        fig, counts = stats.outcomes_figure(s)
        stats.show(fig)
        print("\nOutcome distribution:\n", counts)

    @btn_stats_division.clicked.connect
    def _s_div():
        res = stats.division_figure(stats_df(), treatment_config, max_frame)
        if res is None:
            return show_error("No lineage links to analyze.")
        fig, total = res
        stats.show(fig)
        print(f"\nTotal divisions: {total}")

    @btn_stats_msd.clicked.connect
    def _s_msd():
        fig = stats.msd_figure(stats_df(), pixel_size_input.value, frame_interval_input.value)
        if fig is None:
            return show_error("Tracks too short / no data for MSD.")
        stats.show(fig)

    @btn_stats_km.clicked.connect
    def _s_km():
        ev = km_event_cb.value
        ev_tuple = ((OUTCOME_DEATH, OUTCOME_DEATH_OR_SENESCENCE) if ev == OUTCOME_DEATH else
                    (OUTCOME_SENESCENCE, OUTCOME_DEATH_OR_SENESCENCE) if ev == OUTCOME_SENESCENCE else
                    (ev,))
        try:
            fig = biostats.kaplan_meier_figure(
                stats_df(), event_outcomes=ev_tuple,
                frame_interval=frame_interval_input.value,
                time_table=time_axis["table"])
            stats.show(fig)
        except Exception as exc:
            show_error(str(exc))

    @btn_stats_imt.clicked.connect
    def _s_imt():
        try:
            fig = biostats.imt_and_generation_figure(
                stats_df(), summary=get_summary(),
                frame_interval=frame_interval_input.value,
                time_table=time_axis["table"])
            stats.show(fig)
        except Exception as exc:
            show_error(str(exc))

    @btn_stats_sisters.clicked.connect
    def _s_sisters():
        try:
            fig = biostats.sister_correlation_figure(
                stats_df(), summary=get_summary(),
                frame_interval=frame_interval_input.value,
                time_table=time_axis["table"])
            stats.show(fig)
        except Exception as exc:
            show_error(str(exc))

    @btn_stats_ev_align.clicked.connect
    def _s_ev_align():
        try:
            fig = biostats.event_aligned_figure(
                stats_df(), value_col=ev_align_col_cb.value,
                event=ev_align_event_cb.value,
                treatment_config=treatment_config,
                frame_interval=frame_interval_input.value,
                time_table=time_axis["table"],
                mask=state.mask)
            stats.show(fig)
        except Exception as exc:
            show_error(str(exc))

    @btn_stats_cif.clicked.connect
    def _s_cif():
        try:
            fig = biostats.competing_risks_figure(
                stats_df(), frame_interval=frame_interval_input.value,
                time_table=time_axis["table"])
            stats.show(fig)
        except Exception as exc:
            show_error(str(exc))

    @btn_stats_paired.clicked.connect
    def _s_paired():
        d = stats_df()
        pa, pb = config.TREAT_CONTROL, config.TREAT_TREATED
        if COL_TREATMENT in d.columns:
            avail = list(dict.fromkeys(str(v) for v in d[COL_TREATMENT].dropna()))
            if not ({pa, pb} <= set(avail)) and len(avail) >= 2:
                pa, pb = avail[0], avail[1]
        try:
            fig = biostats.paired_phase_figure(
                d, value_col=ev_align_col_cb.value,
                phase_a=pa, phase_b=pb, mask=state.mask)
            stats.show(fig)
        except Exception as exc:
            show_error(str(exc))

    @btn_stats_pulses.clicked.connect
    def _s_pulses():
        tid = int(id_a_input.value or 0) or None
        try:
            fig = biostats.pulse_detection_figure(
                stats_df(), value_col=ev_align_col_cb.value,
                track_id=tid, frame_interval=frame_interval_input.value)
            stats.show(fig)
        except Exception as exc:
            show_error(str(exc))

    @btn_superplot.clicked.connect
    def _open_superplot():
        dlg = ui_dialogs.SuperPlotDialog(None, default_folder=work_dir)
        open_dialogs["superplot"] = dlg
        dlg.show()
        dlg.raise_()

    @btn_inter_rater.clicked.connect
    def _open_inter_rater():
        def _jump_track(tid):
            sub = state.df.loc[state.df[COL_TRACK] == int(tid), COL_FRAME].dropna()
            f0 = int(sub.min()) if not sub.empty else current_frame()
            jump_to(f0, int(tid))
        dlg = ui_dialogs.InterRaterDialog(None, default_a=work_dir, on_jump=_jump_track)
        open_dialogs["inter_rater"] = dlg
        dlg.show()
        dlg.raise_()

    @btn_pub_export.clicked.connect
    def _open_pub_export():
        fig = stats.last_figure()
        if fig is None:
            return show_error("Generate a plot first.")
        out_dir, _ = _exports_dir_and_base()
        dlg = ui_dialogs.PublicationExportDialog(None, fig=fig, default_dir=out_dir)
        dlg.exec_()

    @btn_stats_export.clicked.connect
    def _s_export():
        # same time unit as <base>_summary.csv of SAVE ALL (hours once the time
        # axis is set); the on-screen plots keep frame-interval units
        s = analysis.compute_track_summary(
            stats_df(), state.mask, pixel_size=pixel_size_input.value,
            frame_interval=frame_interval_input.value, time_table=time_axis["table"])
        if s.empty:
            return show_error("No valid tracks to export.")
        path, _ = QFileDialog.getSaveFileName(
            None, "Export per-track summary",
            "track_summary.csv", "CSV Files (*.csv)")
        if not path:
            return
        s.to_csv(path, index=False)
        show_info(f"Summary exported: {path}")

    @btn_stats_export_frame.clicked.connect
    def _s_export_frame():
        d = stats_df()
        feat = exports.features_table(
            d, state.mask, pixel_size=pixel_size_input.value,
            frame_interval=frame_interval_input.value,
            extra_tables=list(extra_feature_tables) or None,
            time_table=time_axis["table"])
        fs = exports.frame_summary_table(feat, df=d, time_table=time_axis["table"])
        if fs.empty:
            return show_error("No valid frames to export.")
        path, _ = QFileDialog.getSaveFileName(
            None, "Export per-frame colony summary",
            "colony_frame_summary.csv", "CSV Files (*.csv)")
        if not path:
            return
        fs.to_csv(path, index=False)
        show_info(f"Per-frame colony summary exported ({len(fs)} frames): {path}")

    @btn_gradient.clicked.connect
    def _gradient():
        try:
            fig = stats.gradient_over_time(
                stats_df(), state.mask, value=gradient_value.value,
                pixel_size=pixel_size_input.value, frame_interval=frame_interval_input.value,
                group_by=gradient_group.value)
            stats.show(fig)
        except Exception as exc:
            show_error(str(exc))

    @btn_nma.clicked.connect
    def _nma():
        try:
            fig = stats.nma_scatter(
                stats_df(), state.mask,
                pixel_size=pixel_size_input.value,
                treatment_config=treatment_config)
            stats.show(fig)
        except Exception as exc:
            show_error(str(exc))

    @btn_compare.clicked.connect
    def _compare():
        a = id_a_input.value
        if a in (0, None) or int(a) <= 0:
            return show_error("Put a cell ID in [A] first.")
        try:
            pages = stats.compare_cell_pages(
                stats_df(), state.mask, int(a),
                pixel_size=pixel_size_input.value,
                frame_interval=frame_interval_input.value)
        except Exception as exc:
            return show_error(str(exc))
        dlg = CompareCellDialog(None, int(a), pages)
        open_dialogs["compare"] = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    # ---- one cell over time: follows [A], the current frame and every edit ----
    def _timeline_table(tid):
        cl = cell_mask["layer"]
        return analysis.track_timeline(
            state.df, state.mask, tid, extra_tables=extra_feature_tables,
            cell_stack=None if cl is None else cl.data)

    def _timeline_dlg():
        dlg = open_dialogs.get("timeline")
        return dlg if dlg is not None and dlg.isVisible() else None

    @btn_timeline.clicked.connect
    def _open_timeline():
        a = int(id_a_input.value or 0)
        if a <= 0:
            return show_error("Put a cell ID in [A] first.")
        if not (state.df[COL_TRACK] == a).any():
            return show_error(f"Cell {a} is not in the table.")
        def _center(y, x):
            viewer.camera.center = (y, x)
        def _focus_cell(on, tid):
            if on:
                id_a_input.value = int(tid)
            if bool(on) != focus_active["on"]:
                _focus()
        dlg = CellTimelineDialog(None, a, _timeline_table, jump_to, _center, _focus_cell)
        dlg.set_focus(focus_active["on"])
        open_dialogs["timeline"] = dlg
        dlg.set_frame(current_frame())
        dlg.show()
        dlg.raise_()

    def _timeline_follow_a(value):
        dlg = _timeline_dlg()
        if dlg is not None and value and int(value) != dlg.tid \
                and (state.df[COL_TRACK] == int(value)).any():
            dlg.show_cell(int(value))
            dlg.set_frame(current_frame())
    id_a_input.changed.connect(_timeline_follow_a)

    def _timeline_after_edit(action, ids, message):
        dlg = _timeline_dlg()
        if dlg is not None and (state.df[COL_TRACK] == dlg.tid).any():
            dlg.show_cell(dlg.tid)
            dlg.set_frame(current_frame())
    action_hooks.append(_timeline_after_edit)

    def _timeline_frame(event=None):
        dlg = _timeline_dlg()
        if dlg is not None:
            dlg.set_frame(current_frame())
    viewer.dims.events.current_step.connect(_timeline_frame)

    _load_cached_readouts()

    @btn_traj.clicked.connect
    def _traj():
        mode = traj_mode.value
        # In cumulative mode an empty/area Y means "use displacement"; allow a
        # blank meaning by passing None when the chosen column is the default.
        y = traj_y.value
        if mode == "window":
            y = traj_window_kind.value
        elif mode == "spider":
            y = None
        try:
            fig = stats.trajectories(
                stats_df(), mask=state.mask, mode=mode, y_col=y,
                treatment_config=treatment_config,
                pixel_size=pixel_size_input.value,
                frame_interval=frame_interval_input.value,
                window=int(traj_window.value), smooth=int(traj_smooth.value),
                max_tracks=(int(traj_maxtracks.value) or None),
                show_labels=traj_labels.value)
            stats.show(fig)
        except Exception as exc:
            show_error(str(exc))

    @btn_custom.clicked.connect
    def _custom():
        group = None if custom_group.value == "(none)" else custom_group.value
        # Choose the data source: raw per-frame table or the per-track summary.
        if custom_source.value == "per-track summary":
            source = get_summary()
            if source.empty:
                return show_error("No valid tracks for the summary.")
        else:
            source = stats_df()
            if custom_y.value in cells_mod.CELL_COLS and "cell_label" in source.columns:
                # a multinucleated cell repeats on every nucleus row: plot each
                # cell once per frame, or it is counted n times
                source = source[source["cell_label"] > 0].drop_duplicates(
                    [COL_FRAME, "cell_label"])
        try:
            fig = stats.custom_plot(source, custom_x.value, custom_y.value,
                                    group_by=group, agg=custom_agg.value,
                                    kind=custom_kind.value,
                                    show_legend=custom_legend.value)
            stats.show(fig)
        except Exception as exc:
            show_error(str(exc))

    # ==================================================================
    # HOTKEYS
    # ==================================================================
    # Single-key shortcuts for the most-used tools. overwrite=True makes them
    # win even when napari binds the same key, so they always fire; each bind is
    # guarded so an unrecognized key on an older napari never breaks startup.
    # The napari Labels painting keys are left untouched: the number row (layer
    # modes), "m" (new label) and the brush keys keep their napari meaning, so
    # manual mask painting still works.
    def _bind(key, fn):
        def _cb(viewer, _fn=fn):
            _fn()
        try:
            viewer.bind_key(key, _cb, overwrite=True)
        except Exception:
            pass

    def _hk_flag(outcome, action):
        finish(ops.apply_flag(state, id_a_input.value, outcome), action,
               [id_a_input.value])

    _bind("d", lambda: _hk_flag(OUTCOME_MITOSIS, "flag_mitosis"))   # division
    _bind("w", lambda: _hk_flag(OUTCOME_EXIT, "flag_exit"))         # went off-field
    _bind("k", lambda: _hk_flag(OUTCOME_DEATH, "flag_death"))       # killed
    _bind("h", lambda: _hk_flag(OUTCOME_SENESCENCE, "flag_senescence"))
    _bind("b", lambda: _hk_flag(OUTCOME_AMBIGUOUS, "flag_ambiguous"))
    _bind("c", lambda: finish(ops.clear_flag(state, id_a_input.value),
                              "flag_clear", [id_a_input.value]))     # clear

    _bind("g", lambda: finish(
        ops.merge(state, id_a_input.value, id_b_input.value),
        "merge", [id_a_input.value, id_b_input.value]))             # glue A->B
    _bind("s", lambda: finish(
        ops.swap_future(state, id_a_input.value, id_b_input.value, current_frame()),
        "swap_future", [id_a_input.value, id_b_input.value]))
    _bind("Shift-S", lambda: finish(
        ops.swap_local(state, id_a_input.value, id_b_input.value, current_frame()),
        "swap_local", [id_a_input.value, id_b_input.value]))
    _bind("n", lambda: finish(
        ops.relabel_new(state, id_a_input.value), "relabel", [id_a_input.value]))
    _bind("y", lambda: finish(
        ops.sync_masks(state, [current_frame()], treatment_config), "sync_frame"))
    _bind("l", _link)

    _bind("f", _focus)
    _bind("Shift-F", _lineage_focus)

    # Fluorescence channels: `v` toggles the visibility of the extra channel
    # layers as a group (off->on->off) at the current frame, so a reporter can be
    # flashed on to confirm a flagged event without leaving the canvas. With more
    # than one channel, Shift+V cycles which single channel is shown solo.
    _chan_state = {"idx": -1}  # -1 = all hidden; >=0 = that channel solo

    def _toggle_channels():
        if not channel_layer_names:
            return show_info("No extra fluorescence channels loaded.")
        any_visible = any(viewer.layers[n].visible for n in channel_layer_names
                          if n in viewer.layers)
        for n in channel_layer_names:
            if n in viewer.layers:
                viewer.layers[n].visible = not any_visible
        _chan_state["idx"] = -1
        show_info("Fluorescence channels " + ("hidden." if any_visible else "shown."))

    def _cycle_channels():
        if not channel_layer_names:
            return show_info("No extra fluorescence channels loaded.")
        _chan_state["idx"] = (_chan_state["idx"] + 1) % len(channel_layer_names)
        sel = _chan_state["idx"]
        for i, n in enumerate(channel_layer_names):
            if n in viewer.layers:
                viewer.layers[n].visible = (i == sel)
        show_info(f"Channel solo: {channel_layer_names[sel]}.")

    _bind("v", _toggle_channels)
    _bind("Shift-V", _cycle_channels)

    _bind(".", _next_unreviewed)
    _bind(",", _skip)
    _bind("a", _next_anomaly)
    _bind("Control-S", on_save)

    # ==================================================================
    # PANELS (assembled via curator.ui_sections)
    # ==================================================================
    _section_refs = []  # keep Container wrappers alive past GC

    def _section(title, widgets, collapsed=False):
        return ui_sections.make_section(title, widgets, _section_refs, collapsed=collapsed)

    # ---- Curation tab ----
    curation_header = Container(widgets=[
        instruction, progress_label, id_a_input, id_b_input, flag_filter], labels=True)
    _section_refs.append(curation_header)
    try:
        curation_header.native.layout().setContentsMargins(8, 6, 8, 4)
    except Exception:
        pass

    curation_sections = [
        _section("SETUP", [btn_treatment], collapsed=True),
        _section("NAVIGATION & VIEW",
                 [btn_focus, btn_tracks, btn_lineage_focus, lineage_progress,
                  btn_lineage_reviewed, btn_next_unreviewed, btn_skip_single,
                  btn_next_anomaly, btn_shuffle, btn_undo, btn_redo]),
        _section("BASIC CURATION",
                 [btn_merge, btn_swap_future, btn_swap_local, btn_new_track,
                  btn_sync_frame, btn_sync_all, btn_harmonize, btn_delete,
                  btn_delete_track, btn_rescue, btn_autotrack]),
        _section("OUTCOME FLAGS (on ID [A])",
                 [btn_flag_mitosis, btn_flag_exit, btn_flag_death,
                  btn_flag_senescence, btn_flag_ambiguous, btn_flag_clear]),
        _section("LINEAGE / GENEALOGY",
                 [btn_link_parent, btn_lineage_editor,
                  btn_cut_ghosts, btn_tree_plot, tree_max_families,
                  tree_include_singles, btn_validate]),
        _section("WHOLE-CELL MASK",
                 [btn_add_cell, lbl_cell, cell_min_frac, btn_pair_review,
                  btn_cell_nuclei],
                 collapsed=True),
        _section("REFINE PAINTED CELL",
                 [refine_target, refine_image, btn_refine, btn_new_cell, lbl_refine],
                 collapsed=True),
        _section("DIAGNOSTICS & EXPORT",
                 [btn_diagnose, btn_triage, btn_relink, gap_method, btn_fill_gaps,
                  btn_swaps, btn_morph, btn_export_cell, btn_export_video,
                  btn_export_ctc, btn_export_geff, save_backup_cb, btn_save],
                 collapsed=True),
    ]

    # ---- Statistics tab ----
    stats_header = Container(widgets=[
        pixel_size_input, frame_interval_input, exclude_border_cb,
        exclude_interp_cb, export_window], labels=True)
    _section_refs.append(stats_header)
    try:
        stats_header.native.layout().setContentsMargins(8, 6, 8, 4)
    except Exception:
        pass

    stats_sections = [
        _section("QUICK STATISTICS",
                 [btn_nma, btn_compare, btn_timeline, btn_cn_plot, btn_texture_plot,
                  btn_stats_lifetime, btn_stats_migration,
                  btn_stats_motility, btn_stats_area, btn_stats_growth,
                  btn_stats_outcomes, btn_stats_division, btn_stats_msd,
                  btn_stats_export, btn_stats_export_frame]),
        _section("SURVIVAL, GENEALOGY & EVENTS",
                 [km_event_cb, btn_stats_km, btn_stats_cif, btn_stats_imt,
                  btn_stats_sisters, ev_align_event_cb, ev_align_col_cb,
                  btn_stats_ev_align, btn_stats_paired, btn_stats_pulses],
                 collapsed=True),
        _section("MULTI-EXPERIMENT & TOOLS",
                 [btn_superplot, btn_inter_rater, btn_pub_export],
                 collapsed=True),
        _section("TEMPORAL GRADIENT",
                 [gradient_value, gradient_group, btn_gradient], collapsed=True),
        _section("TRAJECTORY PLOTS",
                 [traj_mode, traj_y, traj_window_kind, traj_window, traj_smooth,
                  traj_maxtracks, traj_labels, btn_traj], collapsed=True),
        _section("CUSTOM PLOT",
                 [custom_source, custom_x, custom_y, custom_group, custom_kind,
                  custom_agg, custom_legend, btn_custom], collapsed=True),
        _section("FLUORESCENCE",
                 [btn_add_channel, btn_config_channels, btn_measure_source,
                  lbl_measure_src,
                  cyto_channel, nuc_channel, bg_roi_layer,
                  ring_dilation, ring_gap, neighbor_gap, use_ellipse_cb,
                  btn_ring_preview, btn_ring_sweep,
                  btn_time_axis, lbl_time_axis,
                  btn_erk, btn_53bp1, btn_foci], collapsed=True),
    ]

    curation_scroll = ui_sections.build_scrollable_panel(
        curation_header.native, curation_sections,
        extra_header_widgets=[cell_summary_card])
    stats_scroll = ui_sections.build_scrollable_panel(
        stats_header.native, stats_sections)

    viewer.window.add_dock_widget(curation_scroll, name="Curation tools", area="right")
    try:
        viewer.window.add_dock_widget(stats_scroll, name="Statistics", area="right", tabify=True)
    except TypeError:
        viewer.window.add_dock_widget(stats_scroll, name="Statistics", area="right")

    update_visuals()
    _refresh_cell_card()
    _refresh_lineage_progress()
    _update_reviewed_button()
    napari.run()
    return viewer
