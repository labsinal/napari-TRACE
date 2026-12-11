"""
Refine a coarsely painted cell against the image (CloMA-style assistant).

Principle taken from CloMA's reference mode (labsinal/CloMA,
``segmentation.reference_separation``, MIT): paint a thick label over the
object, then keep only the painted pixels that are brighter than a threshold.

Differences from CloMA, on purpose:
  * the threshold is Otsu computed ONLY on the painted pixels (the cell plus the
    background ring the brush caught), not on the whole image -- one dim cell in
    a field of bright ones still gets its own cut. It needs the brush to catch
    some background: a painting entirely inside the cell has no "background"
    class and the cut lands inside the cell;
  * holes are filled and only the largest connected piece is kept, so the cell
    comes back whole instead of as fragments.

Assumes the object is BRIGHTER than its surroundings (fluorescence). On phase
contrast / bright-field it is not expected to work. Nothing here imports Qt.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu


def refine_painted(labels_plane, image_plane, label, min_pixels=10):
    """Return ``(keep, threshold)`` for one painted label in one frame.

    ``keep`` is a boolean H x W array: the painted pixels of ``label`` that are
    above the Otsu threshold of the painted pixels, holes filled, largest
    connected component only. Raises ValueError when there is nothing sensible
    to do (too little paint, flat image, nothing above threshold).
    """
    painted = np.asarray(labels_plane) == label
    if painted.sum() < min_pixels:
        raise ValueError(f"label {label} has fewer than {min_pixels} painted pixels "
                         f"in this frame")
    img = np.asarray(image_plane, dtype=float)
    vals = img[painted]
    if vals.min() == vals.max():
        raise ValueError("the image is flat inside the painted area")
    thr = float(threshold_otsu(vals))
    keep = ndi.binary_fill_holes(painted & (img > thr)) & painted
    lab, n = ndi.label(keep)
    if n == 0:
        raise ValueError("no pixel of the painted area is above the threshold")
    if n > 1:
        keep = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return keep, thr
