"""Working in the experiment folder itself (python test_in_place.py)."""
import os
import tempfile

import numpy as np
import tifffile

from curator import data_io


def _folder():
    d = os.path.join(tempfile.mkdtemp(), "exp1")
    os.makedirs(d)
    open(os.path.join(d, "tracks.csv"), "w").write("track_id,frame\n1,0\n")
    tifffile.imwrite(os.path.join(d, "mask.tif"), np.ones((2, 4, 4), np.uint32))
    return d


def test_no_copy_and_originals_kept():
    d = _folder()
    before = sorted(os.listdir(os.path.dirname(d)))
    work, first = data_io.setup_working_directory(d)
    assert work == d and first
    assert sorted(os.listdir(os.path.dirname(d))) == before, "a sibling folder was created"
    assert data_io.existing_curated(d) == (None, None)
    csv, mask = data_io.curated_paths(d, os.path.join(d, "tracks.csv"),
                                      os.path.join(d, "mask.tif"), mask_built=False)
    assert (os.path.basename(csv), os.path.basename(mask)) == ("tracks_curated.csv",
                                                               "mask_curated.tif")
    open(csv, "w").write("x")
    tifffile.imwrite(mask, np.zeros((2, 4, 4), np.uint32))
    assert data_io.existing_curated(d) == (csv, mask)
    # reopening keeps the same names (no *_curated_curated)
    assert data_io.curated_paths(d, csv, mask, mask_built=False) == (csv, mask)
    assert open(os.path.join(d, "tracks.csv")).read().startswith("track_id")
    print("ok test_no_copy_and_originals_kept")


def test_built_stack_is_not_copied_again():
    d = _folder()
    data_io.setup_working_directory(d)
    built = os.path.join(d, "masks_stack.tif")
    tifffile.imwrite(built, np.ones((2, 4, 4), np.uint32))
    _, mask = data_io.curated_paths(d, os.path.join(d, "tracks.csv"), built, mask_built=True)
    assert mask == built
    _, mask = data_io.curated_paths(d, os.path.join(d, "tracks.csv"), built, mask_built=False)
    assert mask == built, "reopened built stack got renamed"
    print("ok test_built_stack_is_not_copied_again")


def test_legacy_curated_folder_is_reused():
    d = _folder()
    legacy = d + "_curated"
    os.makedirs(legacy)
    data_io.write_meta(legacy, {"source_folder": d, "version": 6})
    assert data_io.setup_working_directory(d) == (legacy, False)
    assert not os.path.exists(os.path.join(d, data_io.METADATA_FILE))
    print("ok test_legacy_curated_folder_is_reused")


if __name__ == "__main__":
    test_no_copy_and_originals_kept()
    test_built_stack_is_not_copied_again()
    test_legacy_curated_folder_is_reused()
