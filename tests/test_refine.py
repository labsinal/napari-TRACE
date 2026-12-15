"""Runnable checks for curator.refine (python test_refine.py)."""

import numpy as np

from curator.refine import refine_painted


def _scene():
    yy, xx = np.mgrid[:60, :60]
    img = np.full((60, 60), 100.0)
    cell = (yy - 30) ** 2 + (xx - 30) ** 2 <= 10 ** 2
    img[cell] = 400.0
    img[(yy - 30) ** 2 + (xx - 30) ** 2 <= 3 ** 2] = 120.0   # dark nucleus "hole"
    img[5:8, 5:8] = 400.0                                     # bright speck
    return img, cell


def test_thick_paint_shrinks_to_the_cell():
    img, cell = _scene()
    lab = np.zeros((60, 60), np.uint32)
    lab[2:48, 2:48] = 7          # thick, sloppy paint that also covers the speck
    keep, thr = refine_painted(lab, img, 7)
    assert 120 < thr < 400
    assert (keep == cell).all()  # hole filled, speck dropped, nothing outside


def test_refuses_when_nothing_to_do():
    img, _ = _scene()
    lab = np.zeros((60, 60), np.uint32)
    for bad, msg in ((lab, "fewer"),):
        try:
            refine_painted(bad, img, 7)
        except ValueError as e:
            assert msg in str(e)
        else:
            raise AssertionError("should refuse")
    lab[50:58, 50:58] = 3        # paint over flat background only
    try:
        refine_painted(lab, img, 3)
    except ValueError as e:
        assert "flat" in str(e)
    else:
        raise AssertionError("should refuse flat area")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
