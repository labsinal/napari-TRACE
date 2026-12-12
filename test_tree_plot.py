"""Lineage tree on a time axis (python test_tree_plot.py [out.png])."""
import sys

import matplotlib
matplotlib.use("Agg")
import pandas as pd

from curator.tree_plot import lineage_tree_figure
from curator.timeaxis import build_time_table


def _family():
    # 1 lives frames 0-9 and divides into 2 (10-29) and 3 (10-14, dies);
    # 2 divides into 4 (30-59) and 5 (30-44, leaves); 4 divides into
    # 6 (60-79, senescent) and 7 (60-69, pre-0.12 "Death/Senescence")
    spans = {1: (0, 9, 0, "Mitosis"), 2: (10, 29, 1, "Mitosis"), 3: (10, 14, 1, "Death"),
             4: (30, 59, 2, "Mitosis"), 5: (30, 44, 2, "Exit"),
             6: (60, 79, 4, "Senescence"), 7: (60, 69, 4, "Death/Senescence"),
             8: (60, 99, 4, "Unknown")}
    rows = [{"track_id": t, "frame": f, "pos_x": 0.0, "pos_y": 0.0,
             "parent_id": p, "outcome": o}
            for t, (a, b, p, o) in spans.items() for f in range(a, b + 1)]
    return pd.DataFrame(rows), spans


def test_dots_sit_at_birth_and_colour_is_life():
    df, spans = _family()
    fig = lineage_tree_figure(df)
    ax = fig.axes[0]
    sc = ax.collections[2]            # life lines, links, nodes, arrows, bars
    ys = sc.get_offsets()[:, 1]
    assert sorted(ys) == sorted(float(a) for a, *_ in spans.values())
    assert sorted(sc.get_array()) == sorted(float(b - a) for a, b, *_ in spans.values())
    lo, hi = ax.get_ylim()
    assert lo > hi, "time must run downwards"
    links = ax.collections[1].get_segments()          # right-angle division links
    for seg in links:
        (x0, y0), (x1, y1), (x2, y2) = seg
        assert y0 == y1 and x1 == x2                  # across, then straight down
    # end marks: arrow for 8 (still there at frame 99), bar for 5 (left the
    # field), X for 3 (died), square for 6 (senescent), plus for 7 (old label),
    # none for the dividing 1, 2 and 4
    # (half a frame past the last appearance, so a dot never hides under its mark)
    marks = [list(c.get_offsets()[:, 1]) for c in ax.collections[3:8]]
    assert marks == [[99.5], [44.5], [14.5], [79.5], [69.5]], marks
    assert len(fig.legends[0].get_texts()) == 5
    return fig


def test_hours_when_a_time_table_is_given():
    df, _ = _family()
    tt = build_time_table(n_frames=100, frame_interval=0.5)
    ax = lineage_tree_figure(df, time_table=tt).axes[0]
    assert max(ax.collections[2].get_offsets()[:, 1]) == 30.0      # frame 60 = 30 h
    assert "hours" in ax.get_ylabel()


if __name__ == "__main__":
    fig = test_dots_sit_at_birth_and_colour_is_life(); print("ok test_dots_sit_at_birth_and_colour_is_life")
    test_hours_when_a_time_table_is_given(); print("ok test_hours_when_a_time_table_is_given")
    if len(sys.argv) > 1:
        fig.savefig(sys.argv[1], dpi=110)
