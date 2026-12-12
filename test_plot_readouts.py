"""Measured fluorescence reaches the plots, and hovering a line names its track."""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from matplotlib.backend_bases import MouseEvent

from curator import analysis, stats


def _df():
    return pd.DataFrame({"track_id": [1, 1, 2, 2], "frame": [0, 1, 0, 1],
                         "pos_x": 1.0, "pos_y": 1.0})


def test_session_readouts_join_the_plot_table():
    erk = pd.DataFrame({"track_id": [1, 2, 2], "frame": [1, 0, 0],
                        "erk_cn_ratio": [1.5, 0.8, 9.9]})       # duplicate row
    again = erk.assign(erk_cn_ratio=0.0)                          # later, same column
    out = analysis.with_extra_tables(_df(), [erk, again, None])
    assert len(out) == 4, "a duplicated measurement must not duplicate rows"
    v = out.set_index(["track_id", "frame"])["erk_cn_ratio"]
    assert v[(1, 1)] == 1.5 and v[(2, 0)] == 0.8 and np.isnan(v[(1, 0)])
    assert list(analysis.with_extra_tables(_df(), []).columns) == list(_df().columns)


def _hover(fig, ax, x, y):
    px, py = ax.transData.transform((x, y))
    fig.canvas.callbacks.process("motion_notify_event",
                                 MouseEvent("motion_notify_event", fig.canvas, px, py))
    tips = [t for t in ax.texts if t.get_visible() and t.get_text()]
    return tips[0].get_text() if tips else None


def test_hover_names_the_track_of_a_line():
    d = _df().assign(erk_cn_ratio=[1.0, 2.0, 5.0, 6.0])
    fig = stats.custom_plot(d, "frame", "erk_cn_ratio", group_by="track_id",
                            kind="line", show_legend=False)
    stats._hover_track_ids(fig)
    fig.canvas.draw()
    ax = fig.axes[0]
    assert _hover(fig, ax, 0.5, 5.5) == "track_id 2"
    assert _hover(fig, ax, 0.5, 1.5) == "track_id 1"
    assert _hover(fig, ax, 0.5, 3.5) is None, "between lines: no label"


if __name__ == "__main__":
    test_session_readouts_join_the_plot_table(); print("ok test_session_readouts_join_the_plot_table")
    test_hover_names_the_track_of_a_line(); print("ok test_hover_names_the_track_of_a_line")
