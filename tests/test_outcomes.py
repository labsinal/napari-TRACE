"""Death and Senescence are separate outcomes (python test_outcomes.py)."""
import pandas as pd

from curator import analysis, data_io
from curator.config import (OUTCOME_DEATH, OUTCOME_SENESCENCE,
                            OUTCOME_DEATH_OR_SENESCENCE, FINAL_OUTCOMES)


def test_labels_are_translated_and_the_old_one_is_kept():
    df = pd.DataFrame({"outcome": ["Morte", "senescência", "Senescence",
                                   "Death/Senescence", "death"]})
    out = list(data_io._translate_outcomes(df)["outcome"])
    assert out == [OUTCOME_DEATH, OUTCOME_SENESCENCE, OUTCOME_SENESCENCE,
                   OUTCOME_DEATH_OR_SENESCENCE, OUTCOME_DEATH]
    assert {OUTCOME_DEATH, OUTCOME_SENESCENCE, OUTCOME_DEATH_OR_SENESCENCE} <= set(FINAL_OUTCOMES)


def test_a_senescent_cell_that_vanishes_is_not_explained():
    # three cells vanish after frame 1: one died, one pre-0.12 death/senescence,
    # one senescent. Only the first two are legitimate disappearances.
    rows = [{"track_id": t, "frame": f, "pos_x": 0.0, "pos_y": 0.0, "outcome": o}
            for t, o in ((1, OUTCOME_DEATH), (2, OUTCOME_DEATH_OR_SENESCENCE),
                         (3, OUTCOME_SENESCENCE), (4, "")) for f in range(2)]
    rows += [{"track_id": 4, "frame": 2, "pos_x": 0.0, "pos_y": 0.0, "outcome": ""}]
    rep = analysis.check_mass_conservation(pd.DataFrame(rows))
    row = [r for r in rep.rows if r["frame"] == 1][0]
    assert row["unexplained_disappeared"] == {3}, row


if __name__ == "__main__":
    test_labels_are_translated_and_the_old_one_is_kept(); print("ok test_labels_are_translated_and_the_old_one_is_kept")
    test_a_senescent_cell_that_vanishes_is_not_explained(); print("ok test_a_senescent_cell_that_vanishes_is_not_explained")
