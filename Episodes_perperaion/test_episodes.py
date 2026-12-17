"""Episode rules on a hand-made sequence of 2 cows. Run with ``python test_episodes.py`` or ``pytest``.

Cow 4_1:  N  S3 N N N S2 N N N N N N  N  S4 S4
          -  |---- episode 0 ---------|  -  |ep 1|
          3 Normal hours do not end episode 0; the 6 Normal hours at the end do (recovered_6_normal).
          Episode 1 is cut off when the next row belongs to cow 4_2 (cow_changed).
Cow 4_2:  S1 N N N N N N  S2 N N
          |-- episode 2 -| |ep 3 |
          Episode 2 starts on the cow's first row (left_censored) and ends after 6 Normal hours.
          Episode 3 ends with the cow's last row (cow_changed), after only 2 Normal hours.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checks_and_save import check_episodes  # noqa: E402
from config import ACTION_LABELS, CHECK_OF_LEVEL, NORMAL, STATE_OF_LEVEL  # noqa: E402
from episodes import all_episode_tuples, build_episodes  # noqa: E402

LEVEL_OF = {"N": NORMAL, "S1": 4, "S2": 3, "S3": 2, "S4": 1}
COW_A = "N S3 N N N S2 N N N N N N N S4 S4".split()
COW_B = "S1 N N N N N N S2 N N".split()


def make_decision():
    rows = []
    for cow, seq in [("4_1", COW_A), ("4_2", COW_B)]:
        start = pd.Timestamp("2015-01-01")
        for h, s in enumerate(seq):
            rows.append({"cow_id": cow, "farm": 4, "ts": start + pd.Timedelta(hours=h), "level": LEVEL_OF[s]})
    df = pd.DataFrame(rows)
    df["S"] = df["level"] * 2.0
    df["state"] = df["level"].map(STATE_OF_LEVEL)
    df["logged_action"] = df["level"].map(CHECK_OF_LEVEL)          # NaN for Normal, like build_decision
    df["logged_action_label"] = df["logged_action"].map(ACTION_LABELS)
    # shuffled on purpose: the episodes must be built on rows sorted by cow_id, then ts
    return df.sample(frac=1, random_state=0).reset_index(drop=True)


def test_episode_rules():
    decision = make_decision()
    snapshots, steps, episodes = build_episodes(decision)
    tuples = all_episode_tuples(steps)

    assert episodes["cow_id"].tolist() == ["4_1", "4_1", "4_2", "4_2"]
    assert episodes["end_reason"].tolist() == ["recovered_6_normal", "cow_changed", "recovered_6_normal", "cow_changed"]
    assert episodes["n_snapshots"].tolist() == [11, 2, 7, 3]
    assert episodes["left_censored"].tolist() == [False, False, True, False]

    # 3 Normal hours stay inside episode 0; the 6 Normal hours are its last tuples and the last one has no action
    assert tuples[0] == [("S3", "A3"), ("Normal", None), ("Normal", None), ("Normal", None), ("S2", "A2")] + \
        [("Normal", None)] * 6
    # cut off by the change of cow: ends at cow 4_1's last row, last tuple has no action
    assert tuples[1] == [("S4", "A4"), ("S4", None)]
    assert episodes.loc[1, "end_ts"] == pd.Timestamp("2015-01-01 14:00")
    assert tuples[2] == [("S1", "A2")] + [("Normal", None)] * 6
    assert tuples[3] == [("S2", "A2"), ("Normal", None), ("Normal", None)]

    # Normal hours outside episodes (cow 4_1 hours 0 and 12) belong to no episode
    a = snapshots[snapshots["cow_id"] == "4_1"].sort_values("ts")
    assert a["case_id"].tolist() == [-1] + [0] * 11 + [-1, 1, 1]
    assert steps["terminal"].sum() == 2 and steps["truncated"].sum() == 2

    check_episodes(decision, steps)   # the checks the full run uses pass on this data


def test_check_catches_wrong_end():
    decision = make_decision()
    _, steps, _ = build_episodes(decision)
    bad = steps.copy()
    bad.loc[bad["terminal"], "terminal"] = False   # pretend episode 0 did not end at its 6th Normal hour
    try:
        check_episodes(decision, bad)
    except AssertionError:
        return
    raise AssertionError("check_episodes accepted an episode that does not end at the 6th Normal hour")


if __name__ == "__main__":
    test_episode_rules()
    test_check_catches_wrong_end()
    print("all tests passed")
