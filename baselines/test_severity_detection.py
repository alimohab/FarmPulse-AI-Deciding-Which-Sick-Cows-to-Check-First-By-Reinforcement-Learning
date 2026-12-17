"""Checks of severity_detection.py on made-up records. Run with ``python test_severity_detection.py`` or ``pytest``.

The chunked results must not depend on the chunk size, and must equal plain in-memory versions of the same numbers.
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from severity_detection import analyse

S_VALUES = [0.0, 10 * 0.15 / 0.55, 10 * 0.25 / 0.55, 10 * 0.30 / 0.55, 10 * 0.40 / 0.55, 10.0, 2.0, 6.0, 8.0]


def fake_records(seed=0, cows=12):
    """Hourly rows sorted by cow then time, with gaps, missing scores and a score that is weakly linked to records."""
    rng, frames = np.random.default_rng(seed), []
    for i in range(cows):
        hours = np.cumsum(rng.choice([1, 1, 1, 1, 2, 30], size=rng.integers(50, 400)))
        record = (rng.random(len(hours)) < 0.03).astype(float)
        record = np.convolve(record, np.ones(6), "same").clip(max=1)                 # runs, like a 24 h maximum
        s = np.where(rng.random(len(hours)) < 0.4 + 0.4 * record, rng.choice(S_VALUES, len(hours)), 0.0)
        s[rng.random(len(hours)) < 0.02] = np.nan
        frames.append(pd.DataFrame({"ts": pd.Timestamp("2020-01-01") + pd.to_timedelta(hours, unit="h"),
                                    "cow_id": f"{1 + i % 5}_{i}", "farm": 1 + i % 5, "S": s, "record": record}))
    return pd.concat(frames, ignore_index=True)


def write(df):
    path = Path(tempfile.mkdtemp()) / "records.csv"
    df.to_csv(path, index=False)
    return path


def average_precision(y, s):
    """Average precision with tied scores as one threshold (scikit-learn's definition), from the sorted rows."""
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]          # last row of each run of equal scores
    tp = np.cumsum(y)[last]
    fp = (last + 1) - tp
    recall, precision = tp / y.sum(), tp / (tp + fp)
    return np.sum(np.diff(np.r_[0, recall]) * precision)


def roc_auc(y, s):
    """Probability that a positive scores above a negative, ties counting half."""
    pos, neg = s[y], s[~y]
    return ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))


def events_in_memory(df, window=24):
    """The event rules written out row by row."""
    rows = []
    for cow_id, cow in df.groupby("cow_id", sort=False):
        t = cow["ts"].astype("int64").to_numpy() / 3.6e12
        s, y = cow["S"].fillna(-np.inf).to_numpy(), cow["record"].to_numpy() > 0
        for i in range(len(t)):
            if y[i] and (i == 0 or not y[i - 1] or t[i] - t[i - 1] > 24):
                near = (t >= t[i] - window) & (t <= t[i] + window)
                rows.append({"farm": cow["farm"].iloc[0], "kind": "event", "highest": s[near].max()})
        day = t[0]
        while day <= t[-1]:
            if not (np.abs(t[y] - day) <= 2 * window).any():
                near = (t >= day - window) & (t <= day + window)
                rows.append({"farm": cow["farm"].iloc[0], "kind": "control", "highest": s[near].max() if near.any() else -np.inf})
            day += 24
    return pd.DataFrame(rows)


def test_chunk_size_does_not_matter():
    path = write(fake_records())
    whole = analyse(path, chunksize=10**9, verbose=False)
    for size in (1, 7, 333):
        part = analyse(path, chunksize=size, verbose=False)
        for a, b in zip(whole, part):
            pd.testing.assert_frame_equal(a, b)


def test_snapshot_level_matches_in_memory():
    df = fake_records(1)
    snapshots, pr, _ = analyse(write(df), chunksize=97, verbose=False)
    for name, d in {"all farms": df, **{f"farm {f}": g for f, g in df.groupby("farm")}}.items():
        d = d.dropna(subset=["S"])
        y, s = (d["record"] > 0).to_numpy(), d["S"].round(9).to_numpy()
        row = snapshots.set_index("farms").loc[name]
        assert np.isclose(row["AUPRC"], average_precision(y, s)), name
        assert np.isclose(row["ROC AUC"], roc_auc(y, s)), name
        assert np.isclose(row["AUPRC of no information"], y.mean()), name
        for level, t in {"Low": 1, "Medium": 3, "High": 6, "Urgent": 8}.items():
            alert = s >= t
            assert np.isclose(row[f"recall, {level}+"], (alert & y).sum() / y.sum()), (name, level)
            assert np.isclose(row[f"share alerted, {level}+"], alert.mean()), (name, level)
            if alert.any():
                assert np.isclose(row[f"precision, {level}+"], (alert & y).sum() / alert.sum()), (name, level)
    assert snapshots["rows without score or record"].iloc[0] == df["S"].isna().sum()
    assert list(pr.columns) == ["farms", "score at least", "recall", "precision", "share alerted"]
    last = pr[pr["farms"] == "all farms"].iloc[-1]                 # the lowest score alerts every snapshot
    assert np.isclose(last["recall"], 1) and np.isclose(last["share alerted"], 1)


def test_event_level_matches_in_memory():
    df = fake_records(2)
    _, _, events = analyse(write(df), chunksize=50, verbose=False)
    ref = events_in_memory(df)
    for name, d in {"all farms": ref, **{f"farm {f}": g for f, g in ref.groupby("farm")}}.items():
        row = events.set_index("farms").loc[name]
        ev, ctl = d[d["kind"] == "event"], d[d["kind"] == "control"]
        assert row["events"] == len(ev) and row["control windows"] == len(ctl), name
        for level, t in {"Low": 1, "Medium": 3, "High": 6, "Urgent": 8}.items():
            assert np.isclose(row[f"recall, {level}+"], (ev["highest"] >= t).mean()), (name, level)
            assert np.isclose(row[f"alert rate without an event, {level}+"], (ctl["highest"] >= t).mean()), (name, level)


def test_unsorted_records_are_refused():
    df = fake_records(3, cows=4)
    shuffled = pd.concat([df[df["cow_id"] == df["cow_id"].iloc[0]].iloc[:20], df.iloc[20:], df.iloc[:0]])
    shuffled = pd.concat([shuffled, df[df["cow_id"] == df["cow_id"].iloc[0]].iloc[20:]])
    try:
        analyse(write(shuffled), chunksize=40, verbose=False)
    except ValueError as e:
        assert "not sorted" in str(e)
    else:
        raise AssertionError("unsorted records were accepted")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"{name}: ok")
