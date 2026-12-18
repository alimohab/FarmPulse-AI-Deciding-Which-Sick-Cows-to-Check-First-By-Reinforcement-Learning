"""How well does the severity score S find the recorded health events? AUPRC and recall, read in chunks.

    python severity_detection.py                                   # Episodes_perperaion/outputs/episodes/records.csv
    python severity_detection.py path/to/records.csv               # or a zip that contains records.csv
    python severity_detection.py records.csv --chunksize 500000 --out results/

records.csv is the hourly snapshot table written by Episodes_perperaion/prepare_episodes.py (about 570 MB, all five
farms). It is never loaded whole: it is read in chunks of --chunksize rows, and only these columns are kept:
ts, cow_id, farm, the score (--score, default S) and record. `record` is 1 when a health event (lameness, mastitis,
LPS, acidosis, other disease) was recorded for the cow in the 24 hours up to the snapshot; S covers the same 24 hours.

1. Snapshot level (severity_detection.csv, severity_pr_curve.csv). Every snapshot is a case, `record` > 0 the label.
   S takes only a few distinct values, so counting positives and negatives per value gives the exact precision-recall
   curve without keeping the rows. AUPRC is average precision (as scikit-learn computes it: tied scores form one
   threshold); a score with no information has AUPRC equal to the share of positive snapshots, given next to it.
   Recall, precision and the share of snapshots alerted are given at each level's threshold (S >= 1, 3, 6, 8).
2. Event level (severity_events.csv). An event is a run of snapshots with `record` > 0; a new one starts after a
   snapshot without a record or a gap of more than 24 hours. It is found at a level if S reaches that level in the
   --window hours (default 24) before or after the event's first snapshot. The same window around control times,
   once a day per cow and at least 2 windows away from any record, gives the alert rate without an event: recall
   means little unless it is clearly above that rate.

Rows must be sorted by cow, then time, as prepare_episodes.py writes them; this is checked. Each cow is handled when
its last row has been read, so a cow split over two chunks is handled whole.
"""
import argparse
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_RECORDS = HERE.parent / "Episodes_perperaion" / "outputs" / "episodes" / "records.csv"
LEVELS = ["Normal", "Low", "Medium", "High", "Urgent"]
THRESHOLDS = {"Low": 1.0, "Medium": 3.0, "High": 6.0, "Urgent": 8.0}         # snapshots.score_to_level
DECIMALS = 9                                                                 # scores closer than this are tied


@contextmanager
def open_records(path):
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.rsplit("/", 1)[-1] == "records.csv")
            with z.open(name) as f:
                yield f
    else:
        with open(path, "rb") as f:
            yield f


def thresholds_for(score):
    """--score level counts levels 0 to 4, not S: then level >= 1 is Low and above, and so on."""
    return {name: float(i + 1) for i, name in enumerate(THRESHOLDS)} if score.startswith("level") else THRESHOLDS


# ---------------------------------------------------------------- 1. snapshot level

def add_counts(counts, chunk, score):
    """counts: Series indexed by (farm, score value, label) -> snapshots."""
    key = pd.DataFrame({"farm": chunk["farm"].to_numpy(), "score": chunk[score].round(DECIMALS).to_numpy(),
                        "label": (chunk["record"] > 0).to_numpy()})
    new = key.groupby(["farm", "score", "label"]).size()
    return new if counts is None else counts.add(new, fill_value=0)


def curve(neg, pos):
    """neg, pos: snapshots per distinct score value, any order. Returns the PR / ROC points from the highest score
    down, one per distinct value, and the summary numbers."""
    order = np.argsort(-neg.index.to_numpy())
    values = neg.index.to_numpy()[order]
    fp, tp = np.cumsum(neg.to_numpy()[order]), np.cumsum(pos.to_numpy()[order])
    P, N = tp[-1], fp[-1]
    recall, precision = tp / P, tp / (tp + fp)
    ap = float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))
    fpr = np.concatenate([[0.0], fp / N])
    tpr = np.concatenate([[0.0], recall])
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    points = pd.DataFrame({"score at least": values, "recall": recall, "precision": precision,
                           "share alerted": (tp + fp) / (P + N)})
    return points, {"snapshots": int(P + N), "with a record": int(P), "AUPRC": ap, "AUPRC of no information": P / (P + N),
                    "ROC AUC": auc}


def snapshot_tables(counts, score):
    rows, pr = [], []
    by_farm = {f"farm {f}": counts.xs(f, level="farm") for f in counts.index.get_level_values("farm").unique()}
    for name, c in {"all farms": counts.groupby(level=["score", "label"]).sum(), **by_farm}.items():
        c = c.unstack("label", fill_value=0).reindex(columns=[False, True], fill_value=0)
        if c[True].sum() == 0 or c[False].sum() == 0:
            rows.append({"farms": name, "snapshots": int(c.to_numpy().sum()), "with a record": int(c[True].sum())})
            continue
        points, row = curve(c[False], c[True])
        for level, t in thresholds_for(score).items():
            hit = points[points["score at least"] >= t - 10 ** -DECIMALS]
            last = hit.iloc[-1] if len(hit) else pd.Series({"recall": 0.0, "precision": np.nan, "share alerted": 0.0})
            row |= {f"recall, {level}+": last["recall"], f"precision, {level}+": last["precision"],
                    f"share alerted, {level}+": last["share alerted"]}
        rows.append({"farms": name, **row})
        pr.append(points.assign(farms=name))
    pr = pd.concat(pr, ignore_index=True)
    return pd.DataFrame(rows), pr[["farms", *(c for c in pr.columns if c != "farms")]]


# ---------------------------------------------------------------- 2. event level

def cow_windows(cow, score, window):
    """For one cow's rows (sorted by time): the highest score near each event and near each control time."""
    t = (cow["ts"].to_numpy("datetime64[s]").astype(np.int64) / 3600.0)
    s = cow[score].to_numpy(float)
    s = np.where(np.isnan(s), -np.inf, s)
    y = cow["record"].to_numpy() > 0
    prev_y = np.concatenate([[False], y[:-1]])
    gap = np.concatenate([[np.inf], np.diff(t)])
    starts = np.flatnonzero(y & (~prev_y | (gap > 24)))

    # control times: one per day from the cow's first snapshot, no record within 2 windows
    anchors = t[0] + 24 * np.arange(int((t[-1] - t[0]) // 24) + 1)
    rec_t = t[y]
    if len(rec_t):
        k = np.searchsorted(rec_t, anchors)
        near = np.minimum(np.abs(anchors - rec_t[np.clip(k, 0, len(rec_t) - 1)]),
                          np.abs(anchors - rec_t[np.clip(k - 1, 0, len(rec_t) - 1)]))
        anchors = anchors[near > 2 * window]

    def highest(centres):
        lo, hi = np.searchsorted(t, centres - window, "left"), np.searchsorted(t, centres + window, "right")
        return np.array([s[a:b].max() if b > a else -np.inf for a, b in zip(lo, hi)])

    return highest(t[starts]), highest(anchors)


def event_tables(found, score, window):
    rows = []
    groups = {"all farms": found, **{f"farm {f}": d for f, d in found.groupby("farm")}}
    for name, d in groups.items():
        ev, ctl = d[d["kind"] == "event"], d[d["kind"] == "control"]
        row = {"farms": name, "events": len(ev), "cows with an event": ev["cow_id"].nunique(), "control windows": len(ctl)}
        for level, t in thresholds_for(score).items():
            row[f"recall, {level}+"] = (ev["highest"] >= t - 10 ** -DECIMALS).mean() if len(ev) else np.nan
            row[f"alert rate without an event, {level}+"] = (ctl["highest"] >= t - 10 ** -DECIMALS).mean() if len(ctl) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).assign(**{"window, hours either side": window})


# ---------------------------------------------------------------- reading

def analyse(path, score="S", chunksize=1_000_000, window=24, verbose=True):
    counts, found, carry, done, rows, dropped = None, [], None, set(), 0, 0

    def finish(cows):
        for cow_id, cow in cows.groupby("cow_id", sort=False):
            if cow_id in done:
                raise ValueError(f"records are not sorted by cow: {cow_id} appears again after other cows")
            if not cow["ts"].is_monotonic_increasing:
                raise ValueError(f"records are not sorted by time within cow {cow_id}")
            done.add(cow_id)
            events, controls = cow_windows(cow, score, window)
            farm = cow["farm"].iloc[0]
            found.append(pd.DataFrame({"cow_id": cow_id, "farm": farm, "kind": ["event"] * len(events) + ["control"] * len(controls),
                                       "highest": np.concatenate([events, controls])}))

    with open_records(path) as f:
        for chunk in pd.read_csv(f, usecols=["ts", "cow_id", "farm", score, "record"], parse_dates=["ts"], chunksize=chunksize):
            rows += len(chunk)
            ok = chunk[score].notna() & chunk["record"].notna()
            dropped += int((~ok).sum())
            counts = add_counts(counts, chunk[ok], score)
            chunk = chunk if carry is None else pd.concat([carry, chunk], ignore_index=True)
            last = chunk["cow_id"].iloc[-1]              # this cow may go on in the next chunk
            carry = chunk[chunk["cow_id"] == last]
            finish(chunk[chunk["cow_id"] != last])
            if verbose:
                print(f"  {rows:,} rows read, {len(done)} cows done", flush=True)
    if carry is not None:
        finish(carry)
    if counts is None:
        raise ValueError(f"{path} has no rows")
    snapshots, pr = snapshot_tables(counts, score)
    events = event_tables(pd.concat(found, ignore_index=True), score, window)
    return snapshots.assign(score=score, **{"rows without score or record": dropped}), pr, events


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", nargs="?", default=DEFAULT_RECORDS, help="records.csv, or a zip that contains it")
    parser.add_argument("--score", default="S", help="score column: S (default), S_graded, or level")
    parser.add_argument("--chunksize", type=int, default=1_000_000, help="rows per chunk")
    parser.add_argument("--window", type=float, default=24, help="hours either side of an event's start")
    parser.add_argument("--out", default=HERE / "results", help="folder for the csv files")
    parser.add_argument("--tag", default="", help="added to the file names, e.g. _6h")
    args = parser.parse_args(argv)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    if not Path(args.records).exists():
        parser.error(f"{args.records} not found: build it with Episodes_perperaion/prepare_episodes.py")

    print(f"reading {args.records} in chunks of {args.chunksize:,} rows")
    snapshots, pr, events = analyse(args.records, args.score, args.chunksize, args.window)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    snapshots.to_csv(out / f"severity_detection{args.tag}.csv", index=False, float_format="%.5f")
    pr.to_csv(out / f"severity_pr_curve{args.tag}.csv", index=False, float_format="%.5f")
    events.to_csv(out / f"severity_events{args.tag}.csv", index=False, float_format="%.5f")
    print(f"\nsnapshot level\n{snapshots.round(4).T.to_string()}")
    print(f"\nevent level\n{events.round(4).T.to_string()}")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
