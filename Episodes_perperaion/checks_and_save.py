"""Section 8 of the notebook: checks, save and zip.

The first check rebuilds the natural-course table P(s' | s, age) from ``decision`` with the repo's own function, now
per hourly step. The comparison with the repo's saved ``P.npy`` only applies at STEP_HOURS = 6.
"""
import io
import json
import shutil
import zipfile

import numpy as np
import pandas as pd

from config import (ACTION_LABELS, ACTION_NAMES, AGE_EDGES, CHECK_OF_LEVEL, DECISION_FARMS, FLAG_RULES, INPUT_ROOT, LAMBDA, LEVELS, NORMAL, NORMAL_STREAK, SEED, SPLIT_SEED, STATE_NAMES, STATE_OF_LEVEL,
                    STEP_HOURS, TAU, TREAT_WINDOW_HOURS, USE_MM_EXTRAS, Z_FLOOR, Z_MAX)


def age_bucket(age):
    return np.digitize(age, AGE_EDGES)


def transition_function(df):
    df = df[
        (df["gap"] == pd.Timedelta(hours=STEP_HOURS)) &
        (df["level"] > NORMAL) &
        (df["record"] == 0) &
        (df["next_record"] == 0)
    ].dropna(subset=["next_level", "age"])
    counts = np.zeros((5, 3, 5))
    np.add.at(counts, (df["level"].to_numpy(int), age_bucket(df["age"]), df["next_level"].to_numpy(int)), 1)
    pooled = counts.sum(axis=1, keepdims=True)
    pooled = pooled / pooled.sum(axis=2, keepdims=True).clip(1)
    counts += 20 * pooled
    for level in range(5):
        for age in range(3):
            if counts[level, age].sum() == 0:
                counts[level, age, level] = 1
    counts[NORMAL] = [1, 0, 0, 0, 0]
    return counts / counts.sum(axis=2, keepdims=True)


def run_checks(decision, steps, train_cows, input_root=INPUT_ROOT):
    P = transition_function(decision[decision["cow_id"].isin(train_cows)])

    saved = next(iter(input_root.rglob("farmpulse_simulator.zip")), None) if input_root.exists() else None
    if STEP_HOURS != 6:
        print(f"P is now per {STEP_HOURS}-hour step, so it is not compared with the repo's 6-hour P.npy")
    elif saved is not None:
        with zipfile.ZipFile(saved) as z:
            P_saved = np.load(io.BytesIO(z.read("P.npy")))
        print("largest difference from the saved PPO P.npy:", float(np.abs(P - P_saved).max()))
    else:
        print("no farmpulse_simulator.zip in the input folder; skipping the comparison with the saved P")

    check_episodes(decision, steps)
    print("all episode checks passed")
    return P


def check_episodes(decision, steps):
    """The episode rules: start above Normal, end only at NORMAL_STREAK Normal hours in a row or at the cow's last row."""
    steps = steps.sort_values(["case_id", "step"])
    assert steps.groupby("cow_id")["ts"].is_monotonic_increasing.all(), "steps are not in time order per cow"
    assert steps.groupby("case_id")["level"].first().gt(NORMAL).all(), "an episode starts Normal"

    # the run of Normal hours reaches NORMAL_STREAK exactly at the last tuple of a terminal episode, never elsewhere
    normal = steps["level"].eq(NORMAL)
    run = (~normal).groupby(steps["case_id"]).cumsum()
    streak = normal.astype(int).groupby([steps["case_id"], run]).cumsum()
    assert (streak.eq(NORMAL_STREAK) == steps["terminal"]).all(), "an episode does not end at the 6th Normal hour"

    last = steps.groupby("case_id").tail(1)
    assert (last["terminal"] ^ last["truncated"]).all(), "an episode has no single end reason"
    cow_end = decision.groupby("cow_id")["ts"].max()
    assert last.loc[last["truncated"], "ts"].eq(last.loc[last["truncated"], "cow_id"].map(cow_end)).all(), \
        "a cow_changed episode does not end at the cow's last row"
    assert last.groupby("cow_id")["truncated"].sum().le(1).all(), "a cow has more than one cow_changed episode"
    assert last["logged_action"].isna().all(), "the last tuple of an episode has an action"
    assert (decision["level"] > NORMAL).sum() == (steps["level"] > NORMAL).sum(), "a sick hour is outside every episode"


def save_outputs(out_dir, records, snapshots, steps, episodes, split, tuples, use_mmcows):
    out_dir.mkdir(parents=True, exist_ok=True)

    records.to_csv(out_dir / "records.csv", index=False)
    snapshots.assign(gap_hours=snapshots["gap"].dt.total_seconds() / 3600).drop(columns="gap").to_csv(
        out_dir / "decision.csv", index=False)
    steps.to_csv(out_dir / "steps.csv", index=False)
    episodes.to_csv(out_dir / "episodes.csv", index=False)
    split.to_csv(out_dir / "split.csv", index=False)
    with open(out_dir / "episodes_tuples.json", "w") as f:
        json.dump({str(c): t for c, t in tuples.items()}, f)

    config = {
        "STEP_HOURS": STEP_HOURS, "TAU": TAU, "Z_MAX": Z_MAX, "LAMBDA": LAMBDA, "FLAG_RULES": FLAG_RULES,
        "Z_FLOOR": Z_FLOOR, "LEVELS": LEVELS, "AGE_EDGES": AGE_EDGES,
        "NORMAL_STREAK": NORMAL_STREAK, "TREAT_WINDOW_HOURS": TREAT_WINDOW_HOURS, "DECISION_FARMS": DECISION_FARMS,
        "STATES": STATE_NAMES, "ACTIONS": ACTION_NAMES, "STATE_OF_LEVEL": {int(k): v for k, v in STATE_OF_LEVEL.items()},
        "LOGGED_CHECK_OF_LEVEL": {int(k): ACTION_LABELS[v] for k, v in CHECK_OF_LEVEL.items()},
        "USE_MMCOWS": use_mmcows, "USE_MM_EXTRAS": USE_MM_EXTRAS, "SEED": SEED,
        "SPLIT_SEED": SPLIT_SEED, "n_cows": int(split.shape[0]), "n_episodes": int(len(episodes)),
        "n_steps": int(len(steps)), "created": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)

    for p in sorted(out_dir.iterdir()):
        print(f"{p.name:24s} {p.stat().st_size / 2**20:7.2f} MB")


def zip_outputs(out_dir):
    zip_path = shutil.make_archive(str(out_dir.parent / "farmpulse_episodes"), "zip", root_dir=out_dir)
    print(f"zipped {len(list(out_dir.iterdir()))} files -> {zip_path} "
          f"({(out_dir.parent / 'farmpulse_episodes.zip').stat().st_size / 2**20:.2f} MB)")
    return zip_path
