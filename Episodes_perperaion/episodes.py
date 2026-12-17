"""Section 6 of the notebook: case age, logged action, episodes and (s, a) tuples.

Every episode uses 4 states and 4 actions:

| State | Level  | Action | Meaning             |
|-------|--------|--------|---------------------|
| S1    | Urgent | A1     | call vet now        |
| S2    | High   | A2     | check again in 6 h  |
| S3    | Medium | A3     | check again in 12 h |
| S4    | Low    | A4     | check again in 24 h |

Normal is not one of the 4 states and gets no action, but Normal hours inside an episode are kept as tuples.

Episode rules (6.2). Each tuple is one hourly snapshot; the rows are sorted by cow_id, then ts:
- Start: the cow's first snapshot above Normal (S1 to S4), or the first one after the previous episode ended. An
  episode that starts on the cow's very first snapshot is marked ``left_censored``.
- End, only these two rules:
  1. ``recovered_6_normal`` (terminal): ``NORMAL_STREAK`` = 6 Normal snapshots in a row. The episode ends at the 6th
     one and keeps all 6 as its last tuples. Fewer Normal snapshots in a row do not end the episode.
  2. ``cow_changed`` (truncated): the cow's rows run out, i.e. the next row belongs to another cow (or there is none).
- There is no horizon and no split at data gaps: the next tuple is the cow's next row.
- The last tuple of every episode has action None.
"""
import matplotlib

matplotlib.use("Agg")  # scripts save the figure to a file instead of showing it
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (A1, ACTION_LABELS, CHECK_OF_LEVEL, DECISION_FARMS, LEVELS, NORMAL, NORMAL_STREAK, STATE_OF_LEVEL,
                    STEP_HOURS, TREAT_WINDOW_HOURS)

RECOVERED = f"recovered_{NORMAL_STREAK}_normal"
COW_CHANGED = "cow_changed"


# ---------------------------------------------------------------- 6.1 repo columns and the logged action

def record_after(df, hours):
    ahead = df[["cow_id", "ts", "record"]].copy()
    ahead["ts"] = ahead["ts"] - pd.Timedelta(hours=hours)
    return df[["cow_id", "ts"]].merge(ahead, on=["cow_id", "ts"], how="left")["record"].to_numpy()


def build_decision(records):
    decision = records[records["farm"].isin(DECISION_FARMS)].sort_values(["cow_id", "ts"]).reset_index(drop=True)
    groups = decision.groupby("cow_id")

    last_normal = decision["ts"].where(decision["level"] == NORMAL).groupby(decision["cow_id"]).ffill()
    decision["age"] = (decision["ts"] - last_normal.fillna(groups["ts"].transform("first"))).dt.total_seconds() / 3600
    decision["next_level"] = groups["level"].shift(-1)
    decision["next_record"] = groups["record"].shift(-1)
    decision["gap"] = groups["ts"].shift(-1) - decision["ts"]

    decision["treated_24h"] = (record_after(decision, TREAT_WINDOW_HOURS) > 0).astype(float)
    decision.loc[np.isnan(record_after(decision, TREAT_WINDOW_HOURS)), "treated_24h"] = np.nan
    decision["state"] = decision["level"].map(STATE_OF_LEVEL)
    decision["logged_action"] = np.where(decision["treated_24h"] == 1, A1, decision["level"].map(CHECK_OF_LEVEL))
    decision.loc[decision["treated_24h"].isna() | (decision["level"] == NORMAL), "logged_action"] = np.nan
    decision["logged_action_label"] = decision["logged_action"].map(ACTION_LABELS)

    shown = decision[decision["level"] > NORMAL]
    print(pd.crosstab(shown["state"], shown["logged_action_label"].fillna("unknown")))
    print(shown[["cow_id", "ts", "state", "age", "treated_24h", "logged_action_label"]].head())
    return decision


# ---------------------------------------------------------------- 6.2 cutting the snapshots into episodes

def segment_cases(df):
    """Adds case_id and step to each snapshot; returns (snapshots, one row per case)."""
    df = df.sort_values(["cow_id", "ts"], kind="stable").reset_index(drop=True)
    lv = df["level"].to_numpy()
    case_id = np.full(len(df), -1)
    step = np.full(len(df), -1)
    cases = []
    for cow, idx in df.groupby("cow_id", sort=False).indices.items():
        case, k, normals = None, 0, 0
        for i in idx:
            normal = lv[i] == NORMAL
            if case is None:
                if normal:
                    continue                      # Normal hours between episodes are not part of any episode
                case = {"case_id": len(cases), "cow_id": cow, "left_censored": bool(i == idx[0])}
                cases.append(case)
                k, normals = 0, 0
            else:
                k += 1
            case_id[i], step[i] = case["case_id"], k
            normals = normals + 1 if normal else 0
            if normals == NORMAL_STREAK:          # rule 1: the 6th Normal hour in a row ends the episode
                case.update(end_reason=RECOVERED, n_snapshots=k + 1)
                case = None
        if case is not None:                      # rule 2: the next row is another cow
            case.update(end_reason=COW_CHANGED, n_snapshots=k + 1)
    out = df.assign(case_id=case_id, step=step)
    return out, pd.DataFrame(cases, columns=["case_id", "cow_id", "left_censored", "end_reason", "n_snapshots"])


def episode_report(episodes, steps):
    """Short report: number of episodes, length in tuples (= hours), and count per end_reason."""
    n = episodes["n_snapshots"]
    print(f"episodes: {len(episodes):,}")
    print(f"length (tuples = hours): median {n.median():g}, p90 {n.quantile(0.9):g}, max {n.max():,}")
    print("end_reason:")
    for reason in [RECOVERED, COW_CHANGED]:
        print(f"  {reason:20s} {int((episodes['end_reason'] == reason).sum()):,}")
    jumps = steps.groupby("case_id")["ts"].diff().gt(pd.Timedelta(hours=STEP_HOURS))
    print(f"(no split at data gaps: {int(jumps.sum()):,} steps in "
          f"{steps.loc[jumps, 'case_id'].nunique():,} episodes follow a gap of more than {STEP_HOURS} h)")


def build_episodes(decision):
    """Returns (snapshots, steps, episodes)."""
    snapshots, cases = segment_cases(decision)
    steps = snapshots[snapshots["case_id"] >= 0].copy()

    last = steps.groupby("case_id")["step"].transform("max") == steps["step"]
    end_reason = steps["case_id"].map(cases.set_index("case_id")["end_reason"])
    steps["terminal"] = last & (end_reason == RECOVERED)
    steps["truncated"] = last & (end_reason == COW_CHANGED)
    steps["case_hours"] = steps["step"] * STEP_HOURS
    steps.loc[last, ["logged_action", "logged_action_label"]] = np.nan  # no decision at the last state of an episode
    steps["next_level_in_case"] = steps.groupby("case_id")["level"].shift(-1)
    # a sick hour (not the last tuple) whose logged action is unknown; Normal hours never get an action
    unknown = (steps["logged_action"].isna() & (steps["level"] > NORMAL) & ~last).groupby(steps["case_id"]).sum()

    summary = steps.groupby("case_id").agg(
        farm=("farm", "first"), start_ts=("ts", "first"), end_ts=("ts", "last"),
        start_level=("level", "first"), max_level=("level", "max"), mean_S=("S", "mean"),
        vet_steps=("logged_action", lambda a: int((a == A1).sum())),
        levels=("level", lambda s: " ".join(map(str, s))),
        states=("state", lambda s: " ".join(s)))
    summary.insert(summary.columns.get_loc("levels"), "unknown_action_steps", unknown.astype(int))
    episodes = cases.set_index("case_id").join(summary).reset_index()
    episodes["n_decisions"] = episodes["n_snapshots"] - 1
    episodes["days"] = episodes["n_decisions"] * STEP_HOURS / 24

    print(f"{len(episodes):,} episodes from {episodes['cow_id'].nunique()} cows, {len(steps):,} snapshots in episodes")
    print(pd.crosstab(episodes["farm"], episodes["end_reason"], margins=True))
    return snapshots, steps, episodes


# ---------------------------------------------------------------- 6.3 what the episodes look like

def plot_episodes(episodes, out_png):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
    hours = episodes["n_decisions"] * STEP_HOURS
    hours.plot.hist(bins=np.arange(0, hours.max() + 24, 24), ax=axes[0], color="#264653")
    axes[0].set_xlabel("episode length (hours)")
    axes[0].set_yscale("log")
    episodes["max_level"].map(dict(enumerate(LEVELS))).value_counts().reindex(LEVELS[1:]).plot.bar(ax=axes[1], color="#2a9d8f")
    axes[1].set_xlabel("worst level reached")
    episodes["start_level"].map(dict(enumerate(LEVELS))).value_counts().reindex(LEVELS[1:]).plot.bar(ax=axes[2], color="#e9c46a")
    axes[2].set_xlabel("level at episode start")
    for ax in axes:
        ax.set_ylabel("episodes")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    print("figure saved to", out_png)

    print("Episodes with at least one logged vet action:", int((episodes["vet_steps"] > 0).sum()),
          "of", len(episodes))
    print(episodes.sort_values("n_decisions", ascending=False).head(5)[
        ["case_id", "cow_id", "farm", "n_decisions", "end_reason", "left_censored", "vet_steps", "levels"]])


# ---------------------------------------------------------------- 6.4 episodes as [(s, a), ..., (s_T, None)]

def all_episode_tuples(steps):
    """One pass over the steps table: {case_id: [(state, logged action or None), ...]}."""
    out = {}
    for case, d in steps.groupby("case_id", sort=False):
        acts = [None if pd.isna(a) else a for a in d["logged_action_label"]]
        out[int(case)] = list(zip(d["state"].tolist(), acts))
    return out


def show_example(episodes, tuples):
    example = episodes.loc[episodes["n_decisions"].between(4, 12), "case_id"]
    example = int(example.iloc[0]) if len(example) else int(episodes["case_id"].iloc[0])
    print(f"case {example}:", tuples[int(example)])
