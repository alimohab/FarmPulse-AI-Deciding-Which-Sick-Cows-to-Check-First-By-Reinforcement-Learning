"""Section 6 of the notebook: case age, logged action, episodes and (s, a) tuples.

Every episode uses 4 states and 4 actions:

| State | Level  | Action | Meaning             |
|-------|--------|--------|---------------------|
| S1    | Urgent | A1     | call vet now        |
| S2    | High   | A2     | check again in 6 h  |
| S3    | Medium | A3     | check again in 12 h |
| S4    | Low    | A4     | check again in 24 h |

Normal is not one of the 4 states: it ends the episode and gets no action.

Episode rules (6.2):
- Start: the first snapshot above Normal after a Normal one. If a stretch of data starts with the cow already sick,
  the episode is kept and marked ``left_censored``.
- Recovered (terminal): ``NORMAL_STREAK`` Normal snapshots in a row. That last Normal snapshot is the terminal state.
- Horizon (truncated): after ``HORIZON`` = 336 hourly steps (14 days). The cow must return to Normal before a new
  case can start.
- Data gap / end of data (truncated): the next hourly snapshot is missing, or the cow's records end.
"""
import matplotlib

matplotlib.use("Agg")  # scripts save the figure to a file instead of showing it
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (A1, ACTION_LABELS, CHECK_OF_LEVEL, DECISION_FARMS, HORIZON, HYSTERESIS_REPORT, LEVELS, NORMAL,
                    NORMAL_STREAK, STATE_OF_LEVEL, STEP_HOURS, TREAT_WINDOW_HOURS)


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

def segment_cases(df, normal_streak=NORMAL_STREAK, horizon=HORIZON):
    """Adds case_id and step to each snapshot; returns (snapshots, one row per case)."""
    df = df.sort_values(["cow_id", "ts"]).reset_index(drop=True)
    case_id = np.full(len(df), -1)
    step = np.full(len(df), -1)
    cases = []
    next_id = 0
    for cow, idx in df.groupby("cow_id", sort=False).indices.items():
        ts = df["ts"].to_numpy()[idx]
        lv = df["level"].to_numpy()[idx]
        new_run = np.r_[True, np.diff(ts) != np.timedelta64(STEP_HOURS, "h")]
        cur, k, normals, seen_normal, blocked = None, 0, 0, False, False

        def close(reason):
            cases[-1].update(end_reason=reason, n_snapshots=k + 1)

        for j, i in enumerate(idx):
            if new_run[j]:
                if cur is not None:
                    close("data_gap")
                cur, seen_normal, blocked = None, False, False
            if cur is None:
                if lv[j] == NORMAL:
                    seen_normal, blocked = True, False
                    continue
                if blocked:
                    continue
                cur, k, normals = next_id, 0, 0
                next_id += 1
                cases.append({"case_id": cur, "cow_id": cow, "left_censored": not seen_normal})
            else:
                k += 1
            case_id[i], step[i] = cur, k
            normals = normals + 1 if lv[j] == NORMAL else 0
            if k > 0 and normals >= normal_streak:
                close("recovered")
                cur, seen_normal = None, True
            elif k >= horizon:
                close("horizon")
                cur, blocked = None, True
        if cur is not None:
            close("end_of_data")
    out = df.assign(case_id=case_id, step=step)
    return out, pd.DataFrame(cases)


def hysteresis_report(df, streaks=HYSTERESIS_REPORT):
    rows = {}
    for s in streaks:
        _, c = segment_cases(df, normal_streak=s)
        rows[f"NORMAL_STREAK = {s}"] = {
            "cases": len(c),
            "median snapshots": c["n_snapshots"].median(),
            "share 2 snapshots or fewer": (c["n_snapshots"] <= 2).mean(),
            "share recovered": (c["end_reason"] == "recovered").mean(),
            "share horizon": (c["end_reason"] == "horizon").mean(),
            "share data gap / end": c["end_reason"].isin(["data_gap", "end_of_data"]).mean(),
        }
    return pd.DataFrame(rows).T.round(3)


def build_episodes(decision):
    """Returns (snapshots, steps, episodes)."""
    snapshots, cases = segment_cases(decision)
    steps = snapshots[snapshots["case_id"] >= 0].copy()

    last = steps.groupby("case_id")["step"].transform("max") == steps["step"]
    end_reason = steps["case_id"].map(cases.set_index("case_id")["end_reason"])
    steps["terminal"] = last & (end_reason == "recovered")
    steps["truncated"] = last & (end_reason != "recovered")
    steps["case_hours"] = steps["step"] * STEP_HOURS
    steps.loc[last, ["logged_action", "logged_action_label"]] = np.nan  # no decision at the last state of an episode
    steps["next_level_in_case"] = steps.groupby("case_id")["level"].shift(-1)

    summary = steps.groupby("case_id").agg(
        farm=("farm", "first"), start_ts=("ts", "first"), end_ts=("ts", "last"),
        start_level=("level", "first"), max_level=("level", "max"), mean_S=("S", "mean"),
        vet_steps=("logged_action", lambda a: int((a == A1).sum())),
        unknown_action_steps=("logged_action", lambda a: int(a.isna().sum()) - 1),
        levels=("level", lambda s: " ".join(map(str, s))),
        states=("state", lambda s: " ".join(s)))
    episodes = cases.set_index("case_id").join(summary).reset_index()
    episodes["n_decisions"] = episodes["n_snapshots"] - 1
    episodes["days"] = episodes["n_decisions"] * STEP_HOURS / 24

    print(f"{len(episodes):,} episodes from {episodes['cow_id'].nunique()} cows, {len(steps):,} snapshots in episodes")
    print(pd.crosstab(episodes["farm"], episodes["end_reason"], margins=True))
    return snapshots, steps, episodes


# ---------------------------------------------------------------- 6.3 what the episodes look like

def plot_episodes(episodes, out_png):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
    (episodes["n_decisions"] * STEP_HOURS).clip(upper=HORIZON * STEP_HOURS).plot.hist(
        bins=np.arange(0, HORIZON * STEP_HOURS + 12, 12), ax=axes[0], color="#264653")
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
