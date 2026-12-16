"""Visual insights for the episode outputs in outputs/episodes.

Reads what prepare_episodes.py wrote (episodes.csv, episodes_tuples.json, steps.csv, decision.csv, records.csv,
split.csv, config.json) and writes to outputs/insights:

    dashboard.html             a small interactive dashboard (one file, works offline): headline numbers, episode
                               length, episodes per cow, states, actions, transitions, behaviour and a cow explorer,
                               all filtered by farm, split and cow
    cow_episode_map.csv        one row per cow: its episodes (case ids), counts, lengths, hours
    episode_length_stats.csv   length statistics per group
    summary.md                 the headline numbers

With --figures it also writes static PNG figures and report.html, which shows them on one page:

    01_overview.png            headline numbers: cows, episodes, hours, average episode length
    02_cow_to_episodes.png     how every cow maps to episodes (count, length, share of its hours that are in episodes)
    03_cow_timeline.png        cow x day heat map of hours spent inside an episode
    04_example_cow.png         one cow, hour by hour: level and where each episode starts and ends
    05_episode_length.png      episode length in hours (each tuple is one hour), overall and by end reason/farm/split
    06_episode_attributes.png  start/max level, mean S, vet steps, sick hours, start hour and month
    07_states_actions.png      state and action counts from the tuples, state x action, transitions, state mix by hour
    08_behaviour.png           walking / eating / lying / drinking / S_graded per state, and gaps between tuples
    09_split.png               cows, episodes and hours per split
    10_all_farms.png           records.csv: hours, cows and level mix per farm (why only farms 4 and 5 make episodes)

Run from this folder:
    python visualize_episodes.py
    python visualize_episodes.py --episodes outputs/episodes --out outputs/insights
    python visualize_episodes.py --figures       # also the static PNG figures and report.html
    python visualize_episodes.py --skip-big      # skip decision.csv and records.csv (about 600 MB each)
"""
import argparse
import base64
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import StrMethodFormatter

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- colours and style

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NORMAL_C = "#bdbdbd"
SEV = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]           # Low, Medium, High, Urgent: one blue, light -> dark
LEVEL_NAMES = ["Normal", "Low", "Medium", "High", "Urgent"]
LEVEL_COLORS = [NORMAL_C] + SEV
STATE_ORDER = ["Normal", "S4", "S3", "S2", "S1"]               # same order as levels 0..4
STATE_LABEL = {"Normal": "Normal", "S4": "S4 Low", "S3": "S3 Medium", "S2": "S2 High", "S1": "S1 Urgent"}
STATE_COLOR = dict(zip(STATE_ORDER, LEVEL_COLORS))
ACTION_ORDER = ["A1", "A2", "A3", "A4", "none"]
ACTION_LABEL = {"A1": "A1 call vet now", "A2": "A2 check in 6 h", "A3": "A3 check in 12 h",
                "A4": "A4 check in 24 h", "none": "no action (null)"}
ACTION_COLOR = {"A1": CAT[0], "A2": CAT[1], "A3": CAT[2], "A4": CAT[3], "none": NORMAL_C}
FARM_COLOR = {4: CAT[0], 5: CAT[1], 1: CAT[2], 2: CAT[3], 3: CAT[4]}   # the two episode farms keep slots 1 and 2
SPLIT_ORDER = ["train", "val", "test"]
SPLIT_COLOR = dict(zip(SPLIT_ORDER, CAT[:3]))
SEQ = ListedColormap(["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
                      "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 8,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 8,
    "patch.edgecolor": SURFACE, "patch.linewidth": 0.8,
})


def save(fig, out, name, title=None):
    for ax in fig.axes:
        if ax.get_yscale() == "linear" and ax.get_ylim()[1] >= 1000 and not ax.images:
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    path = out / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path.name}")
    return path


def bar_labels(ax, bars, values, fmt="{:,}", inside=False):
    for b, v in zip(bars, values):
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, color=INK)


def count_bars(ax, labels, values, colors, title, ylabel="count", log=False):
    bars = ax.bar(range(len(values)), values, color=colors, width=0.75)
    ax.set_xticks(range(len(values)), labels)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    bar_labels(ax, bars, values)
    ax.margins(y=0.15)


# ---------------------------------------------------------------- loading

def load(ep_dir, skip_big, need_records=False):
    print(f"reading {ep_dir}")
    config = json.load(open(ep_dir / "config.json"))
    episodes = pd.read_csv(ep_dir / "episodes.csv", parse_dates=["start_ts", "end_ts"])
    split = pd.read_csv(ep_dir / "split.csv")
    with open(ep_dir / "episodes_tuples.json") as f:
        tuples = {int(k): v for k, v in json.load(f).items()}
    print(f"  episodes.csv {len(episodes):,} rows, episodes_tuples.json {len(tuples):,} episodes")

    steps = pd.read_csv(ep_dir / "steps.csv", parse_dates=["ts"], usecols=[
        "ts", "cow_id", "farm", "case_id", "step", "level", "state", "logged_action", "S",
        "S_graded", "walking", "eating", "lying", "drinking", "terminal", "truncated"])
    print(f"  steps.csv {len(steps):,} rows")

    decision = records = None
    if not skip_big:
        decision = pd.read_csv(ep_dir / "decision.csv", parse_dates=["ts"],
                               usecols=["ts", "cow_id", "farm", "level", "case_id"])
        print(f"  decision.csv {len(decision):,} rows")
        if need_records:
            records = pd.read_csv(ep_dir / "records.csv", usecols=["farm", "cow_id", "level"])
            print(f"  records.csv {len(records):,} rows")
    return config, episodes, split, tuples, steps, decision, records


# ---------------------------------------------------------------- tables

def cow_map(episodes, split, decision):
    g = episodes.sort_values("case_id").groupby("cow_id")
    m = g.agg(farm=("farm", "first"), n_episodes=("case_id", "size"), episode_hours=("n_snapshots", "sum"),
              mean_len_h=("n_snapshots", "mean"), median_len_h=("n_snapshots", "median"),
              max_len_h=("n_snapshots", "max"), vet_steps=("vet_steps", "sum"),
              first_episode=("start_ts", "min"), last_episode=("end_ts", "max"),
              case_ids=("case_id", lambda s: " ".join(map(str, s))))
    m = split.set_index("cow_id")[["split_repo", "split_strat"]].join(m, how="outer")
    m["farm"] = m["farm"].fillna(m.index.to_series().str.split("_").str[0].astype(int))
    if decision is not None:
        m["observed_hours"] = decision.groupby("cow_id").size()
        m["pct_hours_in_episodes"] = 100 * m["episode_hours"] / m["observed_hours"]
        m["sick_hours"] = decision[decision["level"] > 0].groupby("cow_id").size()
    m["n_episodes"] = m["n_episodes"].fillna(0).astype(int)
    m = m.sort_values("n_episodes", ascending=False)
    m.index.name = "cow_id"
    return m


def length_stats(episodes):
    rows = []
    groups = [("all", episodes)] + [(f"{c}={v}", d) for c in ["end_reason", "farm", "split_repo", "split_strat",
                                                              "start_level", "max_level"]
                                    for v, d in episodes.groupby(c)]
    for name, d in groups:
        n = d["n_snapshots"]
        rows.append({"group": name, "episodes": len(d), "hours_total": int(n.sum()), "mean_h": n.mean(),
                     "std_h": n.std(), "min_h": n.min(), "p25_h": n.quantile(.25), "median_h": n.median(),
                     "p75_h": n.quantile(.75), "p90_h": n.quantile(.9), "p99_h": n.quantile(.99), "max_h": n.max(),
                     "mean_days": n.mean() / 24})
    return pd.DataFrame(rows)


def tuple_counts(tuples):
    states, actions, pairs, trans = Counter(), Counter(), Counter(), Counter()
    for t in tuples.values():
        for i, (s, a) in enumerate(t):
            a = a or "none"
            states[s] += 1
            actions[a] += 1
            pairs[(s, a)] += 1
            if i + 1 < len(t):
                trans[(s, t[i + 1][0])] += 1
    return states, actions, pairs, trans


# ---------------------------------------------------------------- figures

def fig_overview(out, k):
    tiles = [
        ("cows", f"{k['n_cows']:,}", f"{k['n_cows_farm4']} farm 4 · {k['n_cows_farm5']} farm 5"),
        ("episodes", f"{k['n_episodes']:,}", f"{k['eps_per_cow_mean']:.0f} per cow on average (median {k['eps_per_cow_median']:.0f})"),
        ("tuples = hours", f"{k['n_tuples']:,}", f"{k['n_tuples'] / 24:,.0f} cow-days inside episodes"),
        ("average episode", f"{k['mean_len']:.1f} h", f"= {k['mean_len'] / 24:.2f} days · std {k['std_len']:.1f} h"),
        ("median episode", f"{k['median_len']:.0f} h", f"p25 {k['p25_len']:.0f} h · p75 {k['p75_len']:.0f} h"),
        ("p90 / longest", f"{k['p90_len']:.0f} / {k['max_len']} h", f"p99 {k['p99_len']:.0f} h · shortest {k['min_len']} h"),
        ("ended by recovery", f"{k['pct_recovered']:.1f}%", f"6 Normal hours in a row · {k['n_cow_changed']} ended at cow's last row"),
        ("sick hours in episodes", f"{k['pct_sick_tuples']:.1f}%", "of tuples are S1–S4; the rest are Normal"),
    ]
    fig = plt.figure(figsize=(13, 4.4))
    for i, (label, value, sub) in enumerate(tiles):
        r, c = divmod(i, 4)
        x, y = 0.01 + c * 0.25, 0.52 - r * 0.47
        fig.patches.append(plt.Rectangle((x, y), 0.235, 0.40, transform=fig.transFigure, facecolor="#f9f9f9",
                                         edgecolor="#e7e7e7", linewidth=0.8))
        fig.text(x + 0.012, y + 0.31, label.upper(), fontsize=8.5, color=INK2, fontweight="bold")
        fig.text(x + 0.012, y + 0.14, value, fontsize=24, color=INK)
        fig.text(x + 0.012, y + 0.05, sub, fontsize=8, color=INK2)
    return save(fig, out, "01_overview.png", "FarmPulse episodes: the headline numbers")


def fig_cow_map(out, m, k):
    have = m[m["n_episodes"] > 0]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), gridspec_kw={"height_ratios": [1.1, 1]})

    ax = axes[0, 0]
    order = have.sort_values("n_episodes", ascending=False)
    colors = [FARM_COLOR[int(f)] for f in order["farm"]]
    ax.bar(range(len(order)), order["n_episodes"], color=colors, width=1.0, linewidth=0)
    ax.axhline(k["eps_per_cow_mean"], color=INK2, lw=1, ls="--")
    ax.annotate(f"mean {k['eps_per_cow_mean']:.0f}", (len(order) * 0.98, k["eps_per_cow_mean"]), xytext=(0, 4),
                textcoords="offset points", ha="right", fontsize=8, color=INK2)
    ax.set_title(f"Episodes per cow, every one of the {len(order)} cows (sorted)\n"
                 f"most: {order.index[0]} ({order['n_episodes'].iloc[0]}), fewest: {order.index[-1]} "
                 f"({order['n_episodes'].iloc[-1]})")
    ax.set_xlabel("cows, sorted by number of episodes")
    ax.set_ylabel("episodes")
    ax.set_xlim(-1, len(order))
    ax.legend(handles=[Patch(color=FARM_COLOR[4], label="farm 4 (INRAE)"),
                       Patch(color=FARM_COLOR[5], label="farm 5 (MmCows)")], loc="upper right")

    ax = axes[0, 1]
    ax.hist(have["n_episodes"], bins=np.arange(0, have["n_episodes"].max() + 11, 10), color=CAT[0])
    ax.set_title("How many cows have how many episodes")
    ax.set_xlabel("episodes per cow")
    ax.set_ylabel("cows")

    ax = axes[1, 0]
    for farm, c in [(4, CAT[0]), (5, CAT[1])]:
        d = have[have["farm"] == farm]
        ax.scatter(d["n_episodes"], d["mean_len_h"], s=22, color=c, edgecolor=SURFACE, linewidth=0.8,
                   label=f"farm {farm}", alpha=0.9)
    ax.set_title("Per cow: more episodes vs. average episode length")
    ax.set_xlabel("episodes for the cow")
    ax.set_ylabel("average episode length (hours)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.legend()

    ax = axes[1, 1]
    if "pct_hours_in_episodes" in have:
        for farm, c in [(4, CAT[0]), (5, CAT[1])]:
            d = have[have["farm"] == farm]
            ax.scatter(d["observed_hours"] / 24, d["pct_hours_in_episodes"], s=22, color=c, edgecolor=SURFACE,
                       linewidth=0.8, label=f"farm {farm}", alpha=0.9)
        ax.set_title("Per cow: share of its observed hours spent inside an episode")
        ax.set_xlabel("days the cow was observed")
        ax.set_ylabel("% of hours inside episodes")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.legend()
    else:
        ax.hist(have["episode_hours"], bins=40, color=CAT[0])
        ax.set_title("Hours inside episodes per cow")
        ax.set_xlabel("hours")
        ax.set_ylabel("cows")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return save(fig, out, "02_cow_to_episodes.png", "How every cow maps to episodes")


def fig_timeline(out, steps, decision, m):
    farms = sorted(steps["farm"].unique())
    fig, axes = plt.subplots(1, len(farms), figsize=(15, 11), squeeze=False,
                             gridspec_kw={"width_ratios": [6 if f == 4 else 1.2 for f in farms]})
    for ax, farm in zip(axes[0], farms):
        s = steps[steps["farm"] == farm]
        day = s["ts"].dt.floor("D")
        grid = s.groupby(["cow_id", day]).size().unstack(fill_value=0)
        if decision is not None:
            d = decision[decision["farm"] == farm]
            observed = d.groupby(["cow_id", d["ts"].dt.floor("D")]).size().unstack()
            # steps are a subset of decision: days the cow was observed get 0..24, unobserved days stay NaN (grey)
            grid = grid.reindex_like(observed).fillna(0).where(observed.notna())
        days = pd.date_range(grid.columns.min(), grid.columns.max(), freq="D")
        grid = grid.reindex(columns=days)
        cows = [c for c in m.index if c in grid.index]                # most episodes on top
        grid = grid.reindex(cows)
        cmap = SEQ.copy()
        cmap.set_bad("#f3f3f3")
        im = ax.imshow(np.ma.masked_invalid(grid.to_numpy(float)), aspect="auto", cmap=cmap, vmin=0, vmax=24,
                       interpolation="nearest")
        ax.grid(False)
        step = max(1, len(days) // 12)
        ax.set_xticks(range(0, len(days), step), [d.strftime("%Y-%m-%d") for d in days[::step]], rotation=45,
                      ha="right", fontsize=7)
        ystep = max(1, len(cows) // 40)
        ax.set_yticks(range(0, len(cows), ystep), cows[::ystep], fontsize=6)
        ax.set_title(f"farm {farm}: {len(cows)} cows × {len(days)} days")
        ax.set_ylabel("cow (most episodes at the top)" if farm == farms[0] else "")
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02, pad=0.01)
    cb.set_label("hours of the day inside an episode (0–24); grey = cow not observed that day")
    cb.outline.set_visible(False)
    return save(fig, out, "03_cow_timeline.png", "Cow × day: when each cow is inside an episode")


def fig_example_cow(out, decision, steps, m, days=10):
    cow = m.index[0]
    src = decision if decision is not None else steps
    d = src[src["cow_id"] == cow].sort_values("ts")
    d = d[d["ts"] < d["ts"].iloc[0] + pd.Timedelta(days=days)]
    fig, ax = plt.subplots(figsize=(14, 4))
    cases = d.loc[d["case_id"] >= 0, "case_id"].unique()
    for i, c in enumerate(cases):
        e = d[d["case_id"] == c]
        ax.axvspan(e["ts"].iloc[0] - pd.Timedelta(minutes=30), e["ts"].iloc[-1] + pd.Timedelta(minutes=30),
                   color="#eef5fe" if i % 2 == 0 else "#dcebfd", lw=0)
        if len(cases) <= 40 or i % 2 == 0:
            ax.text(e["ts"].iloc[0], 4.45, str(c), fontsize=6.5, color=INK2, rotation=90, va="bottom")
    ax.step(d["ts"], d["level"], where="mid", color=INK2, lw=1)
    ax.scatter(d["ts"], d["level"], c=[LEVEL_COLORS[int(v)] for v in d["level"]], s=12, zorder=3, linewidth=0)
    ax.set_yticks(range(5), LEVEL_NAMES)
    ax.set_ylim(-0.4, 5.3)
    ax.set_title(f"cow {cow} (the cow with the most episodes, {m.loc[cow, 'n_episodes']}), first {days} days "
                 f"— shaded bands are episodes, the number is the case_id")
    ax.set_ylabel("level each hour")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return save(fig, out, "04_example_cow.png", "One cow hour by hour: where episodes start and end")


def fig_length(out, episodes, k):
    n = episodes["n_snapshots"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))

    ax = axes[0, 0]
    ax.hist(n, bins=np.arange(0.5, n.max() + 1.5, 1), color=CAT[0], linewidth=0)
    ax.set_xlim(0, n.quantile(0.995) + 5)
    top = ax.get_ylim()[1]
    for v, lab, y in [(k["median_len"], "median", 0.55), (k["mean_len"], "mean", 0.45), (k["p90_len"], "p90", 0.35)]:
        ax.axvline(v, color=INK, lw=1, ls="--")
        ax.annotate(f"{lab} {v:.1f} h", (v, top * y), xytext=(4, 0), textcoords="offset points", fontsize=8,
                    bbox={"boxstyle": "square,pad=0.15", "fc": SURFACE, "ec": "none"})
    ax.set_title("Episode length (1 tuple = 1 hour), up to p99.5")
    ax.set_xlabel("hours")
    ax.set_ylabel("episodes")

    ax = axes[0, 1]
    ax.hist(n, bins=np.arange(0.5, n.max() + 1.5, 1), color=CAT[0], linewidth=0)
    ax.set_yscale("log")
    ax.set_title("Same, log scale (the long tail)")
    ax.set_xlabel("hours")
    ax.set_ylabel("episodes (log)")

    ax = axes[0, 2]
    x = np.sort(n.to_numpy())
    ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=CAT[0])
    for q in [0.5, 0.9, 0.99]:
        v = np.quantile(x, q)
        ax.plot([v, v], [0, q], color=INK2, lw=0.8, ls=":")
        ax.annotate(f"{int(q * 100)}% ≤ {v:.0f} h", (v, q), xytext=(5, -10), textcoords="offset points", fontsize=8)
    ax.set_title("Cumulative share of episodes")
    ax.set_xlabel("hours")
    ax.set_ylabel("share of episodes ≤ x")
    ax.grid(axis="x", color=GRID, lw=0.6)

    def boxes(ax, col, order, labels, colors, title):
        data = [episodes.loc[episodes[col] == v, "n_snapshots"] for v in order]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.55,
                        medianprops={"color": INK, "lw": 1.5}, whiskerprops={"color": INK2},
                        capprops={"color": INK2})
        for b, c in zip(bp["boxes"], colors):
            b.set(facecolor=c, edgecolor=c)
        ax.set_xticks(range(1, len(order) + 1),
                      [f"{l}\nn={len(d):,}\nmean {d.mean():.1f} h" for l, d in zip(labels, data)])
        ax.set_title(title)
        ax.set_ylabel("hours")

    boxes(axes[1, 0], "end_reason", ["recovered_6_normal", "cow_changed"],
          ["recovered (6 Normal h)", "cow's last row"], CAT[:2], "Length by end reason")
    farms = sorted(episodes["farm"].unique())
    boxes(axes[1, 1], "farm", farms, [f"farm {f}" for f in farms], [FARM_COLOR[f] for f in farms], "Length by farm")
    boxes(axes[1, 2], "max_level", [1, 2, 3, 4], ["Low", "Medium", "High", "Urgent"], SEV,
          "Length by the worst level reached")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return save(fig, out, "05_episode_length.png", f"Episode length: average {k['mean_len']:.1f} hours "
                                                   f"({k['mean_len'] / 24:.2f} days), median {k['median_len']:.0f} h")


def fig_attributes(out, episodes, steps):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    vc = episodes["start_level"].value_counts().reindex([1, 2, 3, 4], fill_value=0)
    count_bars(axes[0, 0], LEVEL_NAMES[1:], vc.to_numpy(), SEV, "Level at the first hour")
    vc = episodes["max_level"].value_counts().reindex([1, 2, 3, 4], fill_value=0)
    count_bars(axes[0, 1], LEVEL_NAMES[1:], vc.to_numpy(), SEV, "Worst level reached")

    ax = axes[0, 2]
    ax.hist(episodes["mean_S"], bins=50, color=CAT[0], linewidth=0)
    ax.set_title("Mean S (sickness score) per episode")
    ax.set_xlabel("mean S")
    ax.set_ylabel("episodes")

    ax = axes[0, 3]
    vc = episodes["vet_steps"].value_counts().sort_index()
    ax.bar(vc.index, vc.to_numpy(), color=CAT[0], width=0.8)
    ax.set_yscale("log")
    ax.set_title(f"A1 'call vet' hours per episode\n{(episodes['vet_steps'] > 0).mean() * 100:.1f}% of episodes have one")
    ax.set_xlabel("A1 hours")
    ax.set_ylabel("episodes (log)")

    sick = steps[steps["level"] > 0].groupby("case_id").size().reindex(episodes["case_id"], fill_value=0)
    ax = axes[1, 0]
    ax.hist(sick, bins=np.arange(0.5, sick.max() + 1.5, 1), color=CAT[0], linewidth=0)
    ax.set_title(f"Sick (S1–S4) hours per episode\nmean {sick.mean():.1f}, median {sick.median():.0f}")
    ax.set_xlabel("sick hours")
    ax.set_ylabel("episodes")
    ax.set_xlim(0, np.quantile(sick, 0.995) + 2)

    ax = axes[1, 1]
    normal_share = 100 * (1 - sick.to_numpy() / episodes["n_snapshots"].to_numpy())
    ax.hist(normal_share, bins=40, color=CAT[0], linewidth=0)
    ax.set_title("% of an episode's hours that are Normal")
    ax.set_xlabel("% Normal tuples")
    ax.set_ylabel("episodes")

    ax = axes[1, 2]
    vc = episodes["start_ts"].dt.hour.value_counts().reindex(range(24), fill_value=0)
    ax.bar(vc.index, vc.to_numpy(), color=CAT[0], width=0.8)
    ax.set_title("Hour of day the episode starts")
    ax.set_xlabel("hour")
    ax.set_ylabel("episodes")
    ax.set_xticks(range(0, 24, 3))

    ax = axes[1, 3]
    month = episodes["start_ts"].dt.to_period("M")
    vc = month.value_counts().sort_index()
    farm_of = episodes.groupby(month)["farm"].first()
    ax.bar(range(len(vc)), vc.to_numpy(), color=[FARM_COLOR[int(farm_of[p])] for p in vc.index], width=0.8)
    step = max(1, len(vc) // 8)
    ax.set_xticks(range(0, len(vc), step), [str(p) for p in vc.index[::step]], rotation=45, ha="right")
    ax.set_title("Episodes starting per month")
    ax.set_ylabel("episodes")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return save(fig, out, "06_episode_attributes.png", "What the episodes look like")


def fig_states_actions(out, states, actions, pairs, trans, steps):
    fig = plt.figure(figsize=(16, 9.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.1])

    ax = fig.add_subplot(gs[0, 0])
    v = [states.get(s, 0) for s in STATE_ORDER]
    count_bars(ax, [STATE_LABEL[s].replace(" ", "\n") for s in STATE_ORDER], v,
               [STATE_COLOR[s] for s in STATE_ORDER], "States over all tuples (hours)", "tuples")

    ax = fig.add_subplot(gs[0, 1])
    v = [actions.get(a, 0) for a in ACTION_ORDER]
    count_bars(ax, [ACTION_LABEL[a].replace(" ", "\n", 1) for a in ACTION_ORDER], v,
               [ACTION_COLOR[a] for a in ACTION_ORDER], "Logged actions over all tuples", "tuples")

    ax = fig.add_subplot(gs[0, 2])
    mat = np.array([[pairs.get((s, a), 0) for a in ACTION_ORDER] for s in STATE_ORDER])
    cmap = SEQ.copy()
    cmap.set_bad(SURFACE)
    ax.imshow(np.ma.masked_equal(np.log1p(mat), 0), cmap=cmap, aspect="auto")
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat[i, j]:
                ax.text(j, i, f"{mat[i, j]:,}", ha="center", va="center", fontsize=7.5,
                        color=SURFACE if np.log1p(mat[i, j]) > 0.55 * np.log1p(mat.max()) else INK)
    ax.set_xticks(range(len(ACTION_ORDER)), ACTION_ORDER)
    ax.set_yticks(range(len(STATE_ORDER)), [STATE_LABEL[s] for s in STATE_ORDER])
    ax.set_title("State × action (tuple counts)")

    ax = fig.add_subplot(gs[1, 0])
    tm = np.array([[trans.get((a, b), 0) for b in STATE_ORDER] for a in STATE_ORDER], float)
    tp = tm / tm.sum(axis=1, keepdims=True).clip(1)
    ax.imshow(tp, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{tp[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color=SURFACE if tp[i, j] > 0.5 else INK)
    ax.set_xticks(range(5), [STATE_LABEL[s].replace(" ", "\n") for s in STATE_ORDER])
    ax.set_yticks(range(5), [STATE_LABEL[s] for s in STATE_ORDER])
    ax.set_xlabel("next hour's state")
    ax.set_title("Hour-to-hour transitions inside episodes\nP(next state | state), rows sum to 1")

    ax = fig.add_subplot(gs[1, 1:])
    H = 48
    s = steps[steps["step"] < H]
    mix = pd.crosstab(s["step"], s["state"]).reindex(columns=STATE_ORDER, fill_value=0)
    alive = mix.sum(axis=1)
    share = mix.div(alive, axis=0)
    ax.stackplot(share.index, share.T.to_numpy(), colors=[STATE_COLOR[c] for c in STATE_ORDER],
                 labels=[STATE_LABEL[c] for c in STATE_ORDER], edgecolor=SURFACE, linewidth=0.6)
    ax.set_xlim(0, H - 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("hour inside the episode (step)")
    ax.set_ylabel("share of episodes still running")
    ax.set_title("State mix by hour inside the episode (first 48 hours)")
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ticks = [0, 6, 12, 24, 36, 47]
    ax2.set_xticks(ticks, [f"{alive.get(t, 0):,} left" for t in ticks], fontsize=7)
    ax2.tick_params(length=0)
    for sp in ax2.spines.values():
        sp.set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return save(fig, out, "07_states_actions.png", "States and actions in the (state, action) tuples")


def fig_behaviour(out, steps):
    cols = [("walking", "walking (h)"), ("eating", "eating (h)"), ("lying", "lying (h)"),
            ("drinking", "drinking (h)"), ("S_graded", "S_graded (graded score)")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, (c, lab) in zip(axes.flat, cols):
        data = [steps.loc[steps["state"] == s, c].dropna() for s in STATE_ORDER]
        keep = [i for i, d in enumerate(data) if len(d)]
        if not keep:
            ax.set_visible(False)
            continue
        bp = ax.boxplot([data[i] for i in keep], patch_artist=True, showfliers=False, widths=0.55,
                        medianprops={"color": INK, "lw": 1.5}, whiskerprops={"color": INK2},
                        capprops={"color": INK2})
        for b, i in zip(bp["boxes"], keep):
            b.set(facecolor=LEVEL_COLORS[i], edgecolor=LEVEL_COLORS[i])
        ax.set_xticks(range(1, len(keep) + 1), [STATE_LABEL[STATE_ORDER[i]].replace(" ", "\n") for i in keep])
        n = sum(len(d) for d in data)
        ax.set_title(f"{lab} per state\n{n:,} tuples with a value (whiskers 1.5 IQR, no outliers)")
        ax.set_ylabel(lab)

    ax = axes.flat[5]
    gap = steps.sort_values(["case_id", "step"]).groupby("case_id")["ts"].diff().dt.total_seconds().div(3600).dropna()
    vc = gap.round().clip(upper=25).value_counts().sort_index()
    ax.bar(vc.index, vc.to_numpy(), color=[CAT[0] if g == 1 else CAT[1] for g in vc.index], width=0.8)
    ax.set_yscale("log")
    ax.set_xticks([1, 6, 12, 18, 25], ["1", "6", "12", "18", "25+"])
    ax.set_title(f"Hours between consecutive tuples\n{(gap > 1).sum():,} of {len(gap):,} jumps are over 1 h (data gaps)")
    ax.set_xlabel("hours")
    ax.set_ylabel("tuple pairs (log)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return save(fig, out, "08_behaviour.png", "Behaviour inside episodes, by state")


def fig_split(out, episodes, m):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for row, col in enumerate(["split_repo", "split_strat"]):
        order = [s for s in SPLIT_ORDER if s in set(m[col].dropna())]
        colors = [SPLIT_COLOR[s] for s in order]
        count_bars(axes[row, 0], order, m[col].value_counts().reindex(order).to_numpy(), colors, f"{col}: cows")
        count_bars(axes[row, 1], order, episodes[col].value_counts().reindex(order).to_numpy(), colors,
                   f"{col}: episodes")
        count_bars(axes[row, 2], order, episodes.groupby(col)["n_snapshots"].sum().reindex(order).to_numpy(),
                   colors, f"{col}: tuples (hours)", "hours")
        ax = axes[row, 3]
        for s in order:
            x = np.sort(episodes.loc[episodes[col] == s, "n_snapshots"].to_numpy())
            ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=SPLIT_COLOR[s], label=f"{s} (mean {x.mean():.1f} h)")
        ax.set_title(f"{col}: episode length, cumulative")
        ax.set_xlabel("hours")
        ax.set_ylabel("share ≤ x")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.legend(loc="lower right")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return save(fig, out, "09_split.png", "Train / val / test split by cow")


def fig_all_farms(out, records):
    farms = sorted(records["farm"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    colors = [FARM_COLOR.get(int(f), NORMAL_C) for f in farms]
    count_bars(axes[0], [f"farm {f}" for f in farms], records["farm"].value_counts().reindex(farms).to_numpy(),
               colors, "Hourly records per farm", "hours")
    count_bars(axes[1], [f"farm {f}" for f in farms], records.groupby("farm")["cow_id"].nunique().reindex(farms)
               .to_numpy(), colors, "Cows per farm", "cows")
    ax = axes[2]
    share = pd.crosstab(records["farm"], records["level"], normalize="index").reindex(columns=range(5), fill_value=0)
    left = np.zeros(len(farms))
    for lv in range(5):
        ax.barh([f"farm {f}" for f in farms], share[lv], left=left, color=LEVEL_COLORS[lv], label=LEVEL_NAMES[lv],
                height=0.65)
        left += share[lv].to_numpy()
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_title("Level mix of the hours, per farm")
    ax.set_xlabel("share of hours")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return save(fig, out, "10_all_farms.png", "records.csv: all farms (episodes are built only for farms 4 and 5)")


# ---------------------------------------------------------------- summary

def kpis(episodes, m, states, tuples):
    n = episodes["n_snapshots"]
    per_cow = m.loc[m["n_episodes"] > 0, "n_episodes"]
    return {
        "n_cows": int((m["n_episodes"] > 0).sum()),
        "n_cows_farm4": int(((m["n_episodes"] > 0) & (m["farm"] == 4)).sum()),
        "n_cows_farm5": int(((m["n_episodes"] > 0) & (m["farm"] == 5)).sum()),
        "n_episodes": len(episodes), "n_tuples": int(n.sum()),
        "mean_len": n.mean(), "std_len": n.std(), "median_len": n.median(), "p25_len": n.quantile(.25),
        "p75_len": n.quantile(.75), "p90_len": n.quantile(.9), "p99_len": n.quantile(.99),
        "max_len": int(n.max()), "min_len": int(n.min()),
        "eps_per_cow_mean": per_cow.mean(), "eps_per_cow_median": per_cow.median(),
        "pct_recovered": 100 * (episodes["end_reason"] == "recovered_6_normal").mean(),
        "n_cow_changed": int((episodes["end_reason"] == "cow_changed").sum()),
        "pct_sick_tuples": 100 * (1 - states.get("Normal", 0) / max(1, sum(states.values()))),
        "json_matches_csv": len(tuples) == len(episodes) and all(
            len(tuples[c]) == k for c, k in zip(episodes["case_id"], n)),
    }


def write_summary(out, k, config, m, stats, states, actions):
    short = stats[stats["group"] == "end_reason=cow_changed"]
    lines = [
        "# FarmPulse episodes: insights", "",
        f"Source: `outputs/episodes`, created {config.get('created', '?')}. One tuple `[state, action]` = one hour "
        f"(`STEP_HOURS = {config.get('STEP_HOURS')}`); an episode ends after {config.get('NORMAL_STREAK')} Normal "
        "hours in a row or at the cow's last row.", "",
        "## Headline", "",
        f"- **{k['n_cows']} cows** have episodes ({k['n_cows_farm4']} farm 4, {k['n_cows_farm5']} farm 5).",
        f"- **{k['n_episodes']:,} episodes**, **{k['n_tuples']:,} tuples = {k['n_tuples']:,} hours** "
        f"({k['n_tuples'] / 24:,.0f} cow-days).",
        f"- **Average episode: {k['mean_len']:.2f} hours ({k['mean_len'] / 24:.2f} days)**, std {k['std_len']:.1f} h.",
        f"- Median {k['median_len']:.0f} h, p25 {k['p25_len']:.0f} h, p75 {k['p75_len']:.0f} h, p90 "
        f"{k['p90_len']:.0f} h, p99 {k['p99_len']:.0f} h, shortest {k['min_len']} h, longest {k['max_len']} h.",
        f"- Episodes per cow: mean {k['eps_per_cow_mean']:.1f}, median {k['eps_per_cow_median']:.0f}, "
        f"min {m.loc[m['n_episodes'] > 0, 'n_episodes'].min()}, max {m['n_episodes'].max()} "
        f"(cow {m.index[0]}).",
        f"- {k['pct_recovered']:.2f}% of episodes end by recovery; {k['n_cow_changed']} end at the cow's last row.",
        f"- {k['pct_sick_tuples']:.1f}% of tuples are sick states (S1–S4); the rest are Normal hours inside episodes.",
        "- A recovered episode is at least 7 hours long (1 sick hour + 6 Normal); shorter ones only come from the "
        f"cow's data running out (cow_changed: mean {short['mean_h'].iloc[0]:.1f} h)." if len(short) else "",
        f"- episodes_tuples.json and episodes.csv agree on every episode's length: **{k['json_matches_csv']}**.", "",
        "## States and actions over all tuples", "",
        "| state | tuples | share |", "|---|---:|---:|",
        *[f"| {STATE_LABEL[s]} | {states.get(s, 0):,} | {100 * states.get(s, 0) / sum(states.values()):.1f}% |"
          for s in STATE_ORDER], "",
        "| action | tuples | share |", "|---|---:|---:|",
        *[f"| {ACTION_LABEL[a]} | {actions.get(a, 0):,} | {100 * actions.get(a, 0) / sum(actions.values()):.1f}% |"
          for a in ACTION_ORDER], "",
        "## Episode length (hours) per group", "",
        stats.round(2).to_markdown(index=False) if _has_tabulate() else stats.round(2).to_string(index=False), "",
        "## Cows with the most episodes", "",
        "| cow | farm | episodes | hours in episodes | mean length (h) |", "|---|---:|---:|---:|---:|",
        *[f"| {c} | {int(r.farm)} | {r.n_episodes} | {r.episode_hours:,.0f} | {r.mean_len_h:.1f} |"
          for c, r in m.head(10).iterrows()], "",
        "The full cow → episode map (every cow and its case ids) is in `cow_episode_map.csv`.",
    ]
    text = "\n".join(l for l in lines if l is not None)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print("  wrote summary.md")
    return text


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def write_report(out, k, figures):
    def img(p):
        return base64.b64encode(p.read_bytes()).decode()

    tiles = "".join(f"<div class='t'><b>{a}</b><span>{b}</span></div>" for a, b in [
        ("cows", f"{k['n_cows']:,}"), ("episodes", f"{k['n_episodes']:,}"),
        ("tuples = hours", f"{k['n_tuples']:,}"), ("average episode", f"{k['mean_len']:.1f} h"),
        ("median episode", f"{k['median_len']:.0f} h"), ("longest", f"{k['max_len']} h")])
    body = "".join(f"<figure><img src='data:image/png;base64,{img(p)}' alt='{p.stem}'><figcaption>{p.name}"
                   "</figcaption></figure>" for p in figures)
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>FarmPulse episode insights</title>
<style>body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;background:#f9f9f9;color:#191919;margin:0;
padding:24px 32px}}h1{{font-size:22px;margin:0 0 4px}}p{{color:#666;margin:0 0 16px}}.k{{display:flex;gap:12px;
flex-wrap:wrap;margin-bottom:20px}}.t{{background:#fff;border:1px solid #e7e7e7;border-radius:8px;padding:10px 16px;
min-width:150px}}.t b{{display:block;font-size:11px;color:#666;text-transform:uppercase}}.t span{{font-size:24px}}
figure{{background:#fff;border:1px solid #e7e7e7;border-radius:8px;margin:0 0 18px;padding:12px}}
img{{max-width:100%;display:block}}figcaption{{color:#666;font-size:12px;margin-top:6px}}</style></head><body>
<h1>FarmPulse episode insights</h1><p>One tuple = one hour. Tables: summary.md, cow_episode_map.csv,
episode_length_stats.csv.</p><div class="k">{tiles}</div>{body}</body></html>"""
    (out / "report.html").write_text(html, encoding="utf-8")
    print("  wrote report.html")


# ---------------------------------------------------------------- dashboard

def dashboard_data(config, episodes, split, steps, decision):
    """Compact data for dashboard.html: one entry per episode, plus additive per-cow counts so that the page can
    recompute every chart for any farm / split / cow filter."""
    split_code = {"train": 0, "val": 1, "test": 2}
    cows = split.sort_values("cow_id").reset_index(drop=True)
    cow_index = pd.Series(np.arange(len(cows)), index=cows["cow_id"])
    observed = (decision if decision is not None else steps).groupby("cow_id").size()
    n = len(cows)

    ep = episodes.sort_values("case_id")
    base = pd.Timestamp("2014-01-01")
    sick = steps[steps["level"] > 0].groupby("case_id").size().reindex(ep["case_id"], fill_value=0)

    s = steps.sort_values(["case_id", "step"])
    c = cow_index.reindex(s["cow_id"]).to_numpy()
    lv = s["level"].to_numpy(int)
    action = s["logged_action"].fillna(4).to_numpy(int)          # 0..3 = A1..A4, 4 = no action
    step = s["step"].to_numpy(int)
    nxt = s.groupby("case_id")["level"].shift(-1).to_numpy()
    has_next = ~np.isnan(nxt)

    def counts(width, *index):
        out = np.zeros((n, width), dtype=np.int64)
        np.add.at(out, index, 1)
        return out

    H = 48
    early = step < H
    beh = {}
    for b in ["walking", "eating", "lying", "drinking", "S_graded"]:
        v = s[b].to_numpy(float)
        ok = ~np.isnan(v)
        a = np.zeros((n, 5, 3))
        np.add.at(a, (c[ok], lv[ok], 0), 1)
        np.add.at(a, (c[ok], lv[ok], 1), v[ok])
        np.add.at(a, (c[ok], lv[ok], 2), v[ok] ** 2)
        beh[b] = np.round(a.reshape(n, 15), 3).tolist()

    return {
        "meta": {"created": config.get("created", ""), "stepHours": config.get("STEP_HOURS", 1),
                 "normalStreak": config.get("NORMAL_STREAK", 6), "base": base.isoformat() + "Z", "mixH": H,
                 "beh": list(beh)},
        "cows": {"id": cows["cow_id"].tolist(), "farm": cows["farm"].astype(int).tolist(),
                 "repo": cows["split_repo"].map(split_code).tolist(), "strat": cows["split_strat"].map(split_code).tolist(),
                 "obs": observed.reindex(cows["cow_id"]).fillna(0).astype(int).tolist()},
        "ep": {"case": ep["case_id"].tolist(), "cow": cow_index.reindex(ep["cow_id"]).tolist(),
               "len": ep["n_snapshots"].tolist(), "sl": ep["start_level"].tolist(), "ml": ep["max_level"].tolist(),
               "vet": ep["vet_steps"].tolist(), "sick": sick.astype(int).tolist(),
               "t0": ((ep["start_ts"] - base) / pd.Timedelta(hours=1)).round().astype(int).tolist(),
               "er": (ep["end_reason"] == "cow_changed").astype(int).tolist()},
        "pc": {"st": counts(5, c, lv).tolist(), "ac": counts(5, c, action).tolist(),
               "sa": counts(25, c, lv * 5 + action).tolist(),
               "tr": counts(25, c[has_next], lv[has_next] * 5 + nxt[has_next].astype(int)).tolist(),
               "mix": counts(H * 5, c[early], step[early] * 5 + lv[early]).tolist(), "beh": beh},
    }


def write_dashboard(out, data):
    template = (HERE / "dashboard_template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    path = out / "dashboard.html"
    path.write_text(template.replace("/*__DATA__*/", payload), encoding="utf-8")
    print(f"  wrote dashboard.html ({path.stat().st_size / 2**20:.1f} MB)")
    return path


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, default=HERE / "outputs" / "episodes")
    ap.add_argument("--out", type=Path, default=HERE / "outputs" / "insights")
    ap.add_argument("--skip-big", action="store_true", help="do not read decision.csv and records.csv")
    ap.add_argument("--figures", action="store_true", help="also write the static PNG figures and report.html")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    config, episodes, split, tuples, steps, decision, records = load(args.episodes, args.skip_big, args.figures)

    print("tables")
    m = cow_map(episodes, split, decision)
    m.to_csv(args.out / "cow_episode_map.csv")
    stats = length_stats(episodes)
    stats.to_csv(args.out / "episode_length_stats.csv", index=False)
    states, actions, pairs, trans = tuple_counts(tuples)
    k = kpis(episodes, m, states, tuples)
    print("  wrote cow_episode_map.csv, episode_length_stats.csv")

    print("dashboard")
    dash = write_dashboard(args.out, dashboard_data(config, episodes, split, steps, decision))

    print("summary")
    write_summary(args.out, k, config, m, stats, states, actions)

    if args.figures:
        print("figures")
        write_figures(args, k, m, episodes, steps, decision, records, states, actions, pairs, trans)

    print(f"\n{k['n_cows']} cows, {k['n_episodes']:,} episodes, {k['n_tuples']:,} tuples (hours)")
    print(f"average episode {k['mean_len']:.2f} h = {k['mean_len'] / 24:.2f} days; median {k['median_len']:.0f} h, "
          f"p90 {k['p90_len']:.0f} h, max {k['max_len']} h")
    print(f"open {dash}")


def write_figures(args, k, m, episodes, steps, decision, records, states, actions, pairs, trans):
    figs = [fig_overview(args.out, k), fig_cow_map(args.out, m, k), fig_timeline(args.out, steps, decision, m),
            fig_example_cow(args.out, decision, steps, m), fig_length(args.out, episodes, k),
            fig_attributes(args.out, episodes, steps),
            fig_states_actions(args.out, states, actions, pairs, trans, steps), fig_behaviour(args.out, steps),
            fig_split(args.out, episodes, m)]
    if records is not None:
        figs.append(fig_all_farms(args.out, records))
    write_report(args.out, k, figs)


if __name__ == "__main__":
    main()
