"""Do the conclusions survive the simulator's weak points? (version 4; the trained policies are not changed)

    python robustness.py         -> results/

1. forecast_check.csv   the simulator (training cows) against what really happened to the test cows 6 to 24 h later,
                        with and without its memory of the illness
2. heldout_gain.csv     every policy in a simulator built only from test cows, with 95% intervals from resampling cows
3. vet_effect.csv       the same policies if the vet works better or worse than assumed
4. caution.csv          what it costs to check newly High cows sooner than the agents do
"""
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from farm import RESULTS, ROOT, load, rule_table  # noqa: E402

RESAMPLES, CASES = 200, 20_000
HOURS = [6, 12, 24]
VET_EFFECTS = [0.0, 0.1, 0.2, 0.3, 0.5]
RULE, WAIT = "Priority rule", "Always check in 24 h"


# ---------------------------------------------------------------- the data behind the simulator

def read_hours(core):
    """Hourly snapshots with case age, illness load and split, computed as in the notebooks."""
    cols = ["ts", "cow_id", "level", "record", "next_level", "next_record", "gap_hours", "case_id"]
    with zipfile.ZipFile(ROOT / "data" / "episodes_v3.zip") as z:
        d = pd.read_csv(z.open("decision.csv"), usecols=cols, parse_dates=["ts"])
        split = pd.read_csv(z.open("split.csv")).set_index("cow_id")["split_strat"]
    d = d.sort_values(["cow_id", "ts"], ignore_index=True)
    start = d[d["case_id"] >= 0].groupby("case_id")["ts"].transform("first")
    d["age"] = ((d["ts"] - start).dt.total_seconds() / 3600 + 1).fillna(0)
    first = (d["cow_id"] != d["cow_id"].shift()) | (d["ts"].diff() != pd.Timedelta(hours=1))
    loads, now = [], 0
    for level, restart in zip(d["level"].tolist(), first.tolist()):
        now = core.add_load(level, 0 if restart else now)
        loads.append(now)
    d["load"], d["split"] = loads, d["cow_id"].map(split)
    return d


def cow_counts(d, core):
    """Per cow: untreated 1-hour steps [cow, level, load group, age group, next level] and Normal hours inside a case
    [cow, hours in a row, load group, next level]."""
    d = d[d["case_id"] >= 0]
    normal = d["level"] == core.NORMAL
    quiet = normal.astype(int).groupby([d["case_id"], (~normal).cumsum()]).cumsum()
    cow, names = pd.factorize(d["cow_id"])
    keep = ((d["gap_hours"] == 1) & (d["record"] == 0) & (d["next_record"] == 0) & d["next_level"].notna()
            & (quiet < core.NORMAL_STREAK)).to_numpy()
    d, quiet, cow = d[keep], quiet[keep].to_numpy(int), cow[keep]
    level, nxt = d["level"].to_numpy(int), d["next_level"].to_numpy(int)
    group, b, sick = np.digitize(d["load"], core.LOAD_EDGES), np.digitize(d["age"], core.AGE_EDGES), level > core.NORMAL
    n_group = len(core.LOAD_EDGES) + 1
    S, N = np.zeros((len(names), 5, n_group, 3, 5)), np.zeros((len(names), core.NORMAL_STREAK, n_group, 5))
    np.add.at(S, (cow[sick], level[sick], group[sick], b[sick], nxt[sick]), 1)
    np.add.at(N, (cow[~sick], quiet[~sick], group[~sick], nxt[~sick]), 1)
    return S, N


def probabilities(S, N, memory=True):
    """The notebooks' transition_function, from counts already summed over cows. memory=False ignores the load."""
    def smooth(counts, axes):
        for axis in axes:
            pooled = counts.sum(axis=axis, keepdims=True)
            counts = counts + 20 * pooled / pooled.sum(axis=-1, keepdims=True).clip(1)
        return counts / counts.sum(axis=-1, keepdims=True).clip(1e-9)

    if not memory:
        S = np.repeat(S.sum(axis=1, keepdims=True), S.shape[1], axis=1)
        N = np.repeat(N.sum(axis=1, keepdims=True), N.shape[1], axis=1)
    P, P_normal = smooth(S, [1, 2] if memory else [2]), smooth(N, [1] if memory else [])
    P[0] = P_normal[0] = [1, 0, 0, 0, 0]
    return P, P_normal


# ---------------------------------------------------------------- the same simulator, many cases at once

def simulate(core, P, P_normal, table, starts, vet_effect, seed=0, hours=None):
    """Plays one case per row of `starts` (level, age, load). Every policy gets the same random numbers.
    hours: instead of playing to the end without a vet, return the levels after each of these hours."""
    level, age, load_ = (starts[:, i].astype(int).copy() for i in range(3))
    table, n = np.asarray(table), len(level)
    cum, cum_normal = P.cumsum(axis=-1), P_normal.cumsum(axis=-1)
    weights, reward_level = np.array(core.LOAD_STEP), np.array(core.WELFARE_COST) * core.STEP_HOURS / 6
    cost, duration = np.array(core.ACTION_COST), np.array(core.ACTION_HOURS)
    left, quiet, vet = np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool)
    out = {k: np.zeros(n) for k in ("Return", "Vet calls", "Checks", "Urgent hours without a vet")}
    discount, alive, seen = 1.0, np.arange(n), {}
    for hour in range(core.HORIZON if hours is None else max(hours)):
        rng = np.random.default_rng([seed, hour])
        u, v = rng.random((2, n))
        i = alive
        if hours is None:
            j = i[(left[i] <= 0) & (level[i] > core.NORMAL)]                # these cows need a decision
            a = table[level[j] * 3 + np.digitize(age[j], core.AGE_EDGES)]
            a = np.where(level[j] == core.URGENT, core.VET, a)
            vet[j], left[j] = a == core.VET, duration[a]
            out["Return"][j] -= discount * cost[a]
            out["Vet calls"][j] += a == core.VET
            out["Checks"][j] += a != core.VET
        now, g = level[i], np.digitize(load_[i], core.LOAD_EDGES)
        row = np.where((now == core.NORMAL)[:, None], cum_normal[quiet[i].clip(max=core.NORMAL_STREAK - 1), g],
                       cum[now, g, np.digitize(age[i], core.AGE_EDGES)])
        nxt = (u[i][:, None] >= row).sum(axis=1).clip(max=core.URGENT)
        visiting = vet[i] & (left[i] > 0)
        nxt = nxt - (visiting & (nxt > core.NORMAL) & (v[i] < vet_effect * core.STEP_HOURS / 6))
        out["Return"][i] += discount * (np.sign(now - nxt) + reward_level[now])
        out["Urgent hours without a vet"][i] += (now == core.URGENT) & ~visiting
        level[i], age[i], left[i] = nxt, age[i] + 1, left[i] - 1
        load_[i] = np.clip(load_[i] + weights[nxt], 0, core.LOAD_MAX)
        quiet[i] = np.where(nxt == core.NORMAL, quiet[i] + 1, 0)
        discount *= core.GAMMA
        alive = i[quiet[i] < core.NORMAL_STREAK]
        if hours is not None and hour + 1 in hours:
            seen[hour + 1] = level.copy()
    return seen if hours is not None else {k: float(x.mean()) for k, x in out.items()}


def compare(farm, P, P_normal, starts, vet_effect, seed=0, extra=None):
    """Metrics of the rule, the fixed 24 h check and each agent (mean of its training seeds)."""
    c, cache, rows = farm.core, {}, {}
    for name, group in {RULE: [rule_table(c)], WAIT: [[c.CHECK_24] * 15], **farm.agents, **(extra or {})}.items():
        for t in map(tuple, group):
            if t not in cache:
                cache[t] = simulate(c, P, P_normal, t, starts, vet_effect, seed)
        rows[name] = pd.DataFrame([cache[tuple(t)] for t in group]).mean()
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------- the four checks

def forecast_check(farm, d, P, P_normal, P_flat, P_normal_flat):
    """Sick test cows some hours later, with no recorded treatment in between: simulator against reality."""
    c, rows = farm.core, []
    d = d[d["split"] == "test"].reset_index(drop=True)
    records = d["record"].fillna(1).cumsum()
    for h in HOURS:
        later = d.shift(-h)
        ok = ((d["level"] > c.NORMAL) & (d["case_id"] >= 0) & (d["age"] <= 168) & (d["record"] == 0)
              & (later["cow_id"] == d["cow_id"]) & (later["ts"] - d["ts"] == pd.Timedelta(hours=h))
              & (records.shift(-h) == records))
        now, real = d[ok], later["level"].where(later["case_id"] == d["case_id"], 0)[ok].to_numpy()
        starts = now[["level", "age", "load"]].to_numpy()
        sims = {"simulator": simulate(c, P, P_normal, [0] * 15, np.tile(starts, (5, 1)), 0, hours=[h])[h],
                "without memory": simulate(c, P_flat, P_normal_flat, [0] * 15, np.tile(starts, (5, 1)), 0, hours=[h])[h]}
        state = (now["level"] * 3 + np.digitize(now["age"], c.AGE_EDGES)).to_numpy()
        for s in range(3, 15):
            k = state == s
            row = {"state": c.state_name(s), "hours later": h, "test hours": int(k.sum()), "test cows": now["cow_id"][k].nunique()}
            for what, least in (("still sick", c.LOW), ("High or Urgent", c.HIGH)):
                row[f"{what}, real"] = (real[k] >= least).mean()
                for name, x in sims.items():
                    row[f"{what}, {name}"] = (x.reshape(5, -1)[:, k] >= least).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def resample(job):
    """A simulator and start states built from test cows drawn with replacement (seed None: every cow once)."""
    S, N, starts, seed = job
    farm, rng = load(), np.random.default_rng(0 if seed is None else seed)
    pick = np.arange(len(S)) if seed is None else rng.integers(len(S), size=len(S))
    rows = np.concatenate([starts[i] for i in pick])
    rows = rows[rng.integers(len(rows), size=CASES * (10 if seed is None else 1))]
    return compare(farm, *probabilities(S[pick].sum(axis=0), N[pick].sum(axis=0)), rows, farm.sim.vet_effect, 0 if seed is None else seed)


def heldout_gain(farm, d, pool):
    d = d[(d["split"] == "test")].reset_index(drop=True)
    S, N = cow_counts(d, farm.core)
    names = pd.factorize(d.loc[d["case_id"] >= 0, "cow_id"])[1]
    sick = d[(d["level"] > 0) & (d["age"] <= 168) & (d["case_id"] >= 0)]
    by_cow = {cow: g[["level", "age", "load"]].to_numpy() for cow, g in sick.groupby("cow_id")}
    starts = [by_cow[c] for c in names]
    point, *runs = pool.map(resample, [(S, N, starts, s) for s in [None, *range(1, RESAMPLES + 1)]], chunksize=4)
    rows = {}
    for name in point.index:
        row = {"Return": point.loc[name, "Return"], "Vet calls": point.loc[name, "Vet calls"],
               "Urgent hours without a vet, per 100 cases": 100 * point.loc[name, "Urgent hours without a vet"]}
        for other, label in ((RULE, "rule"), (WAIT, "24 h check")):
            diff = [r.loc[name, "Return"] - r.loc[other, "Return"] for r in runs]
            low, high = np.percentile(diff, [2.5, 97.5])
            row |= {f"Gain over {label}": point.loc[name, "Return"] - point.loc[other, "Return"], f"over {label}, low": low, f"over {label}, high": high}
        rows[name] = row
    return pd.DataFrame(rows).T.rename_axis("Policy")


def caution(farm, starts):
    """The agents check newly High cows every 24 h. What does it cost to check them sooner, if a vet asks for it?"""
    c, rows = farm.core, {}
    tables = [tuple(t) for g in farm.agents.values() for t in g]
    base = max(set(tables), key=tables.count)                               # the agents' most common policy
    rule = simulate(c, farm.P, farm.P_normal, rule_table(c), starts, farm.sim.vet_effect)["Return"]
    for a in (c.CHECK_24, c.CHECK_12, c.CHECK_6):
        t = list(base)
        t[c.HIGH * 3] = a
        x = simulate(c, farm.P, farm.P_normal, t, starts, farm.sim.vet_effect)
        rows[c.ACTIONS[a]] = {"Return": x["Return"], "Gain over rule": x["Return"] - rule, "Vet calls": x["Vet calls"],
                              "Urgent hours without a vet, per 100 cases": 100 * x["Urgent hours without a vet"]}
    return pd.DataFrame(rows).T.rename_axis("High cow, case under 24 h")


def main():
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 100)
    farm = load()
    RESULTS.mkdir(exist_ok=True)
    d = read_hours(farm.core)
    S, N = (x.sum(axis=0) for x in cow_counts(d[d["split"] == "train"], farm.core))
    P, P_normal = probabilities(S, N)
    assert np.allclose(P, farm.P) and np.allclose(P_normal, farm.P_normal), "could not rebuild the notebooks' simulator"

    forecast = forecast_check(farm, d, P, P_normal, *probabilities(S, N, memory=False))
    forecast.to_csv(RESULTS / "forecast_check.csv", index=False, float_format="%.4f")
    print(forecast.round(3).to_string(index=False))
    for what in ("still sick", "High or Urgent"):
        error = {k: (forecast[f"{what}, {k}"] - forecast[f"{what}, real"]).abs().mean() for k in ("simulator", "without memory")}
        print(f"mean error, {what}: {error}")

    with ProcessPoolExecutor() as pool:
        gain = heldout_gain(farm, d, pool)
    gain.to_csv(RESULTS / "heldout_gain.csv", float_format="%.5f")
    print(f"\nsimulator built from the test cows, {RESAMPLES} resamples of cows\n{gain.round(4).to_string()}")

    test = farm.starts["test"]
    starts = test[np.random.default_rng(0).integers(len(test), size=10 * CASES)]
    effects = pd.DataFrame({e: compare(farm, P, P_normal, starts, e)["Return"] for e in VET_EFFECTS}).T.rename_axis("vet effect per 6 h")
    effects.to_csv(RESULTS / "vet_effect.csv", float_format="%.5f")
    print(f"\nvet effect, agents trained at {farm.sim.vet_effect}\n{effects.round(4).to_string()}")

    cost = caution(farm, starts)
    cost.to_csv(RESULTS / "caution.csv", float_format="%.5f")
    print(f"\nthe agents' most common policy, checking newly High cows sooner\n{cost.round(4).to_string()}")


if __name__ == "__main__":
    main()
