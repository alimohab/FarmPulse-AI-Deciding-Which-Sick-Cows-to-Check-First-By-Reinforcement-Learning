"""Paired comparison of version 4: case i of evaluation seed s gets the same start state and the same random numbers
under every policy (common random numbers). The notebooks' evaluate() only shares the seed, so its policies stop seeing
the same cases after the first decision that differs.

    python baselines/paired_comparison.py      -> baselines/results/paired_comparison.csv

10 evaluation seeds (100 to 109) of 2,000 cases; agents are the mean of their 3 training seeds. Needs NumPy and pandas.
"""
import numpy as np
import pandas as pd

from farm import RESULTS, load, rule_table

farm = load()
core = farm.core
starts = farm.starts["test"]
group = np.digitize(np.arange(49), core.LOAD_EDGES)
cum, cumn = np.cumsum(farm.P, axis=3), np.cumsum(farm.P_normal, axis=2)
HOURS, COST = np.array(core.ACTION_HOURS), np.array(core.ACTION_COST)
WELFARE, STEP = np.array(core.WELFARE_COST) / 6.0, np.array(core.LOAD_STEP)
GAMMA, T, N = 0.95 ** (1 / 6), 336, 2000


def draws(seed):
    rng = np.random.default_rng(seed)
    return rng.integers(len(starts), size=N), rng.random((T, N)), rng.random((T, N))


def run(table, pick, U, V):
    level, age, load_ = (starts[pick, k].astype(int) for k in range(3))
    alive = np.ones(N, bool)
    left, act, quiet = np.zeros(N, int), np.zeros(N, int), np.zeros(N, int)
    disc, ret, vets, urgent_unvetted = np.ones(N), np.zeros(N), np.zeros(N), np.zeros(N)
    table = np.asarray(table)
    for t in range(T):
        idx = np.flatnonzero(alive)
        if not len(idx):
            break
        now = idx[(left[idx] <= 0) & (level[idx] > 0)]
        if len(now):
            a = np.where(level[now] == 4, 0, table[level[now] * 3 + np.digitize(age[now], [24, 72])])
            act[now], left[now] = a, HOURS[a]
            ret[now] -= disc[now] * COST[a]
            vets[now] += a == 0
        lv, ld = level[idx], load_[idx]
        rows = np.where((lv > 0)[:, None], cum[lv, group[ld], np.digitize(age[idx], [24, 72])], cumn[np.minimum(quiet[idx], 5), group[ld]])
        nxt = np.minimum((rows <= U[t, idx][:, None]).sum(1), 4)
        nxt = nxt - ((act[idx] == 0) & (left[idx] > 0) & (nxt > 0) & (V[t, idx] < 0.3 / 6))
        ret[idx] += disc[idx] * (np.sign(lv - nxt) + WELFARE[lv])
        disc[idx] *= GAMMA
        level[idx] = nxt
        age[idx] += 1
        load_[idx] = np.clip(ld + STEP[nxt], 0, 48)
        left[idx] -= 1
        quiet[idx] = np.where(nxt == 0, quiet[idx] + 1, 0)
        alive[idx] = quiet[idx] < 6
    return ret.mean()


policies = {"Priority rule": [rule_table(core)], "Always check in 24 h": [[core.CHECK_24] * 15], **farm.agents}
per_seed = {name: [] for name in policies}
for s in range(100, 110):
    d = draws(s)
    for name, tables in policies.items():
        per_seed[name].append(float(np.mean([run(t, *d) for t in tables])))

frame = pd.DataFrame(per_seed)
T_975_9 = 2.262
rows = []
for name in policies:
    r = {"Policy": name, "Return": frame[name].mean()}
    for base, label in (("Priority rule", "rule"), ("Always check in 24 h", "24 h")):
        diff = frame[name] - frame[base]
        r[f"Gain over {label}"] = diff.mean()
        r[f"95% +- ({label})"] = T_975_9 * diff.std(ddof=1) / np.sqrt(len(diff))
        r[f"Seeds above 0 ({label})"] = int((diff > 0).sum())
    rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(RESULTS / "paired_comparison.csv", index=False, float_format="%.5f")
print(res.to_string(index=False))
