"""Simple baselines, the best possible return and the trained agents, on the same cases (version 4).

    python run_baselines.py      -> results/

Every policy is played on 10 evaluation seeds of 2,000 cases (seeds 100 to 109, test cows). "Exact return" is computed
from the simulator's transitions by oracle.py, with no sampling. Run sb3_dqn.py first to include SB3's DQN.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")       # the work is split over processes, not threads

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from farm import EPISODES, EVAL_SEEDS, RESULTS, load, rule_table  # noqa: E402
from oracle import Solver  # noqa: E402

T95 = 2.262            # Student t, 9 degrees of freedom
RANDOM, RULE, BEST = "Random choice", "Priority rule", "Best possible (value iteration)"
BASELINES = [RANDOM, "Always call the vet", "Always check in 24 h", RULE]
SHORT = ["vet", "6 h", "12 h", "24 h"]
COLUMNS = ["Return", "Vet calls", "Checks", "Days to Normal"]


def policies(farm):
    """name -> one table per training seed: an action for each of the 15 states, or None for random choices."""
    c = farm.core
    out = {RANDOM: [None], "Always call the vet": [[c.VET] * 15],
           "Always check in 24 h": [[c.CHECK_24] * 12 + [c.VET] * 3], RULE: [rule_table(c)], **farm.agents}
    sb3 = RESULTS / "sb3_dqn.json"
    if sb3.exists():
        out["SB3 DQN (not Double)"] = [r["table"] for r in json.loads(sb3.read_text(encoding="utf-8"))["runs"]]
    return out


def play(farm, choose, seed, episodes=EPISODES):
    """The notebooks' evaluate(), for policies that may also look at the illness load."""
    c, rng = farm.core, np.random.default_rng(seed)
    totals = np.zeros(4)
    for _ in range(episodes):
        level, age, load_, elapsed = c.sample_start([farm.starts["test"]], rng)
        total, discount = 0.0, 1.0
        while level > c.NORMAL and elapsed < c.HORIZON:
            a = c.VET if level == c.URGENT else choose(level, age, load_)
            level, age, load_, elapsed, r, d = farm.sim.step(level, age, load_, elapsed, a, rng)
            total, discount = total + discount * r, discount * d
            totals[1 if a == c.VET else 2] += 1
        totals[[0, 3]] += total, elapsed * c.STEP_HOURS / 24
    return dict(zip(COLUMNS, (totals / episodes).tolist()))


def play_job(job):
    name, train_seed, policy, seed = job
    farm = load()
    if policy is None:
        rng = np.random.default_rng([seed, 1])
        def choose(level, age, load_): return int(rng.integers(farm.core.N_ACTIONS))
    elif name == BEST:
        def choose(level, age, load_): return int(policy[min(int(age), len(policy) - 1), level - 1, load_])
    else:
        def choose(level, age, load_): return policy[farm.core.state_id(level, age)]
    return {"Policy": name, "train seed": train_seed, "eval seed": seed, **play(farm, choose, seed)}


def exact_job(table):
    """table: 15 actions, "random", or "best"."""
    farm = load()
    solver = Solver(farm)
    if table == "best":
        values, actions = solver.solve()
        return solver.score(values), actions
    if table == "random":
        probs = np.full((4, solver.n_age, farm.core.N_ACTIONS), 1 / farm.core.N_ACTIONS)
        return solver.score(solver.solve(probs)[0]), None
    return solver.evaluate_table(table), None


def summarize(runs, exact):
    """Mean and standard deviation over the 10 evaluation seeds (agents: averaged over their training seeds first)."""
    by_seed = runs.drop(columns="train seed").groupby(["Policy", "eval seed"], sort=False).mean()
    rows = {}
    for name, d in by_seed.groupby(level=0, sort=False):
        gain = d.loc[name, "Return"] - by_seed.loc[RULE, "Return"]
        rows[name] = {
            "Return": d["Return"].mean(), "Return std": d["Return"].std(),
            "Vet calls": d["Vet calls"].mean(), "Vet calls std": d["Vet calls"].std(),
            "Checks": d["Checks"].mean(), "Days to Normal": d["Days to Normal"].mean(),
            "Gain over rule": gain.mean(), "Gain 95% CI +-": T95 * gain.std() / np.sqrt(len(gain)),
            "Exact return": exact[name],
            "Share of possible gain": (exact[name] - exact[RULE]) / (exact[BEST] - exact[RULE]),
        }
    return pd.DataFrame(rows).T.rename_axis("Policy")


def best_choices(farm, solver, actions, groups):
    """How often the best policy picks each action in each state (weighted by the test cases' age and load), next to the
    agents' choices, one per training seed."""
    c, rows = farm.core, {}
    for s in range(3, 15):
        level, b = s // 3 - 1, s % 3
        here = solver.start[:, level] * (solver.bucket == b)[:, None]
        share = np.array([(here * (actions[:, level] == a)).sum() for a in range(c.N_ACTIONS)]) / here.sum()
        rows[c.state_name(s)] = {
            "Share of test cases": here.sum(),
            BEST: ", ".join(f"{SHORT[a]} {share[a]:.0%}" for a in np.argsort(-share) if share[a] >= 0.005),
            **{name: " / ".join(SHORT[t[s]] for t in group) for name, group in groups.items() if name not in BASELINES[:3]}}
    return pd.DataFrame(rows).T.rename_axis("State")


def main():
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 60)
    farm = load()
    groups = policies(farm)
    RESULTS.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(os.cpu_count(), 12)) as pool:
        tables = list(dict.fromkeys(tuple(t) for g in groups.values() for t in g if t))
        solved = dict(zip(["best", "random", *tables], pool.map(exact_job, ["best", "random", *tables])))
        per_seed = {n: [solved["random" if t is None else tuple(t)][0] for t in g] for n, g in groups.items()}
        best_return, best_actions = solved["best"][0], solved["best"][1]
        exact = {**{n: float(np.mean(x)) for n, x in per_seed.items()}, BEST: best_return}
        jobs = [(n, i, t, seed) for n, g in {**groups, BEST: [best_actions]}.items() for i, t in enumerate(g) for seed in EVAL_SEEDS]
        runs = pd.DataFrame(pool.map(play_job, jobs, chunksize=4))
    table = summarize(runs, exact)
    runs.to_csv(RESULTS / "runs_10seeds.csv", index=False)
    table.to_csv(RESULTS / "results_10seeds.csv", float_format="%.7f")
    choices = best_choices(farm, Solver(farm), best_actions, groups)
    choices.to_csv(RESULTS / "best_policy.csv")
    print(f"{len(EVAL_SEEDS)} seeds x {EPISODES} cases\n{table.round(4).to_string()}")
    print("\nexact return by training seed:", {n: np.round(x, 5).tolist() for n, x in per_seed.items() if len(x) > 1})
    print(f"\n{choices.to_string()}")


if __name__ == "__main__":
    main()
