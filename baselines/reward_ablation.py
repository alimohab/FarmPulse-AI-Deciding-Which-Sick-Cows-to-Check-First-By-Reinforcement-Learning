"""Ablation on the reward weights (version 4): the vet cost and the check costs are scaled and every agent is retrained.

    python reward_ablation.py              -> results/reward_ablation*.csv     (about 30 minutes on 8 cores)
    python reward_ablation.py --quick      a smoke test: 1 seed, 20,000 decisions, results/ not touched

The costs of version 4 are vet 0.3 and checks in 6 / 12 / 24 h of 0.06 / 0.03 / 0. Each is scaled by 0.5, 1 or 2
(the 24 h check stays free), which gives a 3 x 3 grid. In each setting PPO, Q-learning and Double DQN are retrained
on seeds 0, 1, 2 with the notebooks' own code, unchanged: the settings cell, the simulator module saved in
New-outputs/v4/ and the training cell. Only ACTION_COST in the simulator module is changed; it is read nowhere else.
The simulator, start states and vet effect (0.3) are those of the notebooks.

Every policy is scored by the exact return (oracle.py, no sampling) under the costs it was trained with, next to the
priority rule, "always check in 24 h" and the best possible policy for those same costs. Returns of different
settings are not comparable, because the reward differs; the share of the possible gain is. The agents are also
scored under the original costs, to show what their change of behaviour costs if the original costs are right.
Vet calls and checks per case come from robustness.simulate on 20,000 test cases (they do not depend on the costs).

At scale 1 x 1 the retrained tables must equal the saved agents' tables: this is checked, and the run stops if not.
"""
import argparse
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")       # the work is split over processes, not threads
os.environ.setdefault("MPLBACKEND", "Agg")                # the settings cell imports matplotlib; no window is needed

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from farm import AGENTS, RESULTS, ROOT, TRAIN_SEEDS, _module, balanced_train_starts, load, rule_table  # noqa: E402
from oracle import Solver  # noqa: E402
from robustness import simulate  # noqa: E402

BASE_COST = [0.3, 0.06, 0.03, 0.0]          # vet, check in 6 h, 12 h, 24 h (the notebooks' ACTION_COST)
SCALES = [0.5, 1.0, 2.0]
SETTINGS = [(v, c) for v in SCALES for c in SCALES]       # (vet cost scale, check cost scale)
CASES = 20_000
RULE, WAIT, BEST = "Priority rule", "Always check in 24 h", "Best possible (value iteration)"
SHORT = ["vet", "6 h", "12 h", "24 h"]
NOTEBOOK = ROOT / "Notebokos" / "v4"
SETTINGS_CELL, TRAINING_CELL = 2, 16        # the same cells in all three v4 notebooks


def costs(vet_scale, check_scale):
    return [BASE_COST[0] * vet_scale, *(c * check_scale for c in BASE_COST[1:])]


@lru_cache(maxsize=None)
def notebook(algo):
    """The notebook's settings and training function, with its simulator module, start states and simulator."""
    os.environ["FARMPULSE_WORK"] = tempfile.mkdtemp(prefix=f"farmpulse_{algo}_")     # cell 2 makes output folders
    farm = load()
    module = _module(algo)
    if module.ACTION_COST != BASE_COST:
        raise RuntimeError(f"{algo}: the saved ACTION_COST is {module.ACTION_COST}, expected {BASE_COST}")
    nb = json.loads((NOTEBOOK / f"farmpulse-{algo} (v4).ipynb").read_text(encoding="utf-8"))
    ns = {"__name__": "notebook", "display": lambda *a, **k: None}
    exec(compile("".join(nb["cells"][SETTINGS_CELL]["source"]), f"{algo}-cell{SETTINGS_CELL}", "exec"), ns)
    ns.update({k: v for k, v in vars(module).items() if not k.startswith("__")})          # from farmpulse_x import *
    ns.update(sim=module.FarmSim(farm.P, farm.sim.vet_effect, farm.P_normal),
              train_starts=balanced_train_starts(farm), val_starts=[farm.starts["val"]], test_starts=[farm.starts["test"]])
    src = "".join(nb["cells"][TRAINING_CELL]["source"])
    src = "\n".join(line for line in src.splitlines() if not line.startswith("runs = "))   # we choose what to train
    exec(compile(src, f"{algo}-cell{TRAINING_CELL}", "exec"), ns)
    return module, ns


def train_job(job):
    """Returns the simulator action for each of the 15 states and the best validation return."""
    algo, vet_scale, check_scale, seed = job
    module, ns = notebook(algo)
    module.ACTION_COST = costs(vet_scale, check_scale)     # FarmSim.step reads the module's global
    try:
        if algo == "ppo":
            run = ns["train_ppo"](seed, ns["sim"], verbose=False)
            table = ns["ppo_policy"](run["best"])
        elif algo == "qlearning":
            run = ns["train_td"](seed, ns["sim"], verbose=False)
            table = ns["q_policy"](run["best"])
        else:
            run = ns["train_dqn"](seed, ns["sim"], verbose=False)
            table = ns["greedy_table"](run["best"])
    finally:
        module.ACTION_COST = list(BASE_COST)
    return {"algo": algo, "vet x": vet_scale, "checks x": check_scale, "seed": seed,
            "table": [int(a) for a in table], "best val": float(run["best_val"])}


@lru_cache(maxsize=None)
def solver(vet_scale, check_scale):
    farm = load()
    farm.core.ACTION_COST = costs(vet_scale, check_scale)  # Solver.solve reads it at every call
    return Solver(farm)


def exact_job(job):
    """job: (vet scale, check scale, table or "best") -> exact return under those costs."""
    vet_scale, check_scale, table = job
    s = solver(vet_scale, check_scale)
    s.c.ACTION_COST = costs(vet_scale, check_scale)
    if table == "best":
        values, actions = s.solve()
        return s.score(values), actions
    return s.evaluate_table(list(table)), None


def counts_job(table):
    farm = load()
    test = farm.starts["test"]
    starts = test[np.random.default_rng(0).integers(len(test), size=CASES)]
    x = simulate(farm.core, farm.P, farm.P_normal, list(table), starts, farm.sim.vet_effect)
    return {k: x[k] for k in ("Vet calls", "Checks", "Urgent hours without a vet")}


def majority(tables):
    """Per sick state: the action of all seeds if they agree, else one per seed."""
    out = []
    for s in range(3, 15):
        acts = [SHORT[t[s]] for t in tables]
        out.append(acts[0] if len(set(acts)) == 1 else " / ".join(acts))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="1 seed, 20,000 decisions, settings 1x1 and 2x2; no files")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args(argv)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 40)

    seeds, settings = (TRAIN_SEEDS[:1], [(1.0, 1.0), (2.0, 2.0)]) if args.quick else (TRAIN_SEEDS, SETTINGS)
    if args.quick:
        os.environ["FARMPULSE_STEPS"] = "20000"             # read by the notebooks' settings cell
    farm = load()
    c = farm.core
    names = {v: k for k, v in AGENTS.items()}

    jobs = [(algo, v, k, seed) for v, k in settings for algo in AGENTS for seed in seeds]
    # the slowest first, so the pool stays busy to the end
    jobs.sort(key=lambda j: {"qlearning": 0, "dqn": 1, "ppo": 2}[j[0]], reverse=True)
    print(f"training {len(jobs)} agents ({len(settings)} cost settings x {len(AGENTS)} algorithms x {len(seeds)} seeds)", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        trained = []
        for r in pool.map(train_job, jobs):
            trained.append(r)
            print(f"  {r['algo']:9s} vet x{r['vet x']:<3} checks x{r['checks x']:<3} seed {r['seed']}: "
                  f"{''.join(str(a) for a in r['table'][3:])}  (validation {r['best val']:.4f})", flush=True)
        runs = pd.DataFrame(trained)

        if not args.quick:                                 # the retrained 1 x 1 agents must be the saved ones
            for name, saved in farm.agents.items():
                again = runs[(runs["algo"] == names[name]) & (runs["vet x"] == 1) & (runs["checks x"] == 1)].sort_values("seed")
                mismatch = [s for s, t in zip(TRAIN_SEEDS, again["table"]) if list(t) != list(saved[s])]
                if mismatch:
                    raise RuntimeError(f"{name}: retraining at the original costs did not reproduce seeds {mismatch}")
            print("retraining at the original costs reproduces every saved agent exactly", flush=True)

        fixed = {RULE: rule_table(c), WAIT: [c.CHECK_24] * 12 + [c.VET] * 3}
        exact_jobs = [(v, k, "best") for v, k in settings]
        exact_jobs += [(v, k, tuple(t)) for v, k in settings for t in fixed.values()]
        exact_jobs += [(v, k, tuple(t)) for v, k, t in zip(runs["vet x"], runs["checks x"], runs["table"])]
        exact_jobs += [(1.0, 1.0, tuple(t)) for t in runs["table"]]                  # under the original costs
        exact_jobs = list(dict.fromkeys(exact_jobs))
        exact = dict(zip(exact_jobs, pool.map(exact_job, exact_jobs)))
        tables = list(dict.fromkeys([tuple(t) for t in runs["table"]] + [tuple(t) for t in fixed.values()]))
        counts = dict(zip(tables, pool.map(counts_job, tables)))

    runs["exact return"] = [exact[(v, k, tuple(t))][0] for v, k, t in zip(runs["vet x"], runs["checks x"], runs["table"])]
    runs["exact return, original costs"] = [exact[(1.0, 1.0, tuple(t))][0] for t in runs["table"]]
    for m in ("Vet calls", "Checks"):
        runs[m] = [counts[tuple(t)][m] for t in runs["table"]]

    rows, policies = [], []
    for v, k in settings:
        best = exact[(v, k, "best")][0]
        rule = exact[(v, k, tuple(fixed[RULE]))][0]
        base = {"vet cost": round(costs(v, k)[0], 4), "check costs (6/12 h)": "/".join(f"{x:g}" for x in costs(v, k)[1:3])}
        groups = {**{n: [t] for n, t in fixed.items()},
                  **{AGENTS[a]: list(runs.loc[(runs["algo"] == a) & (runs["vet x"] == v) & (runs["checks x"] == k), "table"])
                     for a in AGENTS}}
        for name, group in groups.items():
            ret = np.mean([exact[(v, k, tuple(t))][0] for t in group])
            rows.append({"vet x": v, "checks x": k, **base, "Policy": name,
                         "Exact return": ret, "Return std over seeds": np.std([exact[(v, k, tuple(t))][0] for t in group], ddof=1) if len(group) > 1 else np.nan,
                         "Share of possible gain": (ret - rule) / (best - rule),
                         "Exact return, original costs": np.mean([exact[(1.0, 1.0, tuple(t))][0] for t in group]),
                         "Vet calls": np.mean([counts[tuple(t)]["Vet calls"] for t in group]),
                         "Checks": np.mean([counts[tuple(t)]["Checks"] for t in group]),
                         "Non-Urgent states with a vet call (of 9)": np.mean([sum(t[s] == c.VET for s in range(3, 12)) for t in group])})
            if name in AGENTS.values():
                policies.append({"vet x": v, "checks x": k, "Policy": name,
                                 **dict(zip([c.state_name(s) for s in range(3, 15)], majority(group)))})
        rows.append({"vet x": v, "checks x": k, **base, "Policy": BEST, "Exact return": best, "Share of possible gain": 1.0})
    table, policies = pd.DataFrame(rows), pd.DataFrame(policies)

    print(f"\n{table.drop(columns=['vet cost', 'check costs (6/12 h)']).round(4).to_string(index=False)}")
    print(f"\n{policies.to_string(index=False)}")
    if args.quick:
        print("\n--quick: nothing written")
        return
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "reward_ablation.csv", index=False, float_format="%.5f")
    policies.to_csv(RESULTS / "reward_ablation_policies.csv", index=False)
    runs.assign(table=runs["table"].map(lambda t: " ".join(map(str, t)))).to_csv(
        RESULTS / "reward_ablation_runs.csv", index=False, float_format="%.5f")
    print(f"\nwritten to {RESULTS}")


if __name__ == "__main__":
    sys.exit(main())
