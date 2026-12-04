"""Load the saved agents and evaluate them on the held-out test farm. No training.

    python -m farmpulse.evaluate               # the notebook's protocol: 10 seeds x 300 cases
    python -m farmpulse.evaluate --quick       # 3 seeds x 100 cases, for a fast check

Everything is seeded, inference runs on one CPU thread with deterministic kernels, and the
test data ships with the models, so the printed numbers are the same on every machine.
The last line is a checksum of the results table to compare runs at a glance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .artifacts import load_artifacts
from .config import (
    ACTION_NAMES, HIGH, LEVELS, LOW, MEASURES, MEDIUM, MODEL_DIR, MONITOR_24H, MONITOR_6H, N_ACTIONS,
    SEED, TEST_FARMS, URGENT, VET,
)
from .env import CowCaseEnv, observation
from .guard import SafetyGuard
from .policies import METRICS, ConstantPolicy, R1Policy, RandomPolicy, TablePolicy, evaluate, run_episode

EVAL_SEEDS = list(range(1000, 1010))
EVAL_EPISODES = 300
ORDER = ["Never vet", "Always vet", "Random", "R1 fixed", "Value iteration", "Double DQN", "PPO"]
LABELS = {"return": "Discounted return", "recovered": "Recovered in 7 days", "hours_to_end": "Hours to end",
          "vet_calls": "Vet calls per case", "hours_high": "Hours in High", "hours_urgent": "Hours in Urgent",
          "worsened": "Times worsened"}
# Two-sided 95% Student t quantiles, so the image does not need scipy.
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
        10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 19: 2.093, 29: 2.045}


def t975(df):
    if df >= 30:
        return 1.96
    return T975.get(df) or T975[max(k for k in T975 if k <= df)]


def half_width(x):
    x = np.asarray(x, dtype=float)
    return t975(len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def deterministic():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def chosen_actions(policy, snapshots, P, n=300):
    env = CowCaseEnv(P, snapshots, seed=SEED)
    out = {}
    for lv in range(1, 5):
        picks = []
        for _ in range(n):
            env.level, env.t, env.vets = lv, 0, 0
            env.snap = env._snapshot()
            picks.append(policy.act(env._obs()))
        counts = np.bincount(picks, minlength=N_ACTIONS) / n
        out[LEVELS[lv]] = f"{ACTION_NAMES[int(counts.argmax())]} ({counts.max():.0%})"
    return out


def by_start_state(P, snapshots, policies, seeds, episodes):
    rows = []
    for name, pol in policies.items():
        for start in (MEDIUM, HIGH, URGENT):
            env_rows = []
            for seed in seeds:
                env = CowCaseEnv(P, snapshots, seed=seed, start_levels=(start,))
                for _ in range(episodes):
                    env_rows.append(run_episode(env, pol))
            df = pd.DataFrame(env_rows)
            rows.append({"policy": name, "start": LEVELS[start], "return": df["return"].mean(),
                         "recovered": df["recovered"].mean(), "hours_urgent": df["hours_urgent"].mean()})
    return pd.DataFrame(rows)


def farm_review(agent, test_records, P_test):
    """The notebook's 'priority + action' review: the busiest moment on the test farm."""
    flagged = test_records[test_records["level"] >= LOW]
    moment = flagged.groupby("ts")["level"].apply(lambda s: (s >= MEDIUM).sum() * 10 + s.sum()).idxmax()
    cows_now = test_records[(test_records["ts"] == moment) & (test_records["level"] >= LOW)]
    proposals = []
    for _, row in cows_now.iterrows():
        q = agent.q_values(observation(row, int(row["level"]), 0, 0))
        proposals.append({"cow_id": row["cow_id"], "S": round(float(row["S"]), 1), "record": int(row["record"]),
                          "flags": "".join("X" if row[f"x_{k}"] == 1 else ("-" if pd.isna(row[f"x_{k}"]) else ".")
                                           for k in MEASURES),
                          "level": int(row["level"]), "priority": LEVELS[int(row["level"])],
                          "proposed_action": int(np.argmax(q)),
                          "vet_advantage": float(q[VET] - max(q[MONITOR_6H], q[MONITOR_24H]))})
    review = SafetyGuard().review(pd.DataFrame(proposals)).sort_values(["level", "S"], ascending=False)
    review["proposed"] = review["proposed_action"].map(ACTION_NAMES)
    review["action"] = review["final_action"].map(ACTION_NAMES)
    return moment, review


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="3 seeds x 100 cases instead of 10 x 300")
    ap.add_argument("--out", default=None, help="folder for the result CSV/JSON (default: ./results)")
    args = ap.parse_args(argv)
    t0 = time.time()
    deterministic()
    seeds, episodes = (EVAL_SEEDS[:3], 100) if args.quick else (EVAL_SEEDS, EVAL_EPISODES)

    art = load_artifacts()
    meta, P_train, P_test, Q_train = art.meta, art.P_train, art.P_test, art.Q_train
    line = "=" * 96
    print(line)
    print("FarmPulse AI: which sick cow to check first. Held-out evaluation of the saved agents (no training).")
    print(line)
    print(f"data: {meta['source']} | test farm {TEST_FARMS} | {art.test['cow_id'].nunique()} cows, "
          f"{len(art.test):,} snapshots | behaviours: {', '.join(meta.get('measures', MEASURES))}")
    print(f"models: Double DQN and PPO, trained {meta['train_steps']:,} steps x {meta['train_seeds']} seeds "
          f"on farms {meta.get('train_farms')}; deployed = best seed on the training farms")
    print(f"protocol: {len(seeds)} seeds x {episodes} cases per policy, same random draws for every policy (paired)")
    print(f"python {platform.python_version()} | torch {torch.__version__} | numpy {np.__version__} | "
          f"pandas {pd.__version__} | CPU, 1 thread")

    policies = {
        "Never vet": ConstantPolicy(MONITOR_24H), "Always vet": ConstantPolicy(VET), "Random": RandomPolicy(),
        "R1 fixed": R1Policy(), "Value iteration": TablePolicy(Q_train),
        "Double DQN": art.dqn, "PPO": art.ppo,
    }
    per_seed = []
    for name, pol in policies.items():
        if isinstance(pol, RandomPolicy):
            pol.rng = np.random.default_rng(SEED)
        res = evaluate(P_test, art.test, pol, seeds, episodes)
        per_seed.append(res.groupby("seed")[METRICS].mean().reset_index().assign(policy=name))
    results = pd.concat(per_seed, ignore_index=True)

    print(f"\n1. Held-out farm {TEST_FARMS[0]}: mean +/- 95% CI half-width over seeds (return: higher is better)")
    table = pd.DataFrame({m: {p: f"{g[m].mean():.3f} +/- {half_width(g[m]):.3f}"
                              for p, g in results.groupby("policy")} for m in METRICS}).loc[ORDER]
    table.columns = [LABELS[m] for m in METRICS]
    print(table.to_string())

    print("\n2. Paired difference from the R1 fixed rule, mean [95% CI] (return > 0 means better than R1)")
    wide = results.pivot(index="seed", columns="policy", values=METRICS)
    paired = {}
    for name in ["Double DQN", "PPO", "Value iteration"]:
        paired[name] = {}
        for m in METRICS:
            d = wide[m][name] - wide[m]["R1 fixed"]
            h = half_width(d)
            paired[name][LABELS[m]] = f"{d.mean():+.3f} [{d.mean() - h:+.3f}, {d.mean() + h:+.3f}]"
    print(pd.DataFrame(paired).to_string())

    print("\n3. Where the agents work and where they fail: by the state the cow starts in")
    starts = by_start_state(P_test, art.test, {k: policies[k] for k in ["R1 fixed", "Value iteration", "Double DQN", "PPO"]},
                            seeds[:3], max(episodes // 3, 30))
    print(starts.pivot(index="start", columns="policy", values="return").loc[["Medium", "High", "Urgent"]]
          [["R1 fixed", "Value iteration", "Double DQN", "PPO"]].round(3).to_string())

    print("\n4. What each policy learned: most common action per state over real snapshots")
    learned = pd.DataFrame({k: chosen_actions(policies[k], art.test, P_test)
                            for k in ["Value iteration", "R1 fixed", "Double DQN", "PPO"]})
    print(learned.to_string())

    print("\n5. Variance across training seeds (held-out return, 3 seeds x 100 cases each)")
    seed_rows = []
    for kind, agents in (("Double DQN", art.dqn_seeds), ("PPO", art.ppo_seeds)):
        for i, agent in enumerate(agents):
            r = evaluate(P_test, art.test, agent, seeds[:3], 100)["return"].mean()
            seed_rows.append({"agent": kind, "seed": i, "held-out return": round(float(r), 3),
                              "training-farm score": round(float(meta[f"{'dqn' if kind == 'Double DQN' else 'ppo'}_train_scores"][i]), 3)})
    print(pd.DataFrame(seed_rows).to_string(index=False))

    moment, review = farm_review(art.dqn, art.test, P_test)
    print(f"\n6. Priority + action on farm {TEST_FARMS[0]} at its busiest moment ({moment}), "
          f"after the safety guard (max {SafetyGuard().vet_limit} vet calls, sickest first)")
    print(f"   flags in order {', '.join(MEASURES)}: X flagged, . normal, - not measured")
    print(review[["cow_id", "S", "record", "flags", "priority", "proposed", "action", "guard_changed"]]
          .head(20).to_string(index=False))

    obs = np.stack([observation(r, int(r["level"]), 0, 0) for _, r in art.test[art.test["level"] > 0].head(500).iterrows()])
    t1 = time.perf_counter()
    for o in obs:
        art.dqn.act(o)
    per_cow = (time.perf_counter() - t1) / len(obs) * 1e6
    n_params = sum(p.numel() for p in art.dqn.q.parameters())
    print(f"\n7. Cost of inference: Double DQN, {n_params:,} parameters, {per_cow:.0f} microseconds per cow decision "
          f"on one CPU thread (timing varies by machine; it is not part of the checksum)")

    out = Path(args.out) if args.out else Path.cwd() / "results"
    try:
        out.mkdir(parents=True, exist_ok=True)
        results.to_csv(out / "heldout_per_seed.csv", index=False)
        table.to_csv(out / "heldout_summary.csv")
        pd.DataFrame(paired).to_csv(out / "paired_vs_r1.csv")
        starts.to_csv(out / "by_start_state.csv", index=False)
        learned.to_csv(out / "learned_policies.csv")
        review.to_csv(out / "priority_action_review.csv", index=False)
        saved = f"results written to {out}"
    except OSError as e:
        saved = f"results not written ({e})"
    # "\n" line endings: pandas defaults to os.linesep (CRLF on Windows), which would change
    # the hash between Windows and the Linux container even when every number is identical.
    digest = hashlib.sha256(
        results.round(4).to_csv(index=False, lineterminator="\n").encode()).hexdigest()[:16]
    print(f"\n{saved}\nevaluation took {time.time() - t0:.0f} s | results checksum {digest}")
    print(line)
    return results


if __name__ == "__main__":
    main()
