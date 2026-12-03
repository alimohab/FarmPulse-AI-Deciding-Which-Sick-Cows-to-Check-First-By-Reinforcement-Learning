"""Build the records, solve the MDP, train Double DQN and PPO, and save the system to models/.

    python -m farmpulse.train                              # the notebook's setting: 150k steps x 3 seeds
    python -m farmpulse.train --steps 20000 --seeds 1      # a quick run

Training is done once, here; the Docker image ships the saved weights and only evaluates.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from .agents import DQN_CONFIG, PPO_CONFIG, train_double_dqn, train_ppo, training_score
from .artifacts import save_records
from .config import ACTION_NAMES, LEVELS, MEASURES, MODEL_DIR, SEED, TEST_FARMS, TRAIN_FARMS
from .data import load_records
from .evaluate import EVAL_EPISODES, EVAL_SEEDS
from .mdp import transition_matrix, value_iteration, vet_matrix
from .policies import METRICS, ConstantPolicy, R1Policy, RandomPolicy, TablePolicy, evaluate
from .config import MONITOR_24H, VET


def heldout_table(policies, P_test, test_records, seeds, episodes):
    rows = []
    for name, pol in policies.items():
        if isinstance(pol, RandomPolicy):
            pol.rng = np.random.default_rng(SEED)
        per_seed = evaluate(P_test, test_records, pol, seeds, episodes).groupby("seed")[METRICS].mean()
        rows.append({"policy": name, **{m: float(per_seed[m].mean()) for m in METRICS},
                     **{f"{m}_sd": float(per_seed[m].std(ddof=1)) if len(per_seed) > 1 else 0.0 for m in METRICS}})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=DQN_CONFIG["total_steps"], help="environment steps per run")
    ap.add_argument("--seeds", type=int, default=3, help="training seeds per agent")
    ap.add_argument("--source", default=None, help="auto | synthetic | inrae (default: $FARMPULSE_DATA or auto)")
    args = ap.parse_args(argv)

    torch.set_num_threads(2)
    t0 = time.time()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for old in list(MODEL_DIR.glob("*.pt")) + list(MODEL_DIR.glob("*.pkl")):
        old.unlink()

    records, source = load_records(args.source)
    print(f"{source}: {len(records):,} snapshots from {records['cow_id'].nunique()} cows")
    train_records = records[records["farm"].isin(TRAIN_FARMS)]
    test_records = records[records["farm"].isin(TEST_FARMS)]
    P_train, P_test = transition_matrix(train_records), transition_matrix(test_records)
    Q_train, V_train = value_iteration(P_train)
    Q_test, V_test = value_iteration(P_test)

    eval_every = max(min(10_000, args.steps // 15), 1_000)
    dqn_cfg = {**DQN_CONFIG, "total_steps": args.steps, "eval_every": eval_every,
               "eps_decay_steps": min(DQN_CONFIG["eps_decay_steps"], int(args.steps * 0.4))}
    ppo_cfg = {**PPO_CONFIG, "total_steps": args.steps, "eval_every": eval_every}
    dqn_runs, ppo_runs = [], []
    for s in range(args.seeds):
        print(f"Double DQN, training seed {s}")
        dqn_runs.append(train_double_dqn(dqn_cfg, 100 + s, P_train, train_records))
        print(f"PPO, training seed {s}")
        ppo_runs.append(train_ppo(ppo_cfg, 200 + s, P_train, train_records))

    # Deployed agent = the seed with the best score on the training farms (as in the notebook).
    dqn_scores = [a.best_score for a, _, _ in dqn_runs]
    ppo_scores = [a.best_score for a, _, _ in ppo_runs]
    best_dqn = dqn_runs[int(np.argmax(dqn_scores))][0]
    best_ppo = ppo_runs[int(np.argmax(ppo_scores))][0]
    torch.save(best_dqn.q.state_dict(), MODEL_DIR / "double_dqn.pt")
    torch.save(best_ppo.net.state_dict(), MODEL_DIR / "ppo.pt")
    for i, (a, episodes, evals) in enumerate(dqn_runs):
        torch.save(a.q.state_dict(), MODEL_DIR / f"double_dqn_seed{i}.pt")
        evals.to_csv(MODEL_DIR / f"double_dqn_seed{i}_curve.csv", index=False)
    for i, (a, episodes, evals) in enumerate(ppo_runs):
        torch.save(a.net.state_dict(), MODEL_DIR / f"ppo_seed{i}.pt")
        evals.to_csv(MODEL_DIR / f"ppo_seed{i}_curve.csv", index=False)

    print(f"Evaluating on held-out farm {TEST_FARMS} ({len(EVAL_SEEDS)} seeds x {EVAL_EPISODES} cases)")
    torch.set_num_threads(1)
    policies = {
        "Never vet": ConstantPolicy(MONITOR_24H), "Always vet": ConstantPolicy(VET), "Random": RandomPolicy(),
        "R1 fixed": R1Policy(), "Value iteration": TablePolicy(Q_train),
        "Double DQN": best_dqn, "PPO": best_ppo,
    }
    heldout = heldout_table(policies, P_test, test_records, EVAL_SEEDS, EVAL_EPISODES)

    curves = {
        "Double DQN": [ev[["step", "return"]].to_dict("records") for _, _, ev in dqn_runs],
        "PPO": [ev[["step", "return"]].to_dict("records") for _, _, ev in ppo_runs],
        "R1 fixed": float(training_score(R1Policy(), P_train, train_records)),
        "Value iteration": float(training_score(TablePolicy(Q_train), P_train, train_records)),
    }
    coverage = records.groupby("farm")[[f"z_{m}" for m in MEASURES]].apply(lambda d: d.notna().mean())
    level_counts = records.groupby(["farm", "level"]).size().unstack(fill_value=0)
    meta = {
        "source": source,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_steps": args.steps, "train_seeds": args.seeds, "eval_every": eval_every,
        "train_farms": TRAIN_FARMS, "test_farms": TEST_FARMS,
        "measures": [m for m in MEASURES if coverage[f"z_{m}"].max() > 0.5],
        "levels": LEVELS, "actions": [ACTION_NAMES[a] for a in range(3)],
        "dqn_config": dqn_cfg, "ppo_config": ppo_cfg,
        "P_train": P_train.tolist(), "P_test": P_test.tolist(), "P_vet_train": vet_matrix(P_train).tolist(),
        "Q_train": Q_train.tolist(), "V_train": V_train.tolist(), "Q_test": Q_test.tolist(), "V_test": V_test.tolist(),
        "dqn_train_scores": dqn_scores, "ppo_train_scores": ppo_scores,
        "dqn_best_steps": [a.best_step for a, _, _ in dqn_runs], "ppo_best_steps": [a.best_step for a, _, _ in ppo_runs],
        "deployed": {"dqn_seed": int(np.argmax(dqn_scores)), "ppo_seed": int(np.argmax(ppo_scores))},
        "curves": curves, "heldout": heldout, "heldout_protocol": {"seeds": EVAL_SEEDS, "episodes": EVAL_EPISODES},
        "farms": {
            str(f): {"cows": int(records.loc[records["farm"] == f, "cow_id"].nunique()),
                     "snapshots": int((records["farm"] == f).sum()),
                     "measures": [m for m in MEASURES if coverage.loc[f, f"z_{m}"] > 0.5],
                     "levels": [int(level_counts.loc[f].get(lv, 0)) for lv in range(5)]}
            for f in sorted(records["farm"].unique())
        },
    }
    (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    save_records(records)
    print(pd.DataFrame(heldout).set_index("policy")[METRICS].round(3).to_string())
    print(f"saved to {MODEL_DIR} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
