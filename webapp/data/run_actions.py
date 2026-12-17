"""Train one algorithm (ppo | qlearning | dqn) with 2 or 4 actions on 10 seeds, using the code
cells of the team's notebooks unchanged.

2 actions: call the vet, or monitor at the level's interval.
4 actions: call the vet, or check in 6 / 12 / 24 hours.
The DQN notebook only has 4 actions; its 2-action version is made here by shrinking the output layer
and mapping "monitor" to the level's interval inside a wrapper around the same simulator.
"""
import json
import os
import sys

algo, n_choices = sys.argv[1], int(sys.argv[2])
os.environ["FARMPULSE_INPUT"] = "/input"
os.environ["FARMPULSE_WORK"] = f"/tmp/{algo}{n_choices}"
os.environ["MPLBACKEND"] = "Agg"
SEEDS = range(10)

nb = json.load(open(f"/notebooks/{[f for f in os.listdir('/notebooks') if f.startswith(f'farmpulse-{algo} ')][0]}", encoding="utf-8"))
ns = {"__name__": "notebook", "display": lambda *a, **k: None}
# settings, shared code, data, transition function, start states, training functions
for i in (2, 4, 6, 10, 12, 16):
    src = "".join(nb["cells"][i]["source"])
    src = "\n".join(line for line in src.splitlines() if not line.startswith("runs = "))
    exec(compile(src, f"{algo}-cell{i}", "exec"), ns)

sim, test_starts, evaluate = ns["sim"], ns["test_starts"], ns["evaluate"]
rule_action, table_policy, VET, URGENT = ns["rule_action"], ns["table_policy"], ns["VET"], ns["URGENT"]
train_sim = sim

if algo == "dqn" and n_choices == 2:
    module = sys.modules["farmpulse_dqn"]
    module.N_ACTIONS = ns["N_ACTIONS"] = 2
    module.ALLOWED = module.ALLOWED[:, :2]

    class TwoChoiceSim:
        def step(self, level, *rest):      # rest: age, illness load (version 4 only), elapsed, action, rng
            *cow, action, rng = rest
            if action != VET:
                action = rule_action(level)
            return sim.step(level, *cow, action, rng)

    train_sim = TwoChoiceSim()


def train(seed):
    """Returns the simulator action for each of the 15 states."""
    if algo == "ppo":
        run = ns["train_ppo"](seed, sim, n_choices=n_choices, verbose=False)
        return ns["ppo_policy"](run["best"], n_choices)
    if algo == "qlearning":
        run = ns["train_td"](seed, sim, n_choices=n_choices, verbose=False)
        return ns["q_policy"](run["best"])
    run = ns["train_dqn"](seed, train_sim, verbose=False)
    choices = ns["greedy_table"](run["best"])
    if n_choices == 4:
        return choices
    return [VET if c == 0 else rule_action(s // 3) if s >= 3 else int(c) for s, c in enumerate(choices)]


out = []
for seed in SEEDS:
    table = [int(a) for a in train(seed)]
    policy = table_policy(table)
    out.append({
        "seed": seed,
        "table": table,
        "shared": evaluate(sim, policy, test_starts, 2000, seed=100),       # the notebooks' test scenarios
        "paired": evaluate(sim, policy, test_starts, 2000, seed=100 + seed),
        "rule_paired": evaluate(sim, rule_action, test_starts, 2000, seed=100 + seed),
    })
    print(f"{algo} {n_choices} actions, seed {seed}: return {out[-1]['shared']['Return']:.4f}", flush=True)
json.dump(out, open(f"/work/{algo}_{n_choices}.json", "w"), indent=1)
