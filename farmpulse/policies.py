"""Non-RL baselines and the evaluation loop (notebook section 28-29)."""
import numpy as np
import pandas as pd

from .config import LOW, HIGH, MEDIUM, MONITOR_24H, MONITOR_6H, N_ACTIONS, SEED, URGENT, VET
from .env import CowCaseEnv

METRICS = ["return", "recovered", "hours_to_end", "vet_calls", "hours_high", "hours_urgent", "worsened"]


def level_of(obs):
    return int(np.argmax(obs[:4])) + 1


class R1Policy:
    rule = {LOW: MONITOR_24H, MEDIUM: MONITOR_6H, HIGH: MONITOR_6H, URGENT: VET}

    def act(self, obs):
        return self.rule[level_of(obs)]


class ConstantPolicy:
    def __init__(self, action):
        self.action = action

    def act(self, obs):
        return self.action


class RandomPolicy:
    def __init__(self, seed=SEED):
        self.rng = np.random.default_rng(seed)

    def act(self, obs):
        return int(self.rng.integers(N_ACTIONS))


class TablePolicy:
    def __init__(self, Q):
        self.best = Q.argmax(axis=1)

    def act(self, obs):
        return int(self.best[level_of(obs)])


def run_episode(env, policy, start_level=None):
    obs, _ = env.reset(options={"start_level": start_level} if start_level else None)
    total, disc, done = 0.0, 1.0, False
    while not done:
        obs, r, term, trunc, info = env.step(policy.act(obs))
        total += disc * r
        disc *= info["discount"]
        done = term or trunc
    return {"return": total, **info["episode_stats"]}


def evaluate(P, snapshots, policy, seeds, episodes, logger=None):
    rows = []
    for seed in seeds:
        env = CowCaseEnv(P, snapshots, seed=seed, logger=logger)
        for _ in range(episodes):
            rows.append({"seed": seed, **run_episode(env, policy)})
    return pd.DataFrame(rows)
