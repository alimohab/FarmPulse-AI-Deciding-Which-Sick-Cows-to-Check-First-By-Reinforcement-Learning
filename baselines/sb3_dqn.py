"""Sanity check of the team's NumPy Double DQN: train Stable Baselines3's DQN in the same simulator.

    python sb3_dqn.py            training seeds 0, 1, 2 -> results/sb3_dqn.json

SB3's DQN is NOT a Double DQN: its target takes the max of the target network, where the team's agent picks the
action with the online network and scores it with the target network. Everything else is set to the notebook's values.
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor

import gymnasium as gym
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback

from farm import RESULTS, TRAIN_SEEDS, balanced_train_starts, load

STEPS, EVAL_EVERY, VAL_EPISODES = 60_000, 2_500, 1_000      # as in the Double DQN notebook


class FarmEnv(gym.Env):
    """One sick case. Observation: one of the 15 states (level x case age). Action: vet, or check in 6 / 12 / 24 h.
    Urgent cows always get the vet: the simulator replaces any other action."""

    def __init__(self, farm, starts):
        self.core, self.sim, self.starts = farm.core, farm.sim, starts
        self.observation_space = gym.spaces.Discrete(self.core.N_STATES)
        self.action_space = gym.spaces.Discrete(self.core.N_ACTIONS)

    def _obs(self):
        level, age = self.cow[:2]
        return self.core.state_id(level, age) if level > self.core.NORMAL else 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.cow = self.core.sample_start(self.starts, self.np_random)      # level, age, load, hours simulated
        return self._obs(), {}

    def step(self, action):
        *self.cow, reward, discount = self.sim.step(*self.cow, int(action), self.np_random)
        # the notebooks treat the 14-day limit as an end too, so it is not a truncation here
        ended = self.cow[0] == self.core.NORMAL or self.cow[3] >= self.core.HORIZON
        return self._obs(), float(reward), bool(ended), False, {"discount": float(discount)}


class DecisionBuffer(ReplayBuffer):
    """A decision lasts k hours, so its discount is gamma^k, not one fixed gamma. SB3's DQN uses the `discounts` of a
    batch when the buffer gives them."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.n_envs == 1
        self.discount = np.zeros(self.buffer_size, dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done, infos):
        self.discount[self.pos] = infos[0]["discount"]
        super().add(obs, next_obs, action, reward, done, infos)

    def _get_samples(self, batch_inds, env=None):
        return super()._get_samples(batch_inds, env)._replace(
            discounts=self.to_torch(self.discount[batch_inds].reshape(-1, 1)))


class KeepBest(BaseCallback):
    """Every 2,500 decisions, score the greedy policy on the validation cows and keep the best one."""

    def __init__(self, farm):
        super().__init__()
        self.farm, self.best = farm, (-np.inf, None, 0)

    def _on_step(self):
        if self.num_timesteps % EVAL_EVERY == 0:
            core, table = self.farm.core, greedy_table(self.model)
            score = core.evaluate(self.farm.sim, core.table_policy(table), [self.farm.starts["val"]], VAL_EPISODES)["Return"]
            if score > self.best[0]:
                self.best = (score, table, self.num_timesteps)
        return True


def greedy_table(model):
    table = model.predict(np.arange(15), deterministic=True)[0]
    table[12:] = 0                                          # Urgent: the vet call is forced
    return [int(a) for a in table]


def make_model(farm, seed):
    return DQN("MlpPolicy", FarmEnv(farm, balanced_train_starts(farm)), seed=seed, device="cpu",
               gamma=farm.core.GAMMA, learning_rate=1e-3, batch_size=128, buffer_size=50_000, learning_starts=1_000,
               train_freq=1, gradient_steps=1, target_update_interval=500, exploration_fraction=0.6,
               exploration_initial_eps=1.0, exploration_final_eps=0.05, policy_kwargs={"net_arch": [64, 64]},
               replay_buffer_class=DecisionBuffer)


def train(seed):
    torch.set_num_threads(1)
    farm, start = load(), time.time()
    model = make_model(farm, seed)
    keep = KeepBest(farm)
    model.learn(STEPS, callback=keep)
    print(f"seed {seed}: validation return {keep.best[0]:.3f} at step {keep.best[2]:,}, {time.time() - start:.0f} s", flush=True)
    return {"seed": seed, "val_return": keep.best[0], "best_step": keep.best[2], "table": keep.best[1]}


if __name__ == "__main__":
    with ProcessPoolExecutor(len(TRAIN_SEEDS)) as pool:
        runs = list(pool.map(train, TRAIN_SEEDS))
    RESULTS.mkdir(exist_ok=True)
    out = {"stable_baselines3": stable_baselines3.__version__, "steps": STEPS, "double_dqn": False, "runs": runs}
    (RESULTS / "sb3_dqn.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
