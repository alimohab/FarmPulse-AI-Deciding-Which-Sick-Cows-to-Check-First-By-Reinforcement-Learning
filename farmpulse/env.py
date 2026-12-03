"""Gymnasium environment: one suspicious cow per episode (notebook section 26)."""
import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from .config import (
    ACTION_COST, ACTION_NAMES, DURATION, EXTRA_MEASURES, GAMMA, HIGH, HORIZON, LEVELS, MEASURES,
    MEDIUM, N_ACTIONS, NORMAL, OBS_DIM, STEP_HOURS, URGENT, VET,
)
from .mdp import step_reward, vet_matrix


def observation(row, level: int, t: int, vets: int) -> np.ndarray:
    onehot = np.zeros(4)
    onehot[level - 1] = 1
    flags = [np.nan_to_num(row[f"x_{k}"]) for k in MEASURES]
    zs = [np.clip(np.nan_to_num(row[f"z_{k}"]) / 6, -1, 1) for k in MEASURES]
    measured = [float(pd.notna(row[f"z_{k}"])) for k in EXTRA_MEASURES]
    return np.concatenate([
        onehot, [row["S"] / 10, row["record"]], flags, zs, measured,
        [t / HORIZON, min(vets, 3) / 3],
    ]).astype(np.float32)


def static_features(df: pd.DataFrame) -> np.ndarray:
    """The snapshot part of ``observation`` for every row at once (same numbers, much faster)."""
    cols = [df["S"].to_numpy(float) / 10, df["record"].to_numpy(float)]
    cols += [np.nan_to_num(df[f"x_{k}"].to_numpy(float)) for k in MEASURES]
    cols += [np.clip(np.nan_to_num(df[f"z_{k}"].to_numpy(float)) / 6, -1, 1) for k in MEASURES]
    cols += [df[f"z_{k}"].notna().to_numpy(float) for k in EXTRA_MEASURES]
    return np.stack(cols, axis=1) if len(df) else np.zeros((0, OBS_DIM - 6))


class Snapshot:
    """A drawn snapshot: its precomputed features, and the full record row on demand."""
    __slots__ = ("pool", "features", "idx", "_row")

    def __init__(self, pool, features, idx):
        self.pool, self.features, self.idx, self._row = pool, features, idx, None

    def row(self):
        if self._row is None:
            self._row = self.pool.iloc[self.idx]
        return self._row

    def __getitem__(self, key):
        return self.row()[key]


class CowCaseEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, P, snapshots, seed=None, start_levels=(MEDIUM, HIGH, URGENT), logger=None):
        super().__init__()
        self.P, self.P_vet = P, vet_matrix(P)
        self.pools = {lv: snapshots[snapshots["level"] == lv].reset_index(drop=True) for lv in range(1, 5)}
        self.features = {lv: static_features(pool) for lv, pool in self.pools.items()}
        self.start_levels = start_levels
        self.rng = np.random.default_rng(seed)
        self.logger = logger
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.episode = -1
        self.trace = []  # 6-hour level path of the current episode, used by the web simulator

    def _snapshot(self):
        pool = self.pools[self.level]
        return Snapshot(pool, self.features[self.level], int(self.rng.integers(len(pool))))

    def _obs(self):
        if not isinstance(self.snap, Snapshot):
            return observation(self.snap, self.level, self.t, self.vets)
        onehot = np.zeros(4)
        onehot[self.level - 1] = 1
        return np.concatenate([
            onehot, self.snap.features[self.snap.idx], [self.t / HORIZON, min(self.vets, 3) / 3],
        ]).astype(np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        self.level = options.get("start_level") or int(self.rng.choice(self.start_levels))
        self.start_level = self.level
        self.t, self.vets, self.episode = 0, 0, self.episode + 1
        self.hours_in = np.zeros(5)
        self.worsened = 0
        self.trace = [self.level]
        self.snap = self._snapshot()
        return self._obs(), {}

    def step(self, action):
        action = int(action)
        level_before = self.level
        reward, disc = -ACTION_COST[action], 1.0
        self.vets += int(action == VET)
        path = []
        for j in range(DURATION[action]):
            M = self.P_vet if (action == VET and j == 0) else self.P
            nxt = int(self.rng.choice(5, p=M[self.level]))
            reward += disc * step_reward(self.level, nxt)
            self.hours_in[self.level] += STEP_HOURS
            self.worsened += int(nxt > self.level)
            disc *= GAMMA
            self.level = nxt
            self.t += 1
            path.append(nxt)
            if self.level == NORMAL or self.t >= HORIZON:
                break
        self.trace += path
        terminated = self.level == NORMAL
        truncated = (not terminated) and self.t >= HORIZON
        if self.logger is not None:
            self.logger.append({
                "episode": self.episode, "hour": (self.t - j - 1) * STEP_HOURS,
                "state": LEVELS[level_before], "action": ACTION_NAMES[action],
                "next_state": LEVELS[self.level], "reward": round(reward, 3),
            })
        if not terminated:
            self.snap = self._snapshot()
        obs = self._obs() if not terminated else np.zeros(OBS_DIM, dtype=np.float32)
        info = {"discount": disc, "path": path}
        if terminated or truncated:
            info["episode_stats"] = {
                "start": LEVELS[self.start_level], "recovered": int(terminated),
                "hours_to_end": self.t * STEP_HOURS, "vet_calls": self.vets,
                "hours_high": self.hours_in[HIGH], "hours_urgent": self.hours_in[URGENT],
                "worsened": self.worsened,
            }
        return obs, float(reward), terminated, truncated, info
