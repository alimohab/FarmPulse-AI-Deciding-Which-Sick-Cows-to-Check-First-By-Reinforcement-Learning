"""Transition function, reward function and exact value iteration (notebook sections 20-25)."""
import numpy as np
import pandas as pd

from .config import ACTION_COST, DURATION, GAMMA, NORMAL, STEP_HOURS, VET, VET_EFFECT, WELFARE_COST


def transition_matrix(df: pd.DataFrame) -> np.ndarray:
    df = df.sort_values(["cow_id", "ts"])
    nxt = df.groupby("cow_id")["level"].shift(-1)
    gap = (df.groupby("cow_id")["ts"].shift(-1) - df["ts"]) / pd.Timedelta(hours=STEP_HOURS)
    ok = gap == 1
    counts = np.full((5, 5), 0.5)
    np.add.at(counts, (df.loc[ok, "level"].values.astype(int), nxt[ok].astype(int).values), 1)
    return counts / counts.sum(axis=1, keepdims=True)


def vet_matrix(P: np.ndarray) -> np.ndarray:
    M = P.copy()
    for s in range(1, 5):
        down = np.zeros(5)
        down[s - 1] = 1
        M[s] = VET_EFFECT[s] * down + (1 - VET_EFFECT[s]) * P[s]
    return M


def step_reward(level: int, next_level: int) -> float:
    return float(np.sign(level - next_level)) + WELFARE_COST[level]


def decision_model(P):
    R = np.zeros((5, 3))
    T = np.zeros((5, 3, 5))
    G = np.zeros((5, 3))
    for a in range(3):
        for s in range(1, 5):
            dist = np.zeros(5)
            dist[s] = 1.0
            total, disc = -ACTION_COST[a], 1.0
            for j in range(DURATION[a]):
                M = vet_matrix(P) if (a == VET and j == 0) else P
                expected = sum(dist[x] * M[x, y] * step_reward(x, y) for x in range(1, 5) for y in range(5))
                nxt = np.zeros(5)
                nxt[NORMAL] = dist[NORMAL]
                for x in range(1, 5):
                    nxt += dist[x] * M[x]
                total += disc * expected
                disc *= GAMMA
                dist = nxt
            R[s, a], T[s, a], G[s, a] = total, dist, disc
    return R, T, G


def value_iteration(P, tol=1e-10):
    R, T, G = decision_model(P)
    V = np.zeros(5)
    Q = np.zeros((5, 3))
    for _ in range(10_000):
        Q = R + G * (T @ V)
        Q[NORMAL] = 0.0
        V_new = Q.max(axis=1)
        if np.max(np.abs(V_new - V)) < tol:
            break
        V = V_new
    return Q, V
