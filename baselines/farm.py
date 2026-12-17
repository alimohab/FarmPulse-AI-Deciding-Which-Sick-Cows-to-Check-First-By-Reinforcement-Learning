"""Loads version 4 of the project from the zips in New-outputs/v4/: the simulator, the start states and the trained
agents. The code in the zips is what the notebooks ran, so nothing is re-implemented.
"""
import io
import types
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / "results"
AGENTS = {"ppo": "PPO", "qlearning": "Q-learning", "dqn": "Double DQN"}
TRAIN_SEEDS = [0, 1, 2]                          # the seeds saved by the notebooks
EVAL_SEEDS = [100 + i for i in range(10)]        # 100 is the notebooks' test seed
EPISODES = 2000                                  # cases per evaluation seed, as in the notebooks


@dataclass
class Farm:
    core: types.ModuleType      # simulator, constants, evaluate(), DQN code
    sim: object
    P: np.ndarray               # P(next level | level, illness load group, age group)
    P_normal: np.ndarray        # the same after the k-th Normal hour in a row, by load group
    starts: dict                # "train", "val", "test": rows of (level, age, load)
    agents: dict                # name -> one table (simulator action for each of the 15 states) per seed


def _read(algo, name):
    with zipfile.ZipFile(ROOT / "New-outputs" / "v4" / f"farmpulse_{algo}_outputs.zip") as z:
        return z.read(f"outputs_{algo}/{name}")


def _module(algo):
    module = types.ModuleType(f"farmpulse_{algo}")
    exec(compile(_read(algo, f"docker/farmpulse_{algo}.py").decode("utf-8"), module.__name__, "exec"), module.__dict__)
    return module


def _agent_table(algo, module, seed):
    blob = io.BytesIO(_read(algo, f"models/farmpulse_{algo}_seed{seed}.npz"))
    table = module.greedy_table(module.load_dqn(blob)) if algo == "dqn" else module.model_policy(module.load_model(blob))
    return [int(a) for a in table]


@lru_cache(maxsize=1)
def load():
    modules = {algo: _module(algo) for algo in AGENTS}
    core = modules["dqn"]
    data = np.load(io.BytesIO(_read("dqn", "models/farmpulse_simulator.npz")))
    return Farm(core, core.FarmSim(data["P"], float(data["vet_effect"]), data["P_normal"]), data["P"], data["P_normal"],
                {k: data[f"{k}_starts"] for k in ("train", "val", "test")},
                {AGENTS[a]: [_agent_table(a, m, s) for s in TRAIN_SEEDS] for a, m in modules.items()})


def rule_table(core):
    return [core.CHECK_24] * 3 + [core.rule_action(s // 3) for s in range(3, 15)]


def balanced_train_starts(farm):
    """The notebooks' training starts: each level x age state is drawn equally often."""
    rows = farm.starts["train"]
    state = rows[:, 0].astype(int) * 3 + np.digitize(rows[:, 1], farm.core.AGE_EDGES)
    return [rows[state == s] for s in np.unique(state)]
