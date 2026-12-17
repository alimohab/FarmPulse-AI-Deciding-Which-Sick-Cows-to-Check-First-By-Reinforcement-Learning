"""Checks of the exact solver, the fast simulator and the gym wrapper. Run with ``python test_baselines.py`` or ``pytest``."""
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from farm import balanced_train_starts, load, rule_table  # noqa: E402
from oracle import Solver  # noqa: E402
from robustness import simulate  # noqa: E402
from run_baselines import play  # noqa: E402

MIXED = [3, 3, 3, 1, 0, 2, 2, 3, 0, 3, 1, 0, 0, 0, 0]        # uses every action
METRICS = ["Return", "Vet calls", "Checks"]


def notebook_runs(table):
    farm = load()
    runs = [farm.core.evaluate(farm.sim, farm.core.table_policy(table), [farm.starts["test"]], 1000, seed=s) for s in range(1000, 1020)]
    return np.array([[r[m] for m in METRICS] for r in runs])


def solve(table):
    solver = Solver(load())
    return solver.solve(None if table is None else solver.table_probs(table))[0]


def test_exact_and_fast_match_the_notebooks_simulator():
    """Within 4.5 standard errors, so correct code practically never fails."""
    farm = load()
    solver, test = Solver(farm), farm.starts["test"]
    starts = test[np.random.default_rng(1).integers(len(test), size=100_000)]
    tables = [rule_table(farm.core), [0] * 15, MIXED]
    with ProcessPoolExecutor(6) as pool:
        values, runs = list(pool.map(solve, tables)), list(pool.map(notebook_runs, tables))
    for table, value, x in zip(tables, values, runs):
        exact, fast = solver.score(value), simulate(farm.core, farm.P, farm.P_normal, table, starts, farm.sim.vet_effect)
        for i, m in enumerate(METRICS):
            error = 4.5 * x[:, i].std(ddof=1) / np.sqrt(len(x)) + 1e-9
            assert abs(x[:, i].mean() - fast[m]) < error, (table, m, x[:, i].mean(), fast[m], error)
            if m == "Return":
                assert abs(x[:, i].mean() - exact) < error, (table, x[:, i].mean(), exact, error)


def test_nothing_beats_the_best():
    """From every start state, no policy may have a higher exact value than value iteration."""
    farm = load()
    tables = [rule_table(farm.core), [3] * 15, MIXED, *{tuple(t) for g in farm.agents.values() for t in g}]
    with ProcessPoolExecutor(8) as pool:
        best, *others = pool.map(solve, [None, *tables])
    for table, value in zip(tables, others):
        assert (value <= best + 1e-8).all(), table


def test_play_is_the_notebooks_evaluate():
    farm = load()
    table = rule_table(farm.core)
    mine = play(farm, lambda level, age, load_: table[farm.core.state_id(level, age)], 100, 300)
    theirs = farm.core.evaluate(farm.sim, farm.core.rule_action, [farm.starts["test"]], 300, seed=100)
    assert all(abs(mine[m] - theirs[m]) < 1e-12 for m in mine)


def test_gym_env_plays_the_same_cases():
    """The wrapper must give the same returns as the notebooks' evaluate(), case by case."""
    try:
        from stable_baselines3.common.env_checker import check_env
    except ImportError:
        print("stable-baselines3 is not installed: gym test skipped")
        return
    from sb3_dqn import FarmEnv
    farm = load()
    check_env(FarmEnv(farm, balanced_train_starts(farm)))
    table, starts = rule_table(farm.core), [farm.starts["test"]]
    env, scores = FarmEnv(farm, starts), []
    obs, _ = env.reset(seed=100)
    for _ in range(300):
        total, discount, done = 0.0, 1.0, False
        while not done:
            obs, reward, done, _, info = env.step(table[obs])
            total, discount = total + discount * reward, discount * info["discount"]
        scores.append(total)
        obs, _ = env.reset()
    expected = farm.core.evaluate(farm.sim, farm.core.table_policy(table), starts, 300, seed=100)["Return"]
    assert abs(np.mean(scores) - expected) < 1e-12


def test_sb3_uses_the_discount_of_each_decision():
    """SB3's training batches must carry gamma^k of the decision they hold."""
    try:
        from sb3_dqn import make_model
    except ImportError:
        print("stable-baselines3 is not installed: discount test skipped")
        return
    farm = load()
    model = make_model(farm, seed=0)
    model.learn(600)
    hours = np.log(model.replay_buffer.sample(256).discounts.numpy().ravel()) / np.log(farm.core.GAMMA)
    assert np.allclose(hours, hours.round(), atol=1e-2)               # 32-bit floats: 1 hour reads 0.999999
    assert {6, 12, 24} <= set(hours.round()) and hours.min() > 0.99   # a decision may last over 24 h in version 4


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    print("all tests passed")
