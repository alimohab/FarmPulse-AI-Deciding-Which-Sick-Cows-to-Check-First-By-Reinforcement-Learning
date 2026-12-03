import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from farmpulse.config import (
    BEHAVIOUR_MEASURES, HIGH, LAMBDA, LOW, MEASURES, MEDIUM, MONITOR_6H, NORMAL, OBS_DIM, TEST_FARMS, TRAIN_FARMS,
    URGENT, VET,
)
from farmpulse.data import add_levels, score_to_level, synthetic_records
from farmpulse.env import CowCaseEnv
from farmpulse.guard import SafetyGuard
from farmpulse.mdp import step_reward, transition_matrix, value_iteration, vet_matrix
from farmpulse.policies import R1Policy, evaluate


@pytest.fixture(scope="module")
def records():
    return add_levels(synthetic_records(seed=1))


def test_levels_cutoffs():
    assert list(score_to_level(np.array([0, 0.99, 1, 2.99, 3, 5.99, 6, 7.99, 8, 10]))) == \
        [NORMAL, NORMAL, LOW, LOW, MEDIUM, MEDIUM, HIGH, HIGH, URGENT, URGENT]


def test_weights_sum_to_one():
    assert sum(LAMBDA.values()) == pytest.approx(1.0)
    assert set(LAMBDA) == set(MEASURES)


def test_every_farm_has_all_five_behaviours(records):
    assert BEHAVIOUR_MEASURES == ["walking", "eating", "lying", "drinking", "standing"]
    coverage = records.groupby("farm")[[f"z_{m}" for m in BEHAVIOUR_MEASURES]].apply(lambda d: d.notna().mean())
    assert (coverage == 1.0).all().all()


def test_severity_rescales_missing_measures():
    row = {"record": 1.0}
    for k in MEASURES:
        row[f"z_{k}"] = np.nan
    row.update({"z_walking": -3.0, "z_eating": -3.0, "z_lying": 3.0})
    scored = add_levels(pd.DataFrame([row]))
    assert scored["S"].iloc[0] == pytest.approx(10.0)
    assert scored["level"].iloc[0] == URGENT


def test_transition_rows_sum_to_one(records):
    P = transition_matrix(records[records["farm"].isin(TRAIN_FARMS)])
    assert np.allclose(P.sum(axis=1), 1)
    assert np.allclose(vet_matrix(P).sum(axis=1), 1)


def test_reward_signs():
    assert step_reward(URGENT, HIGH) == pytest.approx(1 - 1.0)
    assert step_reward(LOW, MEDIUM) == pytest.approx(-1)
    assert step_reward(MEDIUM, MEDIUM) == pytest.approx(-0.15)


def test_env_and_value_iteration(records):
    train = records[records["farm"].isin(TRAIN_FARMS)]
    P = transition_matrix(train)
    Q, V = value_iteration(P)
    assert Q.shape == (5, 3) and V[NORMAL] == 0
    env = CowCaseEnv(P, train, seed=0)
    obs, _ = env.reset()
    assert obs.shape == (OBS_DIM,)
    res = evaluate(P, train, R1Policy(), [1], 20)
    assert len(res) == 20 and res["hours_to_end"].max() <= 168


def test_guard_puts_sickest_first():
    props = pd.DataFrame({"cow_id": list("abc"), "level": [HIGH, URGENT, URGENT], "proposed_action": [VET] * 3,
                          "vet_advantage": [0.9, 0.1, 0.2]})
    out = SafetyGuard(vet_limit=2).review(props)
    assert set(out.loc[out["final_action"] == VET, "cow_id"]) == {"b", "c"}


def test_guard_caps_vet_calls():
    props = pd.DataFrame({"cow_id": list("abcd"), "proposed_action": [VET] * 4, "vet_advantage": [0.1, 0.9, 0.5, 0.2]})
    out = SafetyGuard(vet_limit=2).review(props)
    assert set(out.loc[out["final_action"] == VET, "cow_id"]) == {"b", "c"}
    assert (out.loc[out["final_action"] != VET, "final_action"] == MONITOR_6H).all()


def test_api_end_to_end():
    from app.main import app
    with TestClient(app) as client:
        meta = client.get("/api/meta").json()
        assert len(meta["P_train"]) == 5 and meta["policies"]
        herd = client.post("/api/herd", json={"policy": meta["policies"][0]["key"], "size": 6, "seed": 3}).json()
        assert len(herd["cows"]) == 6
        herd = client.post(f"/api/herd/{herd['id']}/step", json={"steps": 12, "overrides": {"0": 0}}).json()
        assert herd["stats"]["tick"] == 12 and herd["stats"]["decisions"] >= 6
        r = client.post("/api/assess", json={"record": True, "values": {"eating": 3.0, "walking": 1.5, "lying": 15}}).json()
        assert r["state"] in ("High", "Urgent") and r["recommendations"]
        assert client.post("/api/compare", json={"episodes": 10, "seeds": 1, "policies": ["r1"]}).status_code == 200


def test_saved_system_evaluates_reproducibly():
    from farmpulse.artifacts import available, load_artifacts
    from farmpulse.evaluate import deterministic
    if not available():
        pytest.skip("no saved models")
    deterministic()
    art = load_artifacts()
    assert art.test["farm"].isin(TEST_FARMS).all()
    a = evaluate(art.P_test, art.test, art.dqn, [1000], 30)
    b = evaluate(art.P_test, art.test, art.dqn, [1000], 30)
    pd.testing.assert_frame_equal(a, b)
