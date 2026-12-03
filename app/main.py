"""FarmPulse cow simulator: FastAPI backend.

Serves the single-page simulator in ``app/static`` and a JSON API on top of the
``farmpulse`` package. Everything the RL agents do here is the notebook's code: the
herd is a set of ``CowCaseEnv`` episodes run side by side on a shared 6-hour clock,
and the safety guard reviews every round of decisions together.
"""
from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from farmpulse.config import (
    ACTION_NAMES, DAILY_VET_LIMIT, DURATION, HORIZON, LEVELS, MEASURES, MODEL_DIR, MONITOR_24H, MONITOR_6H,
    NORMAL, STEP_HOURS, TEST_FARMS, TRAIN_FARMS, URGENT, VET, MEDIUM, HIGH,
)
from farmpulse.artifacts import available as artifacts_available, read_records
from farmpulse.data import BASELINE, SPREAD, UNITS, add_levels, load_records
from farmpulse.env import CowCaseEnv, observation
from farmpulse.guard import SafetyGuard
from farmpulse.mdp import transition_matrix, value_iteration, vet_matrix
from farmpulse.policies import METRICS, ConstantPolicy, R1Policy, RandomPolicy, TablePolicy, evaluate, level_of

STATIC = Path(__file__).parent / "static"


# ---------------------------------------------------------------- model state
class Model:
    def __init__(self):
        if artifacts_available():  # the saved system: same records and weights as `farmpulse.evaluate`
            self.meta = json.loads((MODEL_DIR / "meta.json").read_text())
            self.records = read_records()
        else:  # no trained artefacts yet: still run with the exact planner and the rule baselines
            self.records, source = load_records()
            self.meta = {"source": source, "trained_at": None, "heldout": [], "curves": {}}
        self.train = self.records[self.records["farm"].isin(TRAIN_FARMS)]
        self.test = self.records[self.records["farm"].isin(TEST_FARMS)]
        self.P = {"train": transition_matrix(self.train), "test": transition_matrix(self.test)}
        self.Q = {k: value_iteration(P)[0] for k, P in self.P.items()}
        self.policies = {
            "vi": ("Value iteration (exact planner)", TablePolicy(self.Q["train"])),
            "r1": ("R1 fixed rule", R1Policy()),
            "always_vet": ("Always call vet", ConstantPolicy(VET)),
            "never_vet": ("Never call vet", ConstantPolicy(MONITOR_24H)),
            "random": ("Random", RandomPolicy()),
        }
        try:
            from farmpulse.agents import load_dqn, load_ppo
            if (MODEL_DIR / "double_dqn.pt").exists():
                self.policies = {"dqn": ("Double DQN (deployed)", load_dqn(MODEL_DIR / "double_dqn.pt")), **self.policies}
            if (MODEL_DIR / "ppo.pt").exists():
                items = list(self.policies.items())
                items.insert(1, ("ppo", ("PPO", load_ppo(MODEL_DIR / "ppo.pt"))))
                self.policies = dict(items)
        except ImportError:  # torch not installed
            pass

    def snapshots(self, pool):
        return self.train if pool == "train" else self.test

    def action_values(self, key, obs):
        """Scores for the three actions, used for display and for the guard's vet ranking."""
        pol = self.policies[key][1]
        if hasattr(pol, "q_values"):
            return [float(v) for v in pol.q_values(obs)], "Q-value"
        if hasattr(pol, "probs"):
            return [float(v) for v in pol.probs(obs)], "probability"
        return [float(v) for v in self.Q["train"][level_of(obs)]], "Q-value (planner)"


MODEL: Model | None = None


def model() -> Model:
    global MODEL
    if MODEL is None:
        MODEL = Model()
    return MODEL


@asynccontextmanager
async def lifespan(_app):
    model()  # load records, matrices and agents once, before serving
    yield


app = FastAPI(title="FarmPulse cow simulator", version="1.0", lifespan=lifespan)


# ---------------------------------------------------------------- helpers
def clean(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    if isinstance(v, (np.floating, float)):
        return round(float(v), 3)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def snapshot_view(row):
    return {
        "S": clean(row["S"]), "record": int(row["record"]),
        "measures": [{
            "name": k, "unit": UNITS[k], "value": clean(row[k]), "z": clean(row[f"z_{k}"]),
            "flag": None if pd.isna(row[f"x_{k}"]) else int(row[f"x_{k}"]),
        } for k in MEASURES],
    }


# ---------------------------------------------------------------- herd simulation
COW_NAMES = ["Daisy", "Bella", "Clover", "Buttercup", "Rosie", "Maple", "Hazel", "Willow", "Poppy", "Luna",
             "Ginger", "Mabel", "Pearl", "Olive", "Ruby", "Hattie", "Bluebell", "Fern", "Juniper", "Marigold",
             "Nutmeg", "Peaches", "Saffron", "Tilly", "Violet", "Winnie", "Acorn", "Biscuit", "Cocoa", "Dot"]


class Cow:
    def __init__(self, sim, slot):
        self.sim, self.slot = sim, slot
        sim.case_counter += 1
        self.case = sim.case_counter
        self.name = COW_NAMES[(self.case - 1) % len(COW_NAMES)]
        if self.case > len(COW_NAMES):
            self.name += f" {(self.case - 1) // len(COW_NAMES) + 1}"
        self.env = CowCaseEnv(sim.P, sim.snaps, seed=int(sim.rng.integers(1 << 31)))
        self.obs, _ = self.env.reset()
        self.level = self.env.level
        self.view = snapshot_view(self.env.snap)
        self.history = [self.level]
        self.pending, self.action, self.done, self.outcome = [], None, False, None
        self.ret, self.disc, self.vets, self.finished_tick = 0.0, 1.0, 0, None
        self.values, self.value_kind, self.decisions = None, None, []
        self.admitted = sim.tick
        self.values, self.value_kind = model().action_values(sim.policy, self.obs)

    def due(self):
        return not self.done and not self.pending

    def to_json(self):
        return {
            "slot": self.slot, "case": self.case, "name": self.name, "level": self.level,
            "state": LEVELS[self.level], "history": self.history, "done": self.done, "outcome": self.outcome,
            "action": self.action, "action_name": ACTION_NAMES.get(self.action) if self.action is not None else None,
            "hours_left": len(self.pending) * STEP_HOURS, "hours_in_case": self.env.t * STEP_HOURS,
            "return": round(self.ret, 3), "vet_calls": self.vets, "snapshot": self.view,
            "values": self.values, "value_kind": self.value_kind, "decisions": self.decisions[-8:],
        }


class HerdSim:
    def __init__(self, policy, pool, size, vet_limit, continuous, seed):
        m = model()
        self.id = uuid.uuid4().hex[:12]
        self.policy, self.pool, self.vet_limit, self.continuous = policy, pool, vet_limit, continuous
        self.rng = np.random.default_rng(seed)
        self.P, self.snaps = m.P[pool], m.snapshots(pool)
        self.tick, self.case_counter = 0, 0
        self.cows = []
        self.cows = [Cow(self, i) for i in range(size)]
        self.completed, self.events = [], []
        self.totals = {"vet_calls": 0, "guard_changed": 0, "decisions": 0}
        self.touched = time.time()

    def log(self, text, kind="info", cow=None):
        self.events.append({"tick": self.tick, "hour": self.tick * STEP_HOURS, "text": text, "kind": kind, "cow": cow})
        self.events = self.events[-200:]

    def step(self, overrides: dict[int, int]):
        m = model()
        self.tick += 1
        # 1. replace finished cases after they have been shown for a while
        if self.continuous:
            for i, cow in enumerate(self.cows):
                if cow.done and self.tick - cow.finished_tick >= 2:
                    self.cows[i] = Cow(self, i)
                    self.log(f"{self.cows[i].name} flagged in {LEVELS[self.cows[i].level]}", "new", i)
        # 2. every cow whose last action has run its course gets a new decision
        due = [c for c in self.cows if c.due()]
        proposals = []
        for c in due:
            values, kind = m.action_values(self.policy, c.obs)
            c.values, c.value_kind = values, kind
            proposed = int(overrides[c.slot]) if c.slot in overrides else m.policies[self.policy][1].act(c.obs)
            q = m.Q["train"][c.level]  # planner Q ranks vet calls when the agent has no Q-values
            adv = values[VET] - max(values[MONITOR_6H], values[MONITOR_24H]) if "Q-value" in kind \
                else float(q[VET] - max(q[MONITOR_6H], q[MONITOR_24H]))
            proposals.append({"cow_id": c.slot, "level": c.level, "proposed_action": proposed, "vet_advantage": adv,
                              "human": c.slot in overrides})
        if proposals:
            df = pd.DataFrame(proposals)
            human = df[df["human"]].assign(final_action=lambda d: d["proposed_action"], guard_changed=False)
            ai = df[~df["human"]]
            vet_left = max(self.vet_limit - int((human["final_action"] == VET).sum()), 0)
            reviewed = SafetyGuard(vet_limit=vet_left).review(ai) if len(ai) else ai.assign(final_action=[], guard_changed=[])
            decided = pd.concat([human, reviewed])
            for _, row in decided.iterrows():
                c = self.cows[int(row["cow_id"])]
                a, proposed = int(row["final_action"]), int(row["proposed_action"])
                level_before = c.level
                c.obs, r, term, trunc, info = c.env.step(a)
                c.ret += c.disc * r
                c.disc *= info["discount"]
                c.pending = list(info["path"])
                c.action = a
                c.vets += int(a == VET)
                c.done_after = term or trunc
                c.term = term
                c.decisions.append({"hour": self.tick * STEP_HOURS, "state": LEVELS[level_before],
                                    "proposed": ACTION_NAMES[proposed], "action": ACTION_NAMES[a],
                                    "guard_changed": bool(row["guard_changed"]), "human": bool(row["human"]),
                                    "reward": round(r, 3)})
                self.totals["vet_calls"] += int(a == VET)
                self.totals["decisions"] += 1
                self.totals["guard_changed"] += int(bool(row["guard_changed"]))
                who = "you" if row["human"] else "agent"
                if row["guard_changed"]:
                    self.log(f"{c.name} ({LEVELS[level_before]}): agent asked for {ACTION_NAMES[proposed]}, "
                             f"guard changed it to {ACTION_NAMES[a]} (vet limit, sicker cows first)", "guard", c.slot)
                else:
                    self.log(f"{c.name} ({LEVELS[level_before]}): {who} chose {ACTION_NAMES[a]}",
                             "vet" if a == VET else "action", c.slot)
        # 3. advance every running case by one 6-hour step
        for c in self.cows:
            if c.done or not c.pending:
                continue
            c.level = c.pending.pop(0)
            c.history.append(c.level)
            if c.pending:  # between decisions: show a real snapshot of the current state
                if c.level != NORMAL:
                    pool = c.env.pools[c.level]
                    c.view = snapshot_view(pool.iloc[int(self.rng.integers(len(pool)))])
            else:
                if c.level != NORMAL:
                    c.view = snapshot_view(c.env.snap)
                if c.done_after:
                    c.done, c.finished_tick = True, self.tick
                    c.outcome = "recovered" if c.term else "7 days, not recovered"
                    c.action = None
                    self.completed.append({"case": c.case, "name": c.name, "recovered": int(c.term),
                                           "return": c.ret, "hours": c.env.t * STEP_HOURS, "vet_calls": c.vets,
                                           "hours_urgent": float(c.env.hours_in[URGENT])})
                    self.log(f"{c.name}: {c.outcome} after {c.env.t * STEP_HOURS} h", "done" if c.term else "bad", c.slot)
            if c.level == NORMAL:
                c.view = {"S": 0.0, "record": 0, "measures": []}

    def to_json(self):
        done = self.completed
        stats = {
            "tick": self.tick, "hour": self.tick * STEP_HOURS, "day": self.tick * STEP_HOURS // 24 + 1,
            "cases_done": len(done), "recovered": sum(d["recovered"] for d in done),
            "mean_return": round(float(np.mean([d["return"] for d in done])), 3) if done else None,
            "mean_hours": round(float(np.mean([d["hours"] for d in done])), 1) if done else None,
            "active": sum(not c.done for c in self.cows),
            "by_level": [sum(c.level == lv and not c.done for c in self.cows) for lv in range(5)],
            **self.totals,
        }
        return {"id": self.id, "policy": self.policy, "pool": self.pool, "vet_limit": self.vet_limit,
                "continuous": self.continuous, "stats": stats, "cows": [c.to_json() for c in self.cows],
                "events": self.events[-40:][::-1]}


SIMS: "OrderedDict[str, HerdSim]" = OrderedDict()
MAX_SIMS = 64


def get_sim(sim_id):
    sim = SIMS.get(sim_id)
    if sim is None:
        raise HTTPException(404, "simulation not found, start a new one")
    SIMS.move_to_end(sim_id)
    sim.touched = time.time()
    return sim


# ---------------------------------------------------------------- API
class NewHerd(BaseModel):
    policy: str = "dqn"
    pool: str = Field("test", pattern="^(train|test)$")
    size: int = Field(12, ge=1, le=40)
    vet_limit: int = Field(DAILY_VET_LIMIT, ge=0, le=40)
    continuous: bool = True
    seed: int | None = None


class StepHerd(BaseModel):
    steps: int = Field(1, ge=1, le=40)
    overrides: dict[int, int] = {}
    policy: str | None = None
    vet_limit: int | None = Field(None, ge=0, le=40)


class Assess(BaseModel):
    record: bool = False
    values: dict[str, float | None] = {}
    hours_in_case: float = 0
    vet_calls: int = 0


class Compare(BaseModel):
    pool: str = Field("test", pattern="^(train|test)$")
    policies: list[str] = []
    seeds: int = Field(3, ge=1, le=10)
    episodes: int = Field(150, ge=10, le=500)


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/meta")
def meta():
    m = model()
    vi = []
    for s in range(1, 5):
        q = m.Q["train"][s]
        vi.append({"state": LEVELS[s], "q": [round(float(v), 3) for v in q], "best": ACTION_NAMES[int(q.argmax())],
                   "best_test": ACTION_NAMES[int(m.Q["test"][s].argmax())]})
    return {
        "source": m.meta.get("source"), "trained_at": m.meta.get("trained_at"),
        "train_steps": m.meta.get("train_steps"), "train_seeds": m.meta.get("train_seeds"),
        "levels": LEVELS, "actions": [ACTION_NAMES[a] for a in range(3)],
        "durations": [DURATION[a] * STEP_HOURS for a in range(3)],
        "policies": [{"key": k, "name": v[0]} for k, v in m.policies.items()],
        "P_train": np.round(m.P["train"], 3).tolist(), "P_vet": np.round(vet_matrix(m.P["train"]), 3).tolist(),
        "P_test": np.round(m.P["test"], 3).tolist(), "value_iteration": vi,
        "heldout": m.meta.get("heldout", []), "curves": m.meta.get("curves", {}), "farms": m.meta.get("farms", {}),
        "measures": [{"name": k, "unit": UNITS[k], "baseline": BASELINE[k], "spread": SPREAD[k]} for k in MEASURES],
        "train_farms": TRAIN_FARMS, "test_farms": TEST_FARMS, "vet_limit": DAILY_VET_LIMIT, "horizon_hours": HORIZON * STEP_HOURS,
    }


@app.post("/api/herd")
def new_herd(req: NewHerd):
    m = model()
    if req.policy not in m.policies:
        raise HTTPException(400, f"unknown policy {req.policy}; choose from {list(m.policies)}")
    sim = HerdSim(req.policy, req.pool, req.size, req.vet_limit, req.continuous,
                  req.seed if req.seed is not None else int(time.time() * 1000) % (1 << 31))
    SIMS[sim.id] = sim
    while len(SIMS) > MAX_SIMS:
        SIMS.popitem(last=False)
    sim.log(f"Herd of {req.size} flagged cows from {'held-out farm 4' if req.pool == 'test' else 'training farms'}; "
            f"policy: {m.policies[req.policy][0]}", "info")
    return sim.to_json()


@app.get("/api/herd/{sim_id}")
def herd(sim_id: str):
    return get_sim(sim_id).to_json()


@app.post("/api/herd/{sim_id}/step")
def herd_step(sim_id: str, req: StepHerd):
    sim = get_sim(sim_id)
    if req.policy:
        if req.policy not in model().policies:
            raise HTTPException(400, "unknown policy")
        sim.policy = req.policy
    if req.vet_limit is not None:
        sim.vet_limit = req.vet_limit
    if any(a not in (VET, MONITOR_6H, MONITOR_24H) for a in req.overrides.values()):
        raise HTTPException(400, "actions are 0 (vet), 1 (monitor 6 h), 2 (monitor 24 h)")
    for i in range(req.steps):
        sim.step(req.overrides if i == 0 else {})
        if not sim.continuous and all(c.done for c in sim.cows):
            break
    return sim.to_json()


@app.post("/api/assess")
def assess(req: Assess):
    """Score one cow from her readings, as the notebook's pipeline would, and ask every policy."""
    m = model()
    row = {"record": float(req.record)}
    for k in MEASURES:
        v = req.values.get(k)
        row[k] = v
        row[f"z_{k}"] = None if v is None else (v - BASELINE[k]) / SPREAD[k]
    scored = add_levels(pd.DataFrame([row]).astype(float)).iloc[0]
    level = int(scored["level"])
    out = {"S": clean(scored["S"]), "level": level, "state": LEVELS[level], "snapshot": snapshot_view(scored)}
    if level == NORMAL:
        out["message"] = "Severity below 1: no flag and no record, nothing to do."
        out["recommendations"] = []
        return out
    t = min(int(req.hours_in_case // STEP_HOURS), HORIZON)
    obs = observation(scored, level, t, req.vet_calls)
    recs = []
    for key, (name, pol) in m.policies.items():
        if key == "random":
            continue
        values, kind = m.action_values(key, obs)
        recs.append({"policy": name, "action": ACTION_NAMES[pol.act(obs)], "values": values, "value_kind": kind})
    out["recommendations"] = recs
    return out


@app.post("/api/compare")
def compare(req: Compare):
    m = model()
    keys = req.policies or list(m.policies)
    rows = []
    for k in keys:
        if k not in m.policies:
            raise HTTPException(400, f"unknown policy {k}")
        res = evaluate(m.P[req.pool], m.snapshots(req.pool), m.policies[k][1],
                       list(range(5000, 5000 + req.seeds)), req.episodes)
        rows.append({"key": k, "policy": m.policies[k][0], **{x: round(float(res[x].mean()), 3) for x in METRICS}})
    return {"pool": req.pool, "rows": rows}


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
