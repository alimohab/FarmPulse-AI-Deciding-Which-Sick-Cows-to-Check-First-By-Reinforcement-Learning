"""FarmPulse web app: a small backend over the team's saved models.

    python webapp/server.py            version 1, then open http://127.0.0.1:8000
    python webapp/server.py v2         version 2, then open http://127.0.0.1:8001
    python webapp/server.py v3         version 3, then open http://127.0.0.1:8003
    python webapp/server.py v4         version 4 (final), then open http://127.0.0.1:8002

Needs only NumPy. Models, simulator code and result tables are read straight from the zips in
New-outputs/, so the site always shows what the notebooks produced. versions.json describes the
versions. Version 4 also shows the tables in baselines/results/.
"""
import csv
import io
import json
import os
import sys
import types
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
VERSIONS = json.loads((HERE / "versions.json").read_text(encoding="utf-8"))
VERSION_ID = next((a for a in sys.argv[1:] if a in VERSIONS), os.environ.get("FARMPULSE_VERSION", "v1"))
VERSION = VERSIONS[VERSION_ID]
OUTPUTS = HERE.parent / VERSION["outputs"]
STATIC = HERE / "static"
DATA = HERE / VERSION["data"]
ALGOS = {"ppo": "PPO", "qlearning": "Q-learning", "dqn": "Double DQN"}
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
STATIC_FILES.update({f"/img/{p.name}": (f"img/{p.name}", "image/jpeg") for p in (STATIC / "img").glob("*.jpg")})


def read_zip(algo, name):
    zip_name = VERSION.get("zips", {}).get(algo, f"farmpulse_{algo}_outputs.zip")  # a version may name its zips
    with zipfile.ZipFile(OUTPUTS / zip_name) as z:
        return z.read(f"outputs_{algo}/{name}")


def load_core(algo):
    """The simulator and agent code that the notebook wrote for its Docker image."""
    module = types.ModuleType(f"farmpulse_{algo}")
    source = read_zip(algo, f"docker/farmpulse_{algo}.py").decode("utf-8")
    exec(compile(source, module.__name__, "exec"), module.__dict__)
    return module


def load_all():
    cores = {a: load_core(a) for a in ALGOS}
    models = {}
    for algo, core in cores.items():
        blob = io.BytesIO(read_zip(algo, f"models/farmpulse_{algo}_deployed.npz"))
        models[algo] = (core.load_dqn if algo == "dqn" else core.load_model)(blob)
    sim_data = np.load(io.BytesIO(read_zip("ppo", "models/farmpulse_simulator.npz")))
    p_normal = np.asarray(sim_data["P_normal"]) if "P_normal" in sim_data.files else None
    start_loads = count_start_loads(sim_data["train_starts"]) if hasattr(cores["ppo"], "LOAD_MAX") else None
    return cores, models, np.asarray(sim_data["P"]), float(sim_data["vet_effect"]), p_normal, start_loads


# Version 4's simulator also needs the cow's illness load, which the visitor can't know. It is drawn from
# the real cows at the same level and about the same case age: one row of load counts per age group.
START_AGES = [6, 12, 24, 48, 72]


def count_start_loads(starts):
    level, age, load = np.asarray(starts).T
    group = np.digitize(age, START_AGES)
    return [[np.bincount(load[(level == v) & (group == g)].astype(int)).tolist() for g in range(len(START_AGES) + 1)]
            for v in range(5)]


def draw_load(level, age, rng):
    counts = np.cumsum(START_LOADS[level][int(np.digitize(age, START_AGES))])
    return int(np.searchsorted(counts, rng.random() * counts[-1], side="right"))


CORES, MODELS, P, VET_EFFECT, P_NORMAL, START_LOADS = load_all()
BASE = CORES["ppo"]  # simulator, priority rule and state names are the same in all three


def policy_for(name):
    """(level, age) -> simulator action, for the rule or a trained model."""
    if name == "rule":
        return BASE.rule_action
    if name == "dqn":
        table = CORES["dqn"].greedy_table(MODELS["dqn"])
    else:
        table = CORES[name].model_policy(MODELS[name])
    return BASE.table_policy(table)


POLICIES = {name: policy_for(name) for name in ["rule", *ALGOS]}
if "baselines" in VERSION:  # the strongest simple baseline, shown next to the agents
    POLICIES = {"rule": POLICIES["rule"], "always24": lambda level, age: BASE.CHECK_24, **POLICIES}


def new_simulator():
    return BASE.FarmSim(P, VET_EFFECT) if P_NORMAL is None else BASE.FarmSim(P, VET_EFFECT, P_NORMAL)


def linked(version):
    """Version 3 is a site on its own: "linked": false in versions.json."""
    return version.get("linked", True)


def version_info():
    up = "../" if VERSION["docs"] else ""
    return {
        **{key: VERSION[key] for key in ("name", "rule", "cases", "about")},
        # only where a version differs from the text in index.html
        **{key: VERSION[key] for key in ("age_label", "simulator_limit") if key in VERSION},
        "others": [{
            "name": other["name"],
            "rule": other["rule"],
            "port": other["port"],
            # relative address between the published copies (docs/, docs/v2/ and so on)
            "path": up + (f"{other['docs']}/" if other["docs"] else ""),
        } for key, other in VERSIONS.items() if key != VERSION_ID and linked(VERSION) and linked(other)],
    }


def suggest(level, age):
    rule = BASE.ACTIONS[BASE.rule_action(level)]
    out = {"state": BASE.state_name(BASE.state_id(level, age)), "rule": rule, "models": []}
    for algo, label in ALGOS.items():
        r = CORES[algo].suggest_action(MODELS[algo], level, age)
        action = r["action"]
        if r["action_id"] != BASE.VET:
            action = BASE.ACTIONS[r["action_id"]]
        out["models"].append({
            "id": algo,
            "name": label,
            "choices": 4 if algo == "dqn" else int(MODELS[algo]["n_choices"]),
            "action": action,
            "scores": r.get("probabilities") or r.get("q_values"),
            "score_kind": "probability" if "probabilities" in r else "expected value (Q)",
        })
    return out


# Behaviour -> priority level, as in the notebooks. Checked against all rows of records.csv in the
# prepared episodes: S and level match, and so do the walking, eating and lying z-scores.
MEASURES = {
    # name: (weight, smallest spread in hours, direction that is unhealthy)
    "eating": (0.25, 0.25, -1),
    "walking": (0.15, 0.25, -1),
    "lying": (0.15, 0.5, 1),
    "drinking": (0.15, 0.05, -1),
}
TAU = 2.0


def hours(day, name):
    value = day.get(name)
    if value is None or value == "":
        return None
    value = float(value)
    if not 0 <= value <= 24:
        raise ValueError(f"{name} must be between 0 and 24 hours")
    return value


def score_cow(payload):
    """payload: {"previous": [3 to 7 days], "today": day, "age": hours}; a day is hours per behaviour."""
    previous, today = payload.get("previous"), payload.get("today")
    if not isinstance(previous, list) or not isinstance(today, dict) or not all(isinstance(d, dict) for d in previous):
        raise ValueError("send previous days and today")
    if not 3 <= len(previous) <= 7:
        raise ValueError("give 3 to 7 previous days")
    for day in [*previous, today]:
        if sum(hours(day, name) or 0 for name in MEASURES) > 24:
            raise ValueError("the hours of one day cannot add up to more than 24")

    rows, flagged_weight, available_weight = [], 0.0, 0.0
    for name, (weight, floor, direction) in MEASURES.items():
        now = hours(today, name)
        past = [v for v in (hours(day, name) for day in previous) if v is not None]
        if name == "drinking" and (now is None or len(past) < 3):
            continue  # drinking is optional: many cows have no drinking sensor
        if now is None or len(past) < 3:
            raise ValueError(f"{name} is needed for today and at least 3 previous days")
        usual = float(np.median(past))
        spread = max(1.4826 * float(np.median(np.abs(np.array(past) - usual))), floor)
        z = (now - usual) / spread
        flagged = bool(z * direction > TAU)
        flagged_weight += weight * flagged
        available_weight += weight
        rows.append({"name": name, "today": now, "usual": round(usual, 2), "z": round(z, 2), "flagged": flagged})

    s = 10 * flagged_weight / available_weight
    level = 0 if s < 1 else 1 if s < 3 else 2 if s < 6 else 3 if s < 8 else 4
    age = float(payload.get("age") or 0)
    if not 0 <= age <= 168:
        raise ValueError("age must be between 0 and 168 hours")
    return {
        "measures": rows,
        "score": round(s, 2),
        "level": level,
        "level_name": BASE.LEVELS[level],
        "suggestion": suggest(level, age) if level else None,
    }


def play(sim, policy, level, age, rng):
    """One simulated case from a start state until Normal or 14 days."""
    elapsed, total, discount, vets, steps = 0, 0.0, 1.0, 0, []
    load = [] if START_LOADS is None else [draw_load(level, age, rng)]  # versions 1 and 2 have no illness load
    while level > BASE.NORMAL and elapsed < BASE.HORIZON:
        action = BASE.VET if level == BASE.URGENT else policy(level, age)
        before = (level, elapsed, load)
        level, age, *load, elapsed, reward, d = sim.step(level, age, *load, elapsed, action, rng)
        steps.append({
            "hour": before[1] * BASE.STEP_HOURS,
            "level": BASE.LEVELS[before[0]],
            "action": BASE.ACTIONS[action],
            "vet": action == BASE.VET,
            "next_level": BASE.LEVELS[level],
            "reward": round(float(reward), 3),
            **({"load": before[2][0]} if load else {}),
        })
        total += discount * reward
        discount *= d
        vets += action == BASE.VET
    return {
        "steps": steps,
        "return": round(float(total), 3),
        "vet_calls": int(vets),
        "days": round(elapsed * BASE.STEP_HOURS / 24, 2),
        "recovered": bool(level == BASE.NORMAL),
    }


def simulate(level, age, seed, runs=2000):
    sim = new_simulator()
    out = {}
    for name, policy in POLICIES.items():
        rng = np.random.default_rng(seed)
        example = play(sim, policy, level, age, rng)
        rng = np.random.default_rng(100)
        many = [play(sim, policy, level, age, rng) for _ in range(runs)]
        out[name] = {
            "example": example,
            "average": {
                "return": round(float(np.mean([m["return"] for m in many])), 3),
                "vet_calls": round(float(np.mean([m["vet_calls"] for m in many])), 3),
                "days": round(float(np.mean([m["days"] for m in many])), 2),
                "recovered": round(float(np.mean([m["recovered"] for m in many])), 3),
            },
        }
    return {"runs": runs, "vet_effect": VET_EFFECT, "policies": out}


# made by baselines/run_baselines.py and baselines/robustness.py
BASELINES = ["results_10seeds", "best_policy", "heldout_gain", "vet_effect", "caution", "forecast_check", "training_seeds"]


def table(text):
    return list(csv.DictReader(io.StringIO(text)))


def results():
    out = {}
    for algo in ALGOS:
        out[algo] = {
            name: table(read_zip(algo, f"results/{name}.csv").decode("utf-8"))
            for name in ["results_heldout", "results_by_state", "learned_policy", "ablation_vet_effect"]
        }
    out["actions"] = {
        "summary": table((DATA / "actions_summary.csv").read_text(encoding="utf-8")),
        "policies": table((DATA / "actions_policies.csv").read_text(encoding="utf-8")),
    }
    if "baselines" in VERSION:
        out["baselines"] = {path.stem: table(path.read_text(encoding="utf-8"))
                            for path in (HERE.parent / VERSION["baselines"] / f"{name}.csv" for name in BASELINES)}
    return out


RESULTS = results()


def parse_state(query):
    """Validated (level 1-4, case age in hours) from the query string."""
    level = int(query.get("level", ["3"])[0])
    age = float(query.get("age", ["0"])[0])
    if level not in (1, 2, 3, 4):
        raise ValueError("level must be 1 (Low) to 4 (Urgent)")
    if not 0 <= age <= 168:
        raise ValueError("age must be between 0 and 168 hours")
    return level, age


class Handler(BaseHTTPRequestHandler):
    def send(self, body, content_type, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, data, status=HTTPStatus.OK):
        self.send(json.dumps(data).encode("utf-8"), "application/json; charset=utf-8", status)

    def do_POST(self):
        if urlparse(self.path).path != "/api/score":
            return self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 10_000:
                raise ValueError("request is empty or too large")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("send a JSON object")
            return self.send_json(score_cow(payload))
        except (ValueError, TypeError) as error:
            return self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    def do_GET(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        try:
            if url.path in STATIC_FILES:
                name, content_type = STATIC_FILES[url.path]
                return self.send((STATIC / name).read_bytes(), content_type)
            if url.path == "/api/version":
                return self.send_json(version_info())
            if url.path == "/api/results":
                return self.send_json(RESULTS)
            if url.path == "/api/suggest":
                return self.send_json(suggest(*parse_state(query)))
            if url.path == "/api/simulate":
                seed = int(query.get("seed", ["1"])[0])
                if not 0 <= seed < 2**32:
                    raise ValueError("seed out of range")
                return self.send_json(simulate(*parse_state(query), seed))
            if url.path.startswith("/figures/"):
                algo = url.path[len("/figures/"):].removesuffix(".png")
                if algo in ALGOS:
                    return self.send(read_zip(algo, "figures/training_curves.png"), "image/png")
        except ValueError as error:
            return self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)


if __name__ == "__main__":
    host, port = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", VERSION["port"]))
    print(f"FarmPulse web app, {VERSION['name']}, on http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()
