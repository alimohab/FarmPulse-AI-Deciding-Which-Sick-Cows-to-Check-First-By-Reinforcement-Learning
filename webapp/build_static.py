"""Build docs/: a copy of the website that needs no server, for GitHub Pages.

    python webapp/build_static.py

Run it again after changing the site or the models, then commit docs/.
"""
import json
import shutil
from pathlib import Path

import server

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "docs"
base = server.BASE


def model_data():
    ages = (0, 24, 72)  # one age from each case-age group
    states = [(level, age) for level in range(1, 5) for age in ages]
    suggestions = [None] * 15
    policies = {name: [0] * 15 for name in server.POLICIES}
    for level, age in states:
        s = base.state_id(level, age)
        suggestions[s] = server.suggest(level, age)
        for name, policy in server.POLICIES.items():
            policies[name][s] = int(base.VET if level == base.URGENT else policy(level, age))
    return {
        "P": server.P.tolist(),
        "vet_effect": server.VET_EFFECT,                         # per 6 hours, as shown on the page
        "vet_step": server.VET_EFFECT * base.STEP_HOURS / 6,    # per simulator step
        "suggest": suggestions,
        "policies": policies,
        "levels": base.LEVELS,
        "actions": base.ACTIONS,
        "action_hours": base.ACTION_HOURS,
        "action_cost": base.ACTION_COST,
        "welfare_cost": [w * base.STEP_HOURS / 6 for w in base.WELFARE_COST],  # per step
        "gamma": base.GAMMA,
        "horizon": base.HORIZON,
        "step_hours": base.STEP_HOURS,
    }


def main():
    if DOCS.exists():
        shutil.rmtree(DOCS)
    shutil.copytree(server.STATIC, DOCS)
    shutil.copy(HERE / "browser" / "backend.js", DOCS / "backend.js")

    index = (DOCS / "index.html").read_text(encoding="utf-8")
    script = '<script src="app.js"></script>'
    assert index.count(script) == 1, "app.js script tag not found"
    (DOCS / "index.html").write_text(index.replace(script, f'<script src="backend.js"></script>\n  {script}'),
                                     encoding="utf-8", newline="\n")

    (DOCS / "data").mkdir()
    (DOCS / "data" / "model.json").write_text(json.dumps(model_data()), encoding="utf-8")
    (DOCS / "data" / "results.json").write_text(json.dumps(server.RESULTS), encoding="utf-8")
    (DOCS / "figures").mkdir()
    for algo in server.ALGOS:
        (DOCS / "figures" / f"{algo}.png").write_bytes(server.read_zip(algo, "figures/training_curves.png"))
    (DOCS / ".nojekyll").write_text("")

    files = [f for f in DOCS.rglob("*") if f.is_file()]
    print(f"built {DOCS}: {len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
