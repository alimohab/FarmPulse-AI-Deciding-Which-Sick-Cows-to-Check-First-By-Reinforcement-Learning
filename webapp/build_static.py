"""Build docs/v3/ and docs/v4/: copies of the website that need no server, for GitHub Pages.

docs/index.html only sends visitors to docs/v4/, the final version.

    python webapp/build_static.py

Run it again after changing the site or the models, then commit docs/.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT_DOCS = HERE.parent / "docs"
VERSIONS = json.loads((HERE / "versions.json").read_text(encoding="utf-8"))

REDIRECT = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>FarmPulse AI</title>
  <link rel="icon" type="image/jpeg" href="{path}/img/icon.jpg">
  <meta http-equiv="refresh" content="0; url={path}/">
  <link rel="canonical" href="{path}/">
</head>
<body>
  <p><a href="{path}/">FarmPulse AI, final version</a></p>
</body>
</html>
"""

# server.py loads one version when imported, so each version is built in its own process
if __name__ != "__main__" or "FARMPULSE_VERSION" in os.environ:
    import server

    base = server.BASE
    DOCS = ROOT_DOCS / server.VERSION["docs"]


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
        "streak": getattr(base, "NORMAL_STREAK", 1) if server.P_NORMAL is not None else 1,
        "P_normal": None if server.P_NORMAL is None else server.P_NORMAL.tolist(),
        "load": None if server.START_LOADS is None else {
            "step": base.LOAD_STEP,
            "max": base.LOAD_MAX,
            "edges": base.LOAD_EDGES,
            "start_ages": server.START_AGES,
            "start_counts": server.START_LOADS,
        },
    }


def main():
    shutil.copytree(server.STATIC, DOCS, dirs_exist_ok=True)
    shutil.copy(HERE / "browser" / "backend.js", DOCS / "backend.js")

    index = (DOCS / "index.html").read_text(encoding="utf-8")
    script = '<script src="app.js"></script>'
    assert index.count(script) == 1, "app.js script tag not found"
    (DOCS / "index.html").write_text(index.replace(script, f'<script src="backend.js"></script>\n  {script}'),
                                     encoding="utf-8", newline="\n")

    (DOCS / "data").mkdir()
    (DOCS / "data" / "version.json").write_text(json.dumps(server.version_info()), encoding="utf-8")
    (DOCS / "data" / "model.json").write_text(json.dumps(model_data()), encoding="utf-8")
    (DOCS / "data" / "results.json").write_text(json.dumps(server.RESULTS), encoding="utf-8")
    (DOCS / "figures").mkdir()
    for algo in server.ALGOS:
        (DOCS / "figures" / f"{algo}.png").write_bytes(server.read_zip(algo, "figures/training_curves.png"))
    (DOCS / ".nojekyll").write_text("")

    print(f"built {server.VERSION['name']} in {DOCS}")


if __name__ == "__main__":
    if "FARMPULSE_VERSION" in os.environ:
        main()
    else:
        if ROOT_DOCS.exists():
            shutil.rmtree(ROOT_DOCS)
        ROOT_DOCS.mkdir()
        for version in VERSIONS:  # each version is a site of its own, in its own folder
            subprocess.run([sys.executable, "-B", __file__], env={**os.environ, "FARMPULSE_VERSION": version}, check=True)
        final = next(reversed(VERSIONS.values()))["docs"]  # the last version in versions.json is the final one
        (ROOT_DOCS / "index.html").write_text(REDIRECT.format(path=final), encoding="utf-8", newline="\n")
        (ROOT_DOCS / ".nojekyll").write_text("")
        files = [f for f in ROOT_DOCS.rglob("*") if f.is_file()]
        print(f"docs/: {len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB")
