"""Table of the six runs: mean over 10 seeds and paired 95% confidence intervals."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(sys.argv[1])
T95 = 2.262  # Student t, 9 degrees of freedom
LEVEL = ["Low", "Medium", "High", "Urgent"]
AGE = ["<24h", "24-72h", ">72h"]
SHORT = ["vet", "6h", "12h", "24h"]
runs = {(a, n): json.load(open(here / f"{a}_{n}.json")) for a in ("ppo", "qlearning", "dqn") for n in (2, 4)}


def ci(d):
    d = np.asarray(d)
    return d.mean(), T95 * d.std(ddof=1) / np.sqrt(len(d))


def values(key, block, metric="Return"):
    return np.array([r[block][metric] for r in runs[key]])


rows = []
for key, run in runs.items():
    gain, half = ci(values(key, "paired") - values(key, "rule_paired"))
    shared = values(key, "shared")
    rows.append({"algorithm": key[0], "actions": key[1], "return": shared.mean(), "seed std": shared.std(ddof=1),
                 "min": shared.min(), "max": shared.max(), "gain over rule": gain, "95% CI +-": half,
                 "vet calls": values(key, "shared", "Vet calls").mean(),
                 "checks": values(key, "shared", "Checks").mean(),
                 "days to normal": values(key, "shared", "Days to Normal").mean(),
                 "different policies": len({tuple(r["table"][3:]) for r in run})})
table = pd.DataFrame(rows)
table.to_csv(here / "summary.csv", index=False)
pd.set_option("display.width", 220)
print(table.round(4).to_string(index=False))
r = runs[("ppo", 2)][0]["rule_paired"]
print(f"\nrule on the shared scenarios: return {r['Return']:.4f}, vet {r['Vet calls']:.3f}, checks {r['Checks']:.3f}, days {r['Days to Normal']:.3f}")

print("\npaired differences in return (mean, +- 95% CI)")
pairs = [(("ppo", 4), ("ppo", 2)), (("qlearning", 4), ("qlearning", 2)), (("dqn", 4), ("dqn", 2)),
         (("dqn", 4), ("qlearning", 4)), (("dqn", 4), ("ppo", 4)), (("qlearning", 4), ("ppo", 4)),
         (("dqn", 2), ("qlearning", 2)), (("dqn", 2), ("ppo", 2))]
for a, b in pairs:
    m, h = ci(values(a, "paired") - values(b, "paired"))
    print(f"  {a[0]} {a[1]} minus {b[0]} {b[1]}: {m:+.4f} +- {h:.4f}")

print("\nmost common action per state (seeds agreeing out of 10)")
policy = {}
for key, run in runs.items():
    col = []
    for s in range(3, 15):
        counts = np.bincount([x["table"][s] for x in run], minlength=4)
        col.append(f"{SHORT[counts.argmax()]} ({counts.max()})")
    policy[f"{key[0]} {key[1]}"] = col
index = [f"{LEVEL[(s - 3) // 3]}, {AGE[s % 3]}" for s in range(3, 15)]
print(pd.DataFrame(policy, index=index).to_string())
pd.DataFrame(policy, index=index).to_csv(here / "policies.csv")
