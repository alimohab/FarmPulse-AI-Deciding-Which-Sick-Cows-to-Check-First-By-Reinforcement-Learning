# FarmPulse AI: deciding which sick cows to check first, with reinforcement learning
A herd-health agent decides, for each suspicious cow, whether to **call the
vet**, **monitor again in 6 hours** or **monitor again in 24 hours**, and a safety guard turns
those decisions into a priority list the farm can act on. Two agents, **Double DQN** and
**PPO**, are written from scratch in PyTorch and checked against the **exact optimum**
(value iteration) and non-RL rules, including the fixed rule **R1**.

This repository is the project packaged as a Docker image: the code, the trained weights, the
test data and a cow-simulator web app. Running the image loads the saved agents, evaluates
them on the held-out farm, prints the numbers, and then serves the simulator. Nothing is
trained at run time. The original Kaggle notebook is in [`notebooks/`](notebooks/).

## Run it

```bash
docker pull aliabozekry/dsai402-2627-team4:final
docker run --rm -p 8000:8000 aliabozekry/dsai402-2627-team4:final
```

The evaluation prints in under a minute on one CPU core (CPU only, no GPU, no training) and
ends with `results checksum 29d45e3b59f0de84`; then open <http://localhost:8000>
(Ctrl+C stops it). `-p 8000:8000` is only needed for the web app. Other commands:
`evaluate` (print and exit), `evaluate --quick`, `serve`, `test`; see
[SUBMISSION.md](SUBMISSION.md), which also maps every rubric item to this repository.

Without Docker (Python 3.12):

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m farmpulse.evaluate      # held-out evaluation of the saved agents
uvicorn app.main:app --port 8000  # the simulator
pytest                            # tests
python -m farmpulse.train         # retrain (150k steps x 3 seeds per agent, ~20 min); overwrites models/
```

## The MDP

| | |
|---|---|
| **Episode** | One suspicious cow, from being flagged until she recovers or 7 days (28 steps of 6 h) pass |
| **Measures** | Five behaviours on every cow: **walking, eating, lying, drinking, standing** (hours per day over the last 24 h); farm 5 also has core body temperature and milk yield. Each is a robust z-score against the cow's own previous days |
| **Severity score** | S = 10 [β·m + (1−β)·Σλₖxₖ / Σλₖ], β = 0.5, m = medical record in the last 24 h, xₖ = 1 when measure k moves past τ = 2 in the sick direction (eating, walking, drinking, standing, milk fall; lying, temperature rise). λ: eating 0.22, temperature 0.20, drinking 0.14, walking 0.12, lying 0.12, milk 0.12, standing 0.08 |
| **States** | Normal (S < 1, terminal), Low (< 3), Medium (< 6), High (< 8), Urgent |
| **Observation** | 26 numbers: state one-hot, S, record, 7 flags, 7 z-scores, which optional sensors exist, time in case, vet calls so far |
| **Actions** | Call vet + save record (12 h), monitor 6 h, monitor 24 h |
| **Transitions** | Estimated from consecutive 6-hour snapshots; a vet call moves the cow down one level with probability 0.05/0.2/0.6/0.8 (Low..Urgent) in the first 6 h |
| **Reward** | +1 better, −1 worse, 0 same per 6 h step, plus welfare cost (0, −0.15, −0.5, −1 in Low..Urgent), minus action cost (vet 0.3, 6 h 0.05, 24 h 0); γ = 0.95 |
| **Split** | Farms 1, 2, 3 and 5 for training; farm 4 held out for testing |
| **Safety guard** | At most 2 vet calls per review, sickest cows first, then the largest Q(vet) − Q(monitor); the rest are re-checked in 6 h; every vet call needs a person's approval |

## Results

Output of the image's default command (`python -m farmpulse.evaluate`): the deployed agents on
held-out **farm 4** (60 cows, 14,400 snapshots), 10 seeds × 300 cases = 3,000 cases per
policy, with the same random draws for every policy (paired). ± is the 95% CI half-width over
the 10 seeds. The run ends with **`results checksum 29d45e3b59f0de84`**: if you get the same
checksum, you got the same numbers.

| Policy | Discounted return | Recovered in 7 days | Vet calls per case | Hours in Urgent | Times worsened |
|---|---|---|---|---|---|
| **PPO** | **−1.412 ± 0.162** | 0.989 | 3.43 | 9.6 | 1.24 |
| **Double DQN** | **−1.485 ± 0.191** | 0.984 | 3.20 | 10.2 | 1.34 |
| Value iteration (exact optimum of the training-farm model) | −1.442 ± 0.177 | 0.989 | 3.47 | 9.8 | 1.26 |
| Always call the vet | −1.485 ± 0.157 | 0.991 | 3.73 | 9.7 | 1.25 |
| Rule R1 (Low → 24 h, Medium/High → 6 h, Urgent → vet) | −2.809 ± 0.223 | 0.951 | 2.33 | 16.1 | 2.18 |
| Random | −3.053 ± 0.207 | 0.944 | 1.53 | 24.0 | 1.60 |
| Never call the vet | −3.954 ± 0.289 | 0.886 | 0.00 | 34.8 | 1.71 |

**Against the farm rule R1** (paired difference, mean [95% CI]):

| | Double DQN | PPO | Value iteration |
|---|---|---|---|
| Discounted return | +1.324 [+1.197, +1.451] | +1.398 [+1.275, +1.521] | +1.367 [+1.247, +1.487] |
| Recovered in 7 days | +0.033 [+0.022, +0.044] | +0.038 [+0.030, +0.046] | +0.038 [+0.030, +0.046] |
| Hours in Urgent | −5.9 [−6.4, −5.3] | −6.5 [−7.1, −5.8] | −6.2 [−6.8, −5.7] |
| Vet calls per case | +0.87 [+0.78, +0.96] | +1.10 [+1.00, +1.20] | +1.14 [+1.05, +1.22] |

**Where the agents work and where they fail** (return by the state the cow starts in, and the
most common action per state over real snapshots):

| Start state | R1 | Optimum | Double DQN | PPO |
|---|---|---|---|---|
| Medium | −1.35 | −0.24 | **−0.53** | −0.30 |
| High | −3.14 | −1.21 | −1.22 | −1.05 |
| Urgent | −3.43 | −2.45 | −2.36 | −2.43 |

| State | Optimum | R1 | Double DQN | PPO |
|---|---|---|---|---|
| Low | monitor 24 h | monitor 24 h | monitor 6 h (81%) | monitor 6 h (75%) |
| Medium | vet (100%) | monitor 6 h | vet (**46%**) | vet (98%) |
| High | vet | monitor 6 h | vet (100%) | vet (100%) |
| Urgent | vet | vet | vet (100%) | vet (100%) |

- **Both agents learn close to the exact optimum** and far above R1, random and never-vet:
  about +1.3 to +1.4 return per case, 3–4 more recoveries per 100 cows and about 6 fewer hours in
  Urgent, for about one more vet call per case. PPO, Double DQN, the optimum and always-vet
  overlap within their confidence intervals. PPO is slightly above value iteration, but
  inside the noise; value iteration is optimal for the training farms' transition model, not
  exactly for farm 4.
- **They work** for High and Urgent cows: both call the vet every time, as the optimum does,
  and match or beat its return there.
- **They fail on Medium cows**, where the optimum's advantage of the vet over a 6 h check is
  small. Double DQN calls the vet for only 46% of Medium snapshots and loses most of its
  return there (−0.53 vs −0.24). PPO calls it 98% of the time and nearly matches the
  optimum. Both agents also re-check Low cows after 6 h where the optimum waits 24 h, which
  costs only the small 6 h monitoring cost.
- **Always-vet is a strong baseline** on this herd, because the optimum is close to "vet
  unless Low". That is a property of the simulated herd, not of the agents. The agents save
  0.3–0.5 vet calls per case compared with it at the same return.
- **Seeds**: held-out return across the 3 training seeds ranges from −1.24 to −1.29 for
  Double DQN and −1.19 to −1.32 for PPO (3 seeds × 100 cases each). The deployed seed is
  picked on the training farms, so it is not necessarily the best one on farm 4.
- **Safety guard at farm 4's busiest moment** (2024-04-17 23:00, 20 flagged cows): Double DQN
  proposes 12 vet calls. The guard keeps the 2 sickest (cows 4_17 and 4_20, both Urgent with
  S = 10) for human approval and turns the other 10 into a 6 h re-check. The full list is
  `results/priority_action_review.csv`.
- **Cost of inference**: one 26 → 64 → 64 → 3 MLP (6,083 parameters), about 0.15 ms per cow
  on one CPU thread. The whole evaluation takes about 10 s in the container (about 40 s natively on Windows).
- All numbers come from the **simulated herd** (see *Data* below).

Every table is also written to `results/`: `heldout_per_seed.csv`, `heldout_summary.csv`,
`paired_vs_r1.csv`, `by_start_state.csv`, `learned_policies.csv`,
`priority_action_review.csv`. Training curves are in `models/*_curve.csv` and in the web app's
**Model & results** tab.

## Model selection and reproducibility

- Each training run (3 seeds per agent, 150,000 decisions each) scores its greedy policy on
  fixed episodes from the **training** farms every 10,000 steps and keeps its best
  checkpoint; the deployed agent is the seed with the best training-farm score. Farm 4 is
  never used to choose weights, so its numbers are an honest test.
- Every random draw is seeded; inference uses one thread and deterministic kernels; the
  test data ships as `models/records.csv.gz`; `requirements.txt` pins every package. The
  evaluation ends with a checksum of the per-seed results: the same checksum means the
  same numbers.

## Data

The notebook merges **INRAE** (doi 10.15454/52J8YS, 386 cows, 4 farms) and **MmCows**
(Purdue, 10 cows; 18 GB). Neither ships in this repository, so the default build uses a
**simulated herd** in the notebook's format (`farmpulse/data.py`): each cow has a hidden
illness course, and sick cows drift from their own baseline in the direction the score
flags, with medical records more likely the sicker she is. Everything downstream (score,
states, transitions, agents, evaluation) is the notebook's code. The numbers above are
therefore results on the simulated herd, and the app labels them *synthetic data*.

To use the real INRAE data: `python -m farmpulse.download` (or
`python -m farmpulse.download dataverse_files.zip`), then `python -m farmpulse.train`, then
rebuild the image. INRAE records walking, eating and lying only; drinking and standing
come from MmCows' behaviour classifier, which stays in the notebook.

## Layout

```
farmpulse/   config.py (MDP parameters) · data.py (records, severity score, simulated herd)
             mdp.py (transitions, reward, value iteration) · env.py (CowCaseEnv, Gymnasium)
             policies.py (baselines) · agents.py (Double DQN, PPO) · guard.py (safety guard)
             train.py · evaluate.py · artifacts.py (saved system) · download.py (INRAE)
app/         main.py (FastAPI) · static/ (simulator UI)
models/      double_dqn.pt, ppo.pt (deployed), *_seed{0,1,2}.pt, *_curve.csv, meta.json, records.csv.gz
notebooks/   the original notebook        tests/   MDP checks, API and reproducibility tests
scripts/     publish.ps1 / publish.sh (multi-arch build and push to Docker Hub)
```

## Web app

- **Herd simulator**: a pen of flagged cows on a 6-hour clock. Pick the policy (Double DQN,
  PPO, value iteration, R1, always/never vet, random); the guard reviews each round. Click a
  cow for her readings, z-scores and flags, her state over time, the agent's Q-values and
  her decisions; overrule the agent for any cow that is due.
- **Assess a cow**: type one cow's last-24-hour readings and get her score, state and what
  each policy would do.
- **Model & results**: transition matrices, value iteration, training curves, held-out
  results, and your own comparison runs.

API: `GET /api/meta`, `POST /api/herd`, `POST /api/herd/{id}/step`, `POST /api/assess`,
`POST /api/compare`, `GET /api/health`. Actions: 0 = vet, 1 = monitor 6 h, 2 = monitor 24 h.
