# FarmPulse AI: deciding which sick cows to check first, with reinforcement learning

DSAI 402 project. A herd-health agent decides, for each suspicious cow, whether to **call the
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
docker pull <user>/dsai402-2627-<team-name>:final
docker run --rm -p 8000:8000 <user>/dsai402-2627-<team-name>:final
```

The evaluation prints in about a minute on one CPU core; then open <http://localhost:8000>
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

RESULTS_PLACEHOLDER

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
