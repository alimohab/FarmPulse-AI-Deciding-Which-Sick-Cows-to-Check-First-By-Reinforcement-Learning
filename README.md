# FarmPulse AI: deciding which sick cows to check first, with reinforcement learning

A local, Dockerised **cow simulator web app** built from the notebook
[`notebooks/farmpulse_rl_agent_final.ipynb`](notebooks/farmpulse_rl_agent_final.ipynb).
The MDP, the Gymnasium environment, the from-scratch **Double DQN** and **PPO** agents, the
value-iteration planner, the rule baselines and the safety guard are the notebook's code,
moved into the `farmpulse` Python package; a FastAPI backend and a plain HTML/JS front end
put a herd of simulated cows on screen.

## Run it

### Docker

```bash
docker compose up --build
# or
docker build -t farmpulse-cow-simulator .
docker run --rm -p 8000:8000 farmpulse-cow-simulator
```

Open <http://localhost:8000>. The image trains the agents while it builds (40,000 steps per
agent, about 2 minutes on a laptop CPU), so the container starts instantly. For the
notebook's full setting:

```bash
docker build --build-arg TRAIN_STEPS=150000 --build-arg TRAIN_SEEDS=3 -t farmpulse-cow-simulator .
```

### Without Docker

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
python -m farmpulse.train                          # writes models/
uvicorn app.main:app --port 8000
pytest                                             # 7 tests
```

## What's in the app

**Herd simulator.** A pen of flagged cows from held-out farm 4 (or the training farms).
Every tick is 6 hours. Each cow whose last action has run its course (vet 12 h, monitor 6 h,
monitor 24 h) gets a new decision from the chosen policy: Double DQN, PPO, value iteration,
the R1 rule, always/never vet, or random. The **safety guard** then reviews the round: at
most *N* vet calls go through, ranked by Q(vet) − best monitor Q, and the rest become
"monitor 6 h". Cows move between Low / Medium / High / Urgent / Normal with the transition
matrices estimated from the data. Click a cow to see her sensor readings with z-scores and
flags, her state over time, the agent's Q-values, and her decisions; you can overrule the
agent for any cow that is due. Closed cases (recovered, or 7 days) are replaced by new ones.

**Assess a cow.** Type in a cow's last-24-hour readings and whether a health event was
recorded; the app computes her severity score and state with the notebook's formula and
shows what each policy would do, with their Q-values or action probabilities.

**Model & results.** The transition matrices (natural course, with a vet call, farm 4),
the value-iteration table, the training curves against R1 and the exact optimum, the
held-out evaluation on farm 4, and a button to run your own comparison.

## Data

The notebook merges two open datasets: **INRAE** (doi 10.15454/52J8YS, 386 cows on 4 farms)
and **MmCows** (Purdue, 10 cows, an 18 GB archive). Neither ships with this repository.

* **Default: synthetic herd.** `farmpulse/data.py` generates cow snapshots with exactly the
  notebook's columns (walking, eating, lying, plus drinking, temperature and milk for
  farm 5), from a hidden illness course per cow. The severity score, states, transition
  matrices, agents and evaluation run unchanged on it. The app labels it *synthetic data*;
  its numbers are a demonstration, not the project's results.
* **Real INRAE data.** Run `python -m farmpulse.download` (or
  `python -m farmpulse.download dataverse_files.zip`), which puts the four farm CSVs in
  `data/inrae_main/`. Training then uses them automatically (`--source inrae` to insist).
  For Docker, download first and build with `--build-arg DATA_SOURCE=inrae`; the `data/`
  folder is copied into the image. MmCows processing (the behaviour classifier on 15-second
  positions) stays in the notebook.

Environment variables: `FARMPULSE_DATA` (`auto` | `synthetic` | `inrae`),
`FARMPULSE_DATA_DIR` (default `data/`), `FARMPULSE_MODEL_DIR` (default `models/`).

## Layout

```
farmpulse/      config.py (MDP parameters) · data.py (records, severity score, synthetic herd)
                mdp.py (transitions, reward, value iteration) · env.py (CowCaseEnv)
                policies.py (baselines, evaluation) · agents.py (Double DQN, PPO)
                guard.py (safety guard) · train.py (CLI) · download.py (INRAE)
app/            main.py (FastAPI) · static/ (index.html, app.js, style.css)
notebooks/      the original Kaggle notebook
tests/          core MDP checks and an end-to-end API test
```

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/api/meta` | matrices, value iteration, held-out results, curves, policies |
| POST | `/api/herd` | start a herd `{policy, pool, size, vet_limit, continuous, seed}` |
| POST | `/api/herd/{id}/step` | advance `{steps, overrides: {slot: action}, policy, vet_limit}` |
| POST | `/api/assess` | score one cow `{record, values, hours_in_case, vet_calls}` |
| POST | `/api/compare` | evaluate policies `{pool, policies, seeds, episodes}` |
| GET | `/api/health` | liveness |

Actions: 0 = call vet + save record, 1 = monitor 6 h, 2 = monitor 24 h.
