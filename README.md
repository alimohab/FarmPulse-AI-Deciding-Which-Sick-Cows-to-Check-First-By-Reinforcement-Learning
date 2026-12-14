# FarmPulse AI: Deciding Which Sick Cows to Check First, by Reinforcement Learning

Team: `04` · Track: `Scientist` · Mentor: `Mohamed Gaber`

FarmPulse watches each cow's behaviour, gives her a priority level and suggests, for every sick cow, whether to **call the vet now** or **check her again later**. Three learners are trained in a simulator built from real farm data and compared with the team's priority rule on cows they never saw:

| Notebook | Learner | Choices it has |
|---|---|---|
| `farmpulse-ppo` | PPO (actor and critic), 150,000 decisions per seed | call the vet, or check in 6, 12 or 24 hours |
| `farmpulse-qlearning` | Tabular Q-learning, 200,000 decisions per seed (with SARSA as an on-policy check) | call the vet, or check in 6, 12 or 24 hours |
| `farmpulse-dqn` | Double DQN, 60,000 decisions per seed | call the vet, or check in 6, 12 or 24 hours |

All three share the same data, split, simulator, reward and evaluation, and are written in NumPy.

---

## 1. The problem

On a fattening farm, staff can't examine every cow every day. Sensors show when a cow eats, walks or lies down differently from her usual days, but most of these changes clear up on their own. Calling the vet for every alert wastes time and money; waiting too long lets real illness get worse. The question FarmPulse answers is: **for this cow, at this point in her case, is it worth calling the vet now, or is monitoring enough?**

## 2. Data

| Dataset | What it gives | Used for |
|---|---|---|
| **INRAE dairy cow behaviour** ([doi 10.15454/52J8YS](https://doi.org/10.15454/52J8YS)) | Hourly eating, walking and lying time, with recorded health events | Farm 4, a commercial farm whose staff recorded health events |
| **MmCows** (Purdue, NeurIPS 2024; [Hugging Face](https://huggingface.co/datasets/neis-lab/mmcows), [GitHub](https://github.com/neis-lab/mmcows)) | Positions, lying sensor, labelled behaviour (including drinking) and farm records for a few cows | Farm 5 |

The raw data is turned into cases once, by `Episodes_perperaion/prepare_episodes.py`: one snapshot **every hour**, each scoring the last 24 hours. All three notebooks read its output. The full output is too large for GitHub, so `data/` holds the part the training notebooks read: `episodes_v1.zip` (11 MB) and `episodes_v2.zip` (13 MB). They keep only the columns of `decision.csv` that the notebooks load, with the same values. `farmpulse_episodes.zip` at the top level is the older 6-hour version.

An **episode** is one cow's sick case, from the time she gets sick until she is Normal again.

| Split (by cow) | Cows | Hourly snapshots | Episodes |
|---|---|---|---|
| Train (simulator and training) | 216 | 1,503,835 | 106,840 |
| Validation (checkpoint choice) | 31 | 205,925 | 14,634 |
| Test (reported results) | 62 | 440,390 | 31,001 |

**The episodes are very short.** A case ends the first hour the cow looks Normal. The median case lasts 2 hours, half last 1 hour or less, 81% end within 3 hours and 93% within 6 hours.

## 3. From behaviour to priority level

Every hour, each measure (summed over the last 24 hours) is compared with the same cow's previous days as a robust z-score. A measure is flagged when it moves the unhealthy way by more than τ = 2 (walking, eating and drinking falling; lying rising). The severity score is the team's weighted formula over the flagged measures:

$$S = 10\,\frac{\sum_{k \in A} \lambda_k x_k}{\sum_{k \in A} \lambda_k}, \qquad \lambda = \{\text{walking } 0.15,\ \text{eating } 0.25,\ \text{lying } 0.15,\ \text{drinking } 0.15\}$$

where A is the set of measures the cow has (INRAE has no drinking data).

| Level | Score | Team's rule |
|---|---|---|
| Normal | S < 1 | (case ends) |
| Low | 1 ≤ S < 3 | check again in 24 h |
| Medium | 3 ≤ S < 6 | check again in 12 h |
| High | 6 ≤ S < 8 | check again in 6 h |
| Urgent | S ≥ 8 | **call the vet now** (safety rule) |

## 4. MDP formulation

| Element | Definition |
|---|---|
| **State** | Priority level (Low, Medium, High, Urgent) × case age (< 24 h, 24–72 h, > 72 h) = 12 sick states, plus Normal |
| **Actions** | All three: call the vet, or check in 6, 12 or 24 h. Urgent cows always get the vet. (The proposal lists vet, 6 h, 24 h and keep watching.) |
| **Transition** | Each 1-hour step follows the natural course counted from untreated training cows (283,939 real steps), P(s′ \| level, age). During the vet's 24 h window, a cow also gets one level better with probability 0.3 per 6 hours (0.05 per hourly step). This **vet effect is an assumption**, confirmed by the mentor. |
| **Reward** | −action cost + Σ γʲ [sign of the change in level + welfare cost of the level] |
| Action cost | vet 0.3 · check in 6 h 0.06 · in 12 h 0.03 · in 24 h 0 |
| Welfare cost per 6 h | Low 0 · Medium −0.15 · High −0.5 · Urgent −1.0 |
| **Discount** | γ = 0.95 per 6 hours (0.95^(1/6) per hourly step); a decision lasting k steps is discounted by γ^k |
| **Episode end** | The cow is Normal, or 14 days (336 steps) have passed |

## 5. Agents

**PPO.** Actor and critic are networks with a one-hot input of the 15 states and two hidden layers of 64 units. Advantages use GAE (λ = 0.95). Clip range 0.2, rollouts of 2,048 decisions, 10 epochs of mini-batches of 256, entropy bonus 0.01.

**Q-learning.** A table of states × actions, starting at 0. The step size falls with the visits of each pair, α = 1 / (1 + n)^0.6 (at least 0.005). ε falls from 1 to 0.05 over the first 60% of training. The notebook also trains SARSA, and a Q-table with only two actions (vet, or monitor at the level's interval).

**Double DQN.** Network 15 → 64 → 64 → 4, replay buffer of 50,000, batch 128, learning rate 10⁻³, target network copied every 500 steps, Huber loss, the same ε schedule.

Each is trained with seeds 0, 1 and 2. The checkpoint is chosen on the validation cows.

## 6. Results

Held-out test cows: 2,000 scenarios, the same random futures for every policy. Return is the discounted reward per case (higher is better).

| Policy | Return | Vet calls per case | Checks per case | Days to Normal |
|---|---|---|---|---|
| Priority rule | 0.911 | 0.029 | 1.04 | 0.132 |
| PPO (3 seeds) | 0.946 ± 0.000 | 0.052 | 0.96 | 0.127 |
| Q-learning (3 seeds) | 0.945 ± 0.003 | 0.051 | 0.96 | 0.127 |
| Double DQN (3 seeds) | 0.941 ± 0.004 | 0.048 | 0.96 | 0.128 |
| Q-learning with only 2 actions, for comparison | 0.927 | 0.056 | 0.97 | 0.126 |

No policy left a cow sick after 14 days. These returns **cannot be compared with the earlier 6-hour results**: the cases are different.

Over 10 seeds, the four-action means were 0.946 (PPO), 0.946 (Q-learning) and 0.942 (DQN), and all three algorithms scored 0.927 with two actions. The choice of actions matters more than the algorithm.

### What the agents learned

Most common choice over 3 seeds.

| State | Priority rule | PPO | Q-learning | Double DQN |
|---|---|---|---|---|
| Low, < 24 h | 24 h | 24 h | 24 h | 24 h |
| Low, 24–72 h | 24 h | 12 h | 24 h | 24 h |
| Low, > 72 h | 24 h | 24 h | 12 h | 24 h |
| Medium, < 24 h | 12 h | 24 h | 24 h | 24 h |
| Medium, 24–72 h | 12 h | **call the vet** | **call the vet** | 24 h |
| Medium, > 72 h | 12 h | 24 h | 12 h | 24 h |
| High, < 24 h | 6 h | 24 h | 24 h | 24 h |
| High, 24 h and older | 6 h | **call the vet** | **call the vet** | **call the vet** |
| Urgent | call the vet | call the vet | call the vet | call the vet |

The main gain is for cows sick for more than a day:

| State | Rule | PPO | Q-learning | Double DQN | Test snapshots |
|---|---|---|---|---|---|
| Medium, 24–72 h | 0.168 | 0.373 | 0.352 | 0.308 | 455 |
| High, 24–72 h | 0.078 | 0.466 | 0.469 | 0.467 | 913 |
| High, > 72 h | −0.313 | 0.533 | 0.533 | 0.533 | 359 |

**All three check newly High cows once a day, where the rule checks every 6 hours.** A vet should review that before it is used on a farm.

### Vet effect ablation

Each agent is retrained with a different vet effect (per 6 hours).

| Vet effect | Rule | PPO | Q-learning | Double DQN | PPO vet calls per case |
|---|---|---|---|---|---|
| 0.1 | 0.910 | 0.928 | 0.929 | 0.928 | 0.037 |
| 0.3 | 0.911 | 0.946 | 0.945 | 0.941 | 0.052 |
| 0.5 | 0.912 | 0.953 | 0.953 | 0.952 | 0.056 |

## Version 2: a case ends after 6 normal hours

Everything above is **version 1**. Version 2 is kept next to it and changes one rule: a case ends only after **6 normal hours in a row**, not the first one.

| | Version 1 | Version 2 |
|---|---|---|
| Notebooks | `Notebokos/` | `Notebokos/v2-6h-normal/` |
| Saved models | `New-outputs/` | `New-outputs/v2/` |
| Web app | `python webapp/server.py` | `python webapp/server.py v2` |
| Sick cases | 152,475 | 64,997 |
| Median case length | 2 hours | 9 hours |

`prepare-episodes (6h normal).ipynb` rebuilds the cases from version 1's full `records.csv` (not in the repository; build it with the preparation scripts) without going back to the raw data. With a 1-hour rule it reproduces version 1's 152,475 cases. Case age is counted from the start of the case. In the simulator, a cow that looks normal can fall sick again, with probabilities counted from real cows (22% after 1 normal hour, 11% after 5).

**Results, held-out cows.** The two versions' returns can't be compared, because their cases differ.

| Policy (4 actions) | Return, 3 seeds | Vet calls per case | Gain over rule, 10 seeds (95% interval) |
|---|---|---|---|
| Priority rule | 0.773 | 0.035 | |
| PPO | 0.799 | 0.046 | +0.031 ± 0.006 |
| Q-learning | 0.796 | 0.050 | +0.026 ± 0.005 |
| Double DQN | 0.798 | 0.048 | +0.029 ± 0.006 |

With only 2 actions the gain is about 0.004.

**What changes.** For a High cow sick 24 to 72 hours, version 1's agents call the vet; version 2's mostly check again in 24 hours. Both versions call the vet for High cows sick more than 72 hours, and both check newly High cows once a day.

**Limitation.** For High cows sick more than 72 hours, 13% of hourly steps get better in version 2's simulator against 30% in real validation cows.

---
## 7. Repository layout

```
.
├── README.md
├── FarmPulse_RL_Proposal (4).pdf
├── Episodes_perperaion/            scripts that build the hourly episodes from the raw data
├── data/                           hourly episodes the notebooks train on, versions 1 and 2
├── farmpulse_episodes.zip          older 6-hour episodes
├── Notebokos/
│   ├── farmpulse-ppo (1).ipynb
│   ├── farmpulse-qlearning (1).ipynb
│   ├── farmpulse-dqn (2).ipynb
│   └── (earlier notebooks, see below)
├── New-outputs/                    one zip per notebook: models, results, figures, history, docker/
│   ├── farmpulse_ppo_outputs.zip
│   ├── farmpulse_qlearning_outputs.zip
│   └── farmpulse_dqn_outputs.zip
└── (earlier weights: DQN_wights/ and the other zip files)
```

**Earlier work.** `ppo-approach`, `qleaening-approach`, `sarsaa_approach` and `ddqn-approach` are earlier versions that prepare their own data from the raw files, and the weight files outside `New-outputs/` come from that stage. Their numbers are not comparable with the ones above. The earlier offline Double DQN, trained on real transitions only, did not beat a fixed "check every 24 h" rule; see this file's history for those results.

## 8. How to run

The commands are for PowerShell, from the repository folder, with Docker running. The `eval/`, `episodes/` and `run/` folders they create are local; don't commit them.

### Web app

A small website to try a cow, simulate a case and view the results. See [`webapp/README.md`](webapp/README.md).

```powershell
python webapp/server.py
```

### Evaluate the saved models (Docker, no training)

Each output zip contains a ready `docker/` folder. For PPO:

```powershell
Expand-Archive New-outputs/farmpulse_ppo_outputs.zip eval
docker build -t farmpulse-ppo eval/outputs_ppo/docker
docker run --rm farmpulse-ppo
docker run --rm farmpulse-ppo --level High --age 40
```

For the others, replace `ppo` with `dqn` or `qlearning`. The images need no internet at run time. To publish one, tag it `<dockerhub-user>/dsai402-2627-<team-name>:final` and `docker push` it.

### Retrain (Docker)

This unpacks the episodes and runs one notebook from start to finish. It took 5 to 9 minutes per notebook on a 16-thread laptop. Unpack the data once:

```powershell
Expand-Archive data/episodes_v1.zip episodes
```

```powershell
docker run --rm -v "${PWD}/episodes:/input:ro" -v "${PWD}/Notebokos:/notebooks:ro" -v "${PWD}/run:/work" -e FARMPULSE_INPUT=/input -e FARMPULSE_WORK=/work python:3.13-slim sh -c "pip install -q numpy==2.1.3 pandas==2.3.3 matplotlib nbconvert nbclient ipykernel && cp '/notebooks/farmpulse-ppo (1).ipynb' /work/farmpulse-ppo.ipynb && cd /work && jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 farmpulse-ppo.ipynb"
```

For the others, use `farmpulse-qlearning (1).ipynb` or `farmpulse-dqn (2).ipynb`. Results are written to `run/`.

For version 2, unpack `data/episodes_v2.zip` into another folder, mount that as `/input`, mount `Notebokos/v2-6h-normal` as `/notebooks` and use the notebook names ending in `(6h normal).ipynb`.

### Retrain (Kaggle)

Open a notebook, attach the contents of the matching zip in `data/` as a dataset and run all cells.

## 9. Reproducibility

- Training seeds 0, 1, 2; evaluation seed 100; the cow split is the `split_strat` column of `split.csv`.
- All results come from a local Docker run on 11 December 2026 on the hourly episodes created that day.
- CPU only.

## 10. Limitations

- **The vet effect is an assumption.** Real records can't show what a vet visit does, because farms only treat cows that are really sick.
- **The simulator is weakest where the agents change the most.** For High cows, the share of hourly steps that get better is 10% in the simulator against 22% in real validation cows (24–72 h), and 5% against 16% (> 72 h). The gain in these states may be wrong.
- **Cases are very short** (median 2 hours), because one Normal hour ends a case. Hourly scores flicker, so one illness can be counted as many small cases. Requiring several Normal hours in a row (`NORMAL_STREAK` in the preparation settings) would change the results.
- **A check changes nothing by itself in the simulator.** It only gives a chance to react sooner, which is why the agents check some cows less often than the rule.
- **Long cases are rare:** 359 test snapshots for High > 72 h and 36 for Urgent > 72 h.
- **Zero spread between seeds** means the seeds reached the same policy. It does not show how certain the result is on another farm.
- **The levels come from behaviour only.** The severity score is a behavioural alert, not a diagnosis.
- FarmPulse recommends; every vet call still needs a person's approval. It is not a validated veterinary decision system.

## 11. Mentor verification

`<Mentor name, role>` reviewed the output of the container on `<date>`:

> `<mentor's comment on whether the recommendations are reasonable for the domain, and on the vet effect value>`

## 12. References and licences

- INRAE dataset: doi [10.15454/52J8YS](https://doi.org/10.15454/52J8YS). Cite as required by the data repository.
- MmCows: Vu et al., *MmCows: A Multimodal Dataset for Dairy Cattle Monitoring*, NeurIPS 2024 Datasets and Benchmarks. Licence CC BY-NC-SA 4.0: `farmpulse_episodes.zip` includes data derived from it, for non-commercial, academic use under the same licence.
- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017.
- Watkins and Dayan, *Q-learning*, Machine Learning, 1992.
- van Hasselt, Guez and Silver, *Deep Reinforcement Learning with Double Q-learning*, AAAI 2016.
