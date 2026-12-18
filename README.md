# FarmPulse AI: Deciding Which Sick Cows to Check First, by Reinforcement Learning

Team: `04` · Track: `Scientist` · Mentor: `Mohamed Gaber`

FarmPulse watches each cow's behaviour, gives her a priority level and suggests, for every sick cow, whether to **call the vet now** or **check her again later**. Three learners are trained in a simulator built from real farm data and compared with the team's priority rule on cows they never saw:

| Notebook | Learner | Choices it has |
|---|---|---|
| `farmpulse-ppo` | PPO (actor and critic), 150,000 decisions per seed | call the vet, or check in 6, 12 or 24 hours |
| `farmpulse-qlearning` | Tabular Q-learning, 200,000 decisions per seed (with SARSA as an on-policy check) | call the vet, or check in 6, 12 or 24 hours |
| `farmpulse-dqn` | Double DQN, 60,000 decisions per seed | call the vet, or check in 6, 12 or 24 hours |

> **[Version 4](#version-4-final) is the final version.** On cows never seen in training, all three learners beat the priority rule. None of them clearly beats the simplest alternative, checking every cow again in 24 hours. Sections 1 to 5 describe the common setup, with version 1's numbers; section 6 and version 2 are kept for comparison.

All three share the same data, split, simulator, reward and evaluation, and are written in NumPy.

---

## 1. The problem

On a dairy farm, staff can't examine every cow every day. Sensors show when a cow eats, walks or lies down differently from her usual days, but most of these changes clear up on their own. Calling the vet for every alert wastes time and money; waiting too long lets real illness get worse. The question FarmPulse answers is: **for this cow, at this point in her case, is it worth calling the vet now, or is monitoring enough?**

## 2. Data

| Dataset | What it gives | Used for |
|---|---|---|
| **INRAE dairy cow behaviour** ([doi 10.15454/52J8YS](https://doi.org/10.15454/52J8YS)) | Hourly eating, walking and lying time, with recorded health events | Farm 4, a commercial farm whose staff recorded health events |
| **MmCows** (Purdue, NeurIPS 2024; [Hugging Face](https://huggingface.co/datasets/neis-lab/mmcows), [GitHub](https://github.com/neis-lab/mmcows)) | Positions, lying sensor, labelled behaviour (including drinking) and farm records for a few cows | Farm 5 |

The raw data is turned into cases once, by `Episodes_perperaion/prepare_episodes.py`: one snapshot **every hour**, each scoring the last 24 hours. All three notebooks read its output. The full output is too large for GitHub, so `data/` holds the part the training notebooks read: `episodes_v1.zip` (11 MB), `episodes_v2.zip` (13 MB) and `episodes_v3.zip` (12 MB). They keep only the columns of `decision.csv` that the notebooks load, with the same values. `farmpulse_episodes.zip` at the top level is the older 6-hour version.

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
| **Transition** | (Version 4 adds an illness load, see [below](#version-4-final).) Each 1-hour step follows the natural course counted from untreated training cows (283,939 real steps), P(s′ \| level, age). During the vet's 24 h window, a cow also gets one level better with probability 0.3 per 6 hours (0.05 per hourly step). This **vet effect is an assumption**, confirmed by the mentor. |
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

Held-out test cows: 2,000 scenarios with the same random seed for every policy (the cases match only until two policies first choose differently; `baselines/paired_comparison.py` gives the paired figures for version 4). Return is the discounted reward per case (higher is better).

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
| Web app | no longer in the web app | no longer in the web app |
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

## Version 4 (final)

Version 4 fixes the biggest weakness of versions 1 and 2: their simulator forgot how long a cow had been sick. It is trained on the same episodes as version 3 (`data/episodes_v3.zip`). Version 3 (`Notebokos/v3/`, `New-outputs/v3/`) has no illness load. Returns of different versions are not comparable, because their simulators differ.

**The problem.** In the real data, a cow that has just become High often improves within the hour, while one that has been High for half a day rarely does. The old simulator gave both the same chances, so long illnesses ended much too soon. The notebooks' check compared only one hour ahead and didn't show it.

**The fix.** Each simulated cow now has an *illness load* from 0 to 48. Every hour it changes by −3 (Normal), −1 (Low), +1 (Medium) or +2 (High, Urgent), and the chances of getting better or worse depend on it. The weights were chosen on the validation cows. On the test cows, High and sick for 24 to 72 hours:

| Still High or Urgent 24 hours later | Share of cows |
|---|---|
| Real cows | 31% |
| Version 4 simulator | 19% |
| Same simulator without the load | 3% |

Over all states, 6 to 24 hours ahead, the average error in the share of cows still sick falls from 13 to 7 percentage points. Everything else (states, actions, reward, vet effect, training) is as in version 2. The agents still see only the level and the case age. In `data/episodes_v3.zip`, the `age` column restarts at every Normal hour, so the notebooks count case age from the start of the case, as in version 2.

### Results

Ten evaluation seeds (100 to 109) of 2,000 test cases, the same seeds for every policy. Urgent cows always get the vet. Agents are the mean of 3 training seeds. The exact return is computed from the simulator's known transitions, with no sampling, so use it to compare close policies. The last column runs from the priority rule (0%) to the best possible policy (100%).

| Policy | Return, 10 seeds | Vet calls per case | Checks per case | Exact return | Share of the possible gain |
|---|---|---|---|---|---|
| Random choice | 0.634 ± 0.022 | 0.400 ± 0.016 | 1.03 | 0.641 | worse than the rule |
| Always call the vet | 0.520 ± 0.017 | 1.156 ± 0.012 | 0.00 | 0.521 | worse than the rule |
| Always check in 24 h | 0.719 ± 0.023 | 0.038 ± 0.005 | 1.16 | 0.733 | 68% |
| Priority rule | 0.691 ± 0.021 | 0.053 ± 0.005 | 1.48 | 0.701 | 0% |
| PPO | 0.726 ± 0.018 | 0.119 ± 0.008 | 1.06 | 0.741 | 84% |
| Q-learning | 0.718 ± 0.021 | 0.075 ± 0.008 | 1.24 | 0.730 | 62% |
| Double DQN | 0.723 ± 0.020 | 0.072 ± 0.008 | 1.19 | 0.735 | 72% |
| SB3 DQN (not Double) | 0.725 ± 0.020 | 0.074 ± 0.008 | 1.15 | 0.736 | 75% |
| **Best possible (value iteration)** | 0.731 ± 0.025 | 0.114 ± 0.009 | 1.07 | 0.748 | 100% |

- **All three agents beat the priority rule.** PPO has the best return, but it calls the vet about twice as often as the rule. Double DQN calls about 1.4 times as often.
- **"Always check in 24 h" is a strong baseline.** It gets 68% of the possible gain with the fewest vet calls, and beats the average Q-learning agent. Most of the gain over the rule comes from checking less often.
- **The training seed matters for Q-learning.** With 10 training seeds each (`baselines/results/training_seeds.csv`), all 30 agents beat the priority rule on the exact return. "Always check in 24 h" is beaten by PPO in 10 of 10, Double DQN in 8 and Q-learning in only 2.
- **The best possible policy** comes from value iteration. It also sees the illness load and the exact case age, which the agents don't, so part of the remaining gap is information they lack.
- **Stable Baselines3 check:** with the same network size and settings, SB3's DQN reaches an exact return of 0.736 against 0.735 for our NumPy Double DQN. **SB3's DQN is not a Double DQN:** its target takes the maximum of the target network, while ours picks the action with the online network. This checks our code; it does not compare the two methods.

### What the agents learned

One choice where the 3 seeds agree, otherwise one per seed. Urgent cows always get the vet. For the best possible policy, the share of test cases in which it makes each choice.

| State | Priority rule | PPO | Q-learning | Double DQN | Best possible |
|---|---|---|---|---|---|
| Low, <24h | 24 h | 24 h | 24 h | 24 h | 24 h 100% |
| Low, 24-72h | 24 h | 24 h | 24 h / 24 h / 12 h | 24 h | 24 h 96%, vet 4% |
| Low, >72h | 24 h | 24 h | 24 h / 24 h / 12 h | 24 h | 24 h 77%, vet 21%, 12 h 1% |
| Medium, <24h | 12 h | 24 h | 24 h | 24 h | 24 h 100% |
| Medium, 24-72h | 12 h | 24 h | 12 h / 24 h / 12 h | 24 h / 24 h / 12 h | 24 h 91%, vet 9% |
| Medium, >72h | 12 h | 24 h | 24 h / 24 h / 12 h | 24 h | 24 h 65%, vet 32%, 12 h 3% |
| High, <24h | 6 h | 24 h | 12 h / 24 h / 6 h | 24 h | 24 h 94%, vet 6% |
| High, 24-72h | 6 h | vet | 6 h / 6 h / 12 h | 6 h | 24 h 52%, vet 48% |
| High, >72h | 6 h | vet | vet | vet | vet 90%, 24 h 10% |

The old simulator told agents to check High cows sick 24 to 72 hours once a day in version 2. With the memory, PPO calls the vet and Double DQN checks every 6 hours.

### Does it hold on other cows?

`baselines/robustness.py` builds a second simulator from the 62 test cows only and plays the trained policies in it. The intervals come from drawing the cows again 200 times, so they show how much the result depends on which cows were studied.

| Policy | Gain over the rule (95% interval) | Gain over "always 24 h" (95% interval) | Urgent hours without a vet, per 100 cases |
|---|---|---|---|
| Priority rule |  | -0.032 (-0.034 to -0.029) | 28.6 |
| Always check in 24 h | +0.032 (+0.029 to +0.034) |  | 32.3 |
| PPO | +0.041 (+0.028 to +0.054) | +0.010 (-0.002 to +0.021) | 25.0 |
| Q-learning | +0.032 (+0.022 to +0.042) | +0.000 (-0.008 to +0.009) | 28.1 |
| Double DQN | +0.037 (+0.027 to +0.047) | +0.005 (-0.003 to +0.014) | 28.6 |

- **Every agent's gain over the priority rule holds.** Its interval stays above 0.
- **No agent's gain over "always 24 h" is certain.** Every interval includes 0.
- **Checking less often than the rule does not leave cows Urgent for longer** with the agents; with PPO it is shorter. With "always 24 h" it is longer.

### If the vet effect is wrong

The vet effect is an assumption, so here the trained policies are scored with other values. The best of the five is in bold.

| Vet effect per 6 h | Priority rule | Always check in 24 h | PPO | Q-learning | Double DQN |
|---|---|---|---|---|---|
| 0 | 0.689 | **0.725** | 0.703 | 0.704 | 0.711 |
| 0.1 | 0.693 | **0.728** | 0.717 | 0.714 | 0.720 |
| 0.2 | 0.696 | **0.730** | 0.729 | 0.722 | 0.728 |
| 0.3 | 0.700 | 0.732 | **0.740** | 0.729 | 0.735 |
| 0.5 | 0.706 | 0.736 | **0.758** | 0.741 | 0.746 |

**PPO is best only if a vet visit works at least about as well as assumed (0.3).** If it works less well, the 24-hour check is better. A vet should judge this value before the model is used.

### If a vet wants newly High cows checked sooner

The agents mostly check newly High cows after 24 hours; the rule does so after 6. Checking them every 6 hours instead, and otherwise following the agents' most common policy, lowers the gain over the rule only from 0.040 to 0.035. Being more careful here costs little.

### If the costs are different (reward-weight ablation)

The action costs (vet 0.3, checks in 6 and 12 h 0.06 and 0.03) are also a choice. `baselines/reward_ablation.py` scales the vet cost and the check costs by 0.5, 1 or 2 (the 24 h check stays free) and retrains PPO, Q-learning and Double DQN on seeds 0 to 2 in each of the 9 settings, with the notebooks' own code. At the original costs the retrained agents are exactly the saved ones. Each policy is scored by the exact return under the costs it was trained with; returns of different settings can't be compared, but the share of the possible gain can (0% = priority rule, 100% = best possible for those costs). Mean of 3 seeds; the full table is `baselines/results/reward_ablation.csv`.

| Vet cost × | Checks × | Always 24 h | PPO | Q-learning | Double DQN | PPO vet calls per case |
|---|---|---|---|---|---|---|
| 0.5 | 0.5 | 31% | **74%** | 40% | 63% | 0.149 |
| 0.5 | 1 | 49% | 63% | 60% | **80%** | 0.380 |
| 0.5 | 2 | 67% | 86% | 86% | **87%** | 0.231 |
| 1 | 0.5 | 51% | **67%** | 31% | 64% | 0.111 |
| 1 | 1 | 68% | **84%** | 62% | 72% | 0.113 |
| 1 | 2 | 81% | **90%** | 78% | **90%** | 0.120 |
| 2 | 0.5 | **89%** | 75% | 33% | 73% | 0.039 |
| 2 | 1 | 94% | **94%** | 68% | 74% | 0.065 |
| 2 | 2 | 97% | **98%** | 76% | 90% | 0.063 |

- **Every agent beats the priority rule in all 9 settings.** The lowest share is 31%.
- **The vet cost decides whether the agents beat "always check in 24 h".** At half the vet cost all three agents beat it, because a vet call is then worth it in about 2 to 5 of the 9 non-Urgent states, against 1 or 2 at the original cost. At double the vet cost the agents call the vet in at most 1 non-Urgent state and behave much like "always 24 h", which gets 89 to 97% of the possible gain: PPO matches it (94% and 98% against 94% and 97%) except with cheap checks (75% against 89%), and Q-learning and Double DQN fall below it.
- **The check costs mostly change how good the rule looks.** The rule checks the most, so cheaper checks bring it closer to the best policy and dearer ones push it away. The agents use 6 and 12 h checks more when checks are cheap.
- **One setting is unstable:** PPO at half the vet cost and the original check costs differs between seeds (spread 0.018) and calls the vet 0.38 times per case.

Like the vet effect, the costs should be set with a vet before the model is used: the case for an agent over "always 24 h" rests on a vet call costing no more than assumed.

### Does the severity score find the recorded health events?

`baselines/severity_detection.py` reads the hourly snapshots (`records.csv`, about 570 MB, built by `Episodes_perperaion/prepare_episodes.py`) in chunks and scores S against the recorded health events (`record`: lameness, mastitis, LPS, acidosis or other disease recorded in the last 24 hours). S takes only a few values, so counting events per value gives the exact precision-recall curve without loading the file. AUPRC is average precision, as scikit-learn computes it; a score with no information gets the share of snapshots with a record. An *event* is a run of snapshots with a record; it is *found* at a level if S reaches that level within 24 hours of its start, compared with the same window at control times far from any record.

The hourly `records.csv` is not in the repository and could not be rebuilt for this run (the INRAE server was down), so the script was run on the data the repository has: the hourly `decision.csv` of `data/episodes_v3.zip` (farms 4 and 5, the farms the agents learn from; it has the level, not S, so `--score level`), and the 6-hour `records.csv` in `farmpulse_episodes.zip` (all farms, S). On both, the chunked numbers equal scikit-learn's.

| Data | Snapshots | With a record | AUPRC | AUPRC with no information | ROC AUC |
|---|---|---|---|---|---|
| Hourly, farms 4 and 5 (records only on farm 4), level | 2,150,150 | 9,593 | 0.0061 | 0.0045 | 0.556 |
| 6-hourly, all farms, S | 386,332 | 3,501 | 0.0105 | 0.0091 | 0.529 |

| Hourly, farms 4 and 5 | Low+ | Medium+ | High+ | Urgent+ |
|---|---|---|---|---|
| Recall of snapshots with a record | 29% | 21% | 9.4% | 0.8% |
| Share of all snapshots alerted | 19% | 11% | 2.7% | 0.5% |
| Events found within 24 h (207 events, 128 cows) | 96% | 85% | 52% | 20% |
| Control windows with an alert | 91% | 77% | 35% | 11% |

**S is only slightly better than chance at finding recorded health events.** Its AUPRC is only 1.15 to 1.35 times the no-information value, and High or Urgent alerts find 52% of events within a day against 35% of quiet days. This fits the README's warning that the levels are a behavioural alert, not a diagnosis. It also means the agents' Urgent and High states are not a reliable sign of disease. On the 6-hour data the picture is the same (all farms: 76% of events against 71% of control windows at Low+).

To run it on the full hourly file once it is built:

```powershell
python baselines/severity_detection.py Episodes_perperaion/outputs/episodes/records.csv
```

---
## 7. Repository layout

```
.
├── README.md
├── FarmPulse_RL_Proposal (4).pdf
├── Episodes_perperaion/            scripts that build the hourly episodes from the raw data
├── data/                           hourly episodes the notebooks train on (version 4 uses `episodes_v3.zip`)
├── baselines/                      version 4: simple baselines, best possible return, SB3 check, robustness
├── report/                         report that compares the four versions
├── paper/                          research paper (Word, PDF, Markdown)
├── docs/                           the published web app (versions 3 and 4)
├── farmpulse_episodes.zip          older 6-hour episodes
├── Notebokos/
│   ├── farmpulse-ppo (1).ipynb
│   ├── farmpulse-qlearning (1).ipynb
│   ├── farmpulse-dqn (2).ipynb
│   ├── v2-6h-normal/               version 2
│   ├── v3/                         version 3
│   ├── v4/                         version 4, final
│   └── (earlier notebooks, see below)
├── New-outputs/                    one zip per notebook: models, results, figures, history, docker/
│   ├── farmpulse_ppo_outputs.zip
│   ├── farmpulse_qlearning_outputs.zip
│   ├── farmpulse_dqn_outputs.zip
│   ├── v2/                         version 2
│   ├── v3/                         version 3
│   ├── (1hour)&condition/          version 3 as the web app shows it
│   └── v4/                         version 4, final
└── (earlier weights: DQN_wights/ and the other zip files)
```

**Earlier work.** `ppo-approach`, `qleaening-approach`, `sarsaa_approach` and `ddqn-approach` are earlier versions that prepare their own data from the raw files, and the weight files outside `New-outputs/` come from that stage. Their numbers are not comparable with the ones above. The earlier offline Double DQN, trained on real transitions only, did not beat a fixed "check every 24 h" rule; see this file's history for those results.

## 8. How to run

The commands are for PowerShell, from the repository folder, with Docker running. The `eval/`, `episodes/` and `run/` folders they create are local; don't commit them.

### Web app

A small website to try a cow, simulate a case and view the results. It shows version 3 and version 4 (the final one), each on its own. The page for version 4 includes every result above. Versions 1 and 2 are no longer in the web app; [`report/`](report/) compares all four versions. See [`webapp/README.md`](webapp/README.md).

```powershell
python webapp/server.py v4
```

Then open <http://127.0.0.1:8002>.

### Evaluate the saved models (Docker, no training)

Each output zip contains a ready `docker/` folder. For PPO:

```powershell
Expand-Archive New-outputs/farmpulse_ppo_outputs.zip eval
docker build -t farmpulse-ppo eval/outputs_ppo/docker
docker run --rm farmpulse-ppo
docker run --rm farmpulse-ppo --level High --age 40
```

For version 4, use `New-outputs/v4/farmpulse_ppo_outputs.zip`. For the other learners, replace `ppo` with `dqn` or `qlearning`. The images need no internet at run time. To publish one, tag it `<dockerhub-user>/dsai402-2627-<team-name>:final` and `docker push` it.

### Baselines, best possible return, SB3 and robustness (version 4)

This runs the tests, trains SB3's DQN and writes every table to `baselines/results/`. It takes about 10 minutes:

```powershell
docker run --rm -v "${PWD}:/repo" -w /repo/baselines python:3.13-slim sh -c "pip install -q --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt && python test_baselines.py && python sb3_dqn.py && python run_baselines.py && python robustness.py"
```

`training_seeds.csv` is not made by this command: its agents come from `webapp/data/run_actions.py`, and `oracle.py` scored them.

Without Docker, `run_baselines.py` and `robustness.py` need only NumPy and pandas.

### Retrain (Docker)

This unpacks the episodes and runs one notebook from start to finish. It took 5 to 9 minutes per notebook on a 16-thread laptop. Unpack the data once:

```powershell
Expand-Archive data/episodes_v1.zip episodes
```

```powershell
docker run --rm -v "${PWD}/episodes:/input:ro" -v "${PWD}/Notebokos:/notebooks:ro" -v "${PWD}/run:/work" -e FARMPULSE_INPUT=/input -e FARMPULSE_WORK=/work python:3.13-slim sh -c "pip install -q numpy==2.1.3 pandas==2.3.3 matplotlib nbconvert nbclient ipykernel && cp '/notebooks/farmpulse-ppo (1).ipynb' /work/farmpulse-ppo.ipynb && cd /work && jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 farmpulse-ppo.ipynb"
```

For the others, use `farmpulse-qlearning (1).ipynb` or `farmpulse-dqn (2).ipynb`. Results are written to `run/`.

For version 2, unpack `data/episodes_v2.zip` into another folder, mount that as `/input`, mount `Notebokos/v2-6h-normal` as `/notebooks` and use the notebook names ending in `(6h normal).ipynb`. For version 4, do the same with `data/episodes_v3.zip`, `Notebokos/v4` and the names ending in `(v4).ipynb`.

### Retrain (Kaggle)

Open a notebook, attach the contents of the matching zip in `data/` as a dataset and run all cells.

## 9. Reproducibility

- Training seeds 0, 1, 2; evaluation seed 100; the cow split is the `split_strat` column of `split.csv`.
- Versions 1 and 2: a local Docker run on 11 December 2026 on the hourly episodes created that day. Version 4: a local Docker run on 17 December 2026 on the episodes created on 14 December.
- CPU only.

## 10. Limitations

**Fixed or tested in version 4**

| Limitation of versions 1 and 2 | Now |
|---|---|
| The simulator is weak for long High cases | Fixed in part: it remembers the illness, and its average error in the share of cows still sick is about half as large. The old one-hour check also misled: in version 1, its figure for High cows sick over 72 hours came from only 2 validation cows. |
| One Normal hour ends a case | Fixed since version 2: 6 Normal hours in a row |
| Zero spread between seeds says nothing about other cows | Tested: intervals from resampling the test cows |
| The vet effect is an assumption | Tested from 0 to 0.5. Still an assumption. |
| Agents check newly High cows less often than the rule | Tested: the cost of checking them sooner is small |

**What remains**

- **The vet effect needs an expert.** Real records can't show what a vet visit does, because farms only treat cows that are really sick. If it is below about 0.3, "always check in 24 h" is as good as the agents or better.
- **No agent is proven better than "always check in 24 h"** on unseen cows.
- **The simulator still isn't exact.** For High cows sick 24 to 72 hours it has 19% still High or Urgent a day later, against 31% of real cows. For those sick over 72 hours it has too many: 37% against 26%.
- **Long cases are rare.** The test cows have 444 usable hours of High over 72 hours, from 28 cows, and 39 hours of Urgent over 72 hours, from 10 cows.
- **A check changes nothing by itself in the simulator.** It only gives a chance to react sooner.
- **Almost all the data is from one farm.** The test cows are new, but the farm isn't.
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
