# FarmPulse-AI-Deciding-Which-Sick-Cows-to-Check-First-By-Reinforcement-Learning
# FarmPulse AI: PPO for Fattening-Cow Care

Team: `04` · Track: `Scientist` · Mentor: `Mohamed Gaber`

FarmPulse watches each cow's behaviour, gives her a priority level and decides, for every sick cow, whether to **call the vet now** or **keep monitoring** at the interval her priority sets. The decision policy is trained with **PPO** in a simulator built from real farm data (INRAE + MmCows), compared with the team's priority rule on held-out cows, across three seeds and under different assumptions about how much the vet helps. Two other learners are compared with it: **tabular Q-learning** in the same simulator, and **offline Double DQN** (with a plain DQN baseline) trained on real farm transitions only, with no simulator.

---

## 1. The problem

On a fattening farm, staff can't examine every cow every day. Sensors show when a cow eats, walks or lies down differently from her usual days, but most of these changes clear up on their own within hours. Calling the vet for every alert wastes time and money; waiting too long lets real illness get worse. The question FarmPulse answers is: **for this cow, at this point in her case, is it worth calling the vet now, or is monitoring enough?**

## 2. Data

| Dataset | What it gives | Used for |
|---|---|---|
| **INRAE dairy cow behaviour** ([doi 10.15454/52J8YS](https://doi.org/10.15454/52J8YS)) | Hourly eating, time in alleys (walking) and resting (lying) for 385 cows on 4 farms, with recorded health events (lameness, mastitis, LPS, acidosis, other disease) | Farm 4 (a 300-cow commercial farm whose staff recorded every health event) is the main decision farm. Farms 1–2 (experimentally induced disease) and farm 3 (no events) are loaded but not used for learning. |
| **MmCows** (Purdue, NeurIPS 2024; [Hugging Face](https://huggingface.co/datasets/neis-lab/mmcows), [GitHub](https://github.com/neis-lab/mmcows)) | 15-second positions, ankle lying sensor, one hand-labelled day of behaviour (including drinking) and farm records for 10 cows | Farm 5. A random forest trained on the labelled day labels all days (walking, eating, drinking, lying). Only clear illness and treatment records count as health events. |

On Kaggle the data comes from two inputs: `alimohab/rl-data` (the INRAE CSVs) and `alimohab/farmpulse-mmcows` (the MmCows subset, about 66 MB). If MmCows is not attached, the notebook downloads only the folders it needs from Hugging Face.

## 3. From behaviour to priority level

Every 6 hours, each measure is summed over the last 24 hours and compared with the same cow's previous days (up to 7, at least 3) as a robust z-score:

$$z = \frac{x - \mathrm{median}}{1.4826 \times \mathrm{MAD}}$$

A measure is flagged when it moves the unhealthy way by more than τ = 2 (walking, eating and drinking falling; lying rising). The severity score is the team's formula:

$$S = 10\,\frac{\sum_{k \in A} \lambda_k x_k}{\sum_{k \in A} \lambda_k}, \qquad \lambda = \{\text{walking } 0.15,\ \text{eating } 0.25,\ \text{lying } 0.15,\ \text{drinking } 0.15\}$$

where A is the set of measures the cow has (three for INRAE, four for MmCows).

| Level | Score | Team's rule | Next check if monitored |
|---|---|---|---|
| Normal | S < 1 | (case ends) | – |
| Low | 1 ≤ S < 3 | monitor | 24 h |
| Medium | 3 ≤ S < 6 | monitor | 12 h |
| High | 6 ≤ S < 8 | monitor | 6 h |
| Urgent | S ≥ 8 | **call vet now** (safety rule) | vet's 24 h treatment window |

## 4. MDP formulation

| Element | Definition |
|---|---|
| **State** | Priority level (Low, Medium, High, Urgent) × case age group (< 24 h, 24–72 h, > 72 h since the cow was last Normal) = 12 sick states + Normal |
| **Actions** | 0 = call vet now · 1 = monitor at the priority's interval. Urgent cows always get the vet (masked action). |
| **Transition** | Each 6-hour step follows the **real natural course** counted from untreated training cows, P(s′ \| s, age). During the vet's 24 h window, each step is then one level better with probability `VET_EFFECT` (default 0.3, the only assumption; confirmed by the mentor). |
| **Reward** | Per decision: $R = -c(a) + \sum_{j} \gamma^{j}\,[\mathrm{sign}(s_{t+j} - s_{t+j+1}) + w(s_{t+j})]$ |
| Action cost c(a) | vet 0.3 · check every 6 h 0.06 · every 12 h 0.03 · every 24 h 0 |
| Welfare cost w(s) per 6 h | Low 0 · Medium −0.15 · High −0.5 · Urgent −1.0 |
| **Discount** | γ = 0.95 per 6 hours; a decision lasting k steps is discounted by γ^k (semi-MDP) |
| **Episode** | One sick cow until she is Normal (terminal) or 14 days (56 steps, truncated) |

The natural course is smoothed for rare long cases:

$$P(s' \mid s, \text{age}) = \frac{N(s \to s' \mid \text{age}) + 20\,\bar P(s' \mid s)}{N(s \mid \text{age}) + 20}$$

## 5. Agents

### 5.1 PPO (main agent)

- **Actor and critic:** tables over the 15 discrete states (`nn.Embedding`), 2 logits and 1 value per state.
- **Rollouts:** 64 episodes per iteration. Training episodes start from real sick snapshots of training cows, drawn evenly across the 12 level × age states, so the agent also practises on the rare long cases.
- **Update:** Monte Carlo return $G_t$ with per-decision discount, advantage $A_t = G_t - V(s_t)$ (normalised), 4 epochs of the clipped objective $-\min(r_t A_t,\ \mathrm{clip}(r_t, 0.8, 1.2)\,A_t)$ plus $0.5\,(V(s_t) - G_t)^2$, Adam lr 0.03.
- **Training:** 1,000 iterations × 3 seeds (0, 1, 2).
- **Baseline (non-RL):** the team's priority rule: vet only for Urgent, monitor everything else.

### 5.2 Tabular Q-learning (same simulator)

- **Q-table:** 15 states × 2 actions (vet, monitor), the same MDP, reward and simulator as PPO. Urgent states allow only the vet.
- **Update:** after every decision, $Q(s,a) \leftarrow Q(s,a) + \alpha\,[R + \gamma^{k}\max_{a'} Q(s',a') - Q(s,a)]$; only the reward when the cow reaches Normal; the 14-day limit is a truncation, so it still bootstraps.
- **Training:** α = 0.02, ε-greedy with ε = 0.1 (random tie-breaking), 50,000 episodes × 5 seeds (0–4). Episodes start from training cows' sick snapshots, drawn evenly across states.
- **Evaluation:** greedy policy (monitor on ties), the same held-out snapshots and evaluation seed (100) as PPO.

### 5.3 Offline Double DQN (real data only, no simulator)

A value-based twin of the approach that learns only from real farm records, with no assumed vet effect.

- **Actions:** 4 instead of 2: call vet now, monitor 6 h, monitor 12 h, monitor 24 h (Urgent: vet only, masked in both the policy and the target).
- **State:** 15 numbers: level one-hot, S ÷ 10, the four flags, the four z-scores, whether drinking was measured, hours since last Normal, health record in the previous 7 days.
- **Data:** monitor transitions are each untreated cow's real state 1, 2 or 4 steps later; vet transitions exist only where the farm really recorded a health event within 24 h. Cows are split 70 / 30 (216 training, 92 held-out cows).
- **Learner:** Q-network with 2 × 64 tanh units, replay buffer = all real training transitions (fixed), target network copied every C = 500 steps, Double DQN target $y = R + \gamma^{k}(1-d)\,q(s', \arg\max_a q(s',a;\theta);\theta^-)$, Huber loss, Adam lr 5·10⁻⁴, batch 512, 20,000 steps × 3 seeds. Plain DQN (max target) is trained with the same seeds as a baseline.
- **Evaluation:** off-policy, with fitted Q evaluation (FQE) on the held-out cows' real transitions, against the priority rule and three fixed baselines.

## 6. Evaluation

Cows are split 80 / 20 into training and held-out cows (whole cows, so held-out cows are completely new). All policies are scored on the same simulated futures (fixed seed) starting from held-out cows' real snapshots, using each policy's most likely action. The notebook reports:

1. **Simulator check:** 6-hour better / same / worse rates of the simulator against real held-out untreated cows.
2. **Training curves:** 50-iteration average return, mean and min–max band over 3 seeds, against the rule.
3. **Held-out results:** discounted return, vet calls per case, days to Normal, share not Normal after 14 days, for the rule and each seed (mean ± std).
4. **Per-state results:** where PPO beats the rule and where it doesn't.
5. **Learned policy:** P(vet) per state, mean ± std over seeds.
6. **Ablation:** full retraining with vet effect 0.1 and 0.5.
7. **Real review:** recommendations for real held-out cows at one moment, next to what the farm actually did.

## 7. Results

The three approaches were run in separate Kaggle sessions, and the runs did not all use the same data:

| Notebook | Data in the run | Held-out cows | Scored by |
|---|---|---|---|
| PPO | INRAE farm 4 + MmCows | 62 | simulator, vet effect 0.3 |
| Q-learning | INRAE farm 4 only (MmCows download failed) | 60 | simulator, vet effect 0.3 |
| Offline Double DQN / DQN | INRAE farm 4 + MmCows (behaviour only, no health records loaded) | 92 | FQE on real held-out transitions |

So each method is compared first with the priority rule **in its own run**. Simulator returns and FQE values are on different scales and cannot be compared directly.

### 7.1 PPO (simulator, INRAE + MmCows)

**Held-out cows**

| Policy | Return | Vet calls per case | Days to Normal | Not Normal after 14 days |
|---|---|---|---|---|
| Priority rule | 0.670 | 0.037 | 0.446 | 0 |
| PPO (mean ± std, 3 seeds) | **0.679 ± 0.000** | 0.082 | 0.443 | 0 |

**Learned policy:** call the vet for High cows whose case has lasted more than 24 hours (P(vet) 0.997 for 24–72 h and 1.000 for > 72 h, the same in all seeds); monitor all other non-urgent cows (P(vet) ≤ 0.006).

**Where it helps:** High cows sick 1–3 days (return −0.038 → 0.180) and more than 3 days (−0.897 → 0.070). Long Low and Medium cases also gain a little (+0.053 and +0.062 for > 72 h). For young cases it behaves like the rule (differences within ±0.01, which is evaluation noise).

**Where it fails or is uncertain:** the simulator is least certain for cases over 3 days, which rest on few real steps (for High > 72 h, 24 % of simulated steps get better against 36 % for real held-out cows), and this is exactly where PPO changes the most.

**Ablation (vet effect)**

| Vet effect | Rule return | PPO return | PPO vet calls | P(vet), High 1–3 days | P(vet), Medium 1–3 days |
|---|---|---|---|---|---|
| 0.1 | 0.671 | 0.666 ± 0.002 | 0.058 | 0.34 | 0.00 |
| 0.3 | 0.670 | 0.679 ± 0.000 | 0.082 | 1.00 | 0.01 |
| 0.5 | 0.670 | 0.686 ± 0.002 | 0.100 | 1.00 | 0.38 |

The weaker the vet, the less PPO calls it. With a weak vet (0.1) PPO is slightly **below** the rule. With a strong vet it also starts calling the vet for Medium cows sick 1–3 days.

### 7.2 Tabular Q-learning (simulator, INRAE farm 4 only)

**Held-out cows** (the PPO row is the earlier PPO test run on the same INRAE-only data, so all three rows are comparable)

| Policy | Return | Vet calls per case | Days to Normal | Not Normal after 14 days |
|---|---|---|---|---|
| Priority rule | 0.645 | 0.046 | 0.449 | 0 |
| Q-learning (mean ± std, 5 seeds) | **0.658 ± 0.003** | 0.101 ± 0.037 | 0.444 | 0 |
| PPO (mean ± std, 3 seeds, same data) | **0.658 ± 0.002** | 0.116 | 0.443 | 0 |

Q-learning reaches the same return as PPO on the same data. Its seeds vary more in how often they call the vet (0.057 to 0.160).

**Learned policy** (Q-table averaged over seeds; votes = seeds choosing the vet out of 5)

| Priority | < 24 h | 24–72 h | > 72 h |
|---|---|---|---|
| Low | monitor (0/5) | monitor (0/5) | monitor (2/5) |
| Medium | monitor (0/5) | monitor (1/5) | monitor (2/5) |
| High | monitor (0/5) | **vet (4/5)** | **vet (5/5)** |
| Urgent | vet (safety rule) | vet (safety rule) | vet (safety rule) |

This is the same policy PPO learned: vet for High cows sick more than 24 hours, monitor otherwise.

**Where it helps:** High 24–72 h (return −0.017 → 0.161), High > 72 h (−0.901 → 0.048) and Medium > 72 h (+0.050). Elsewhere it is within ±0.01 of the rule.

**Exploration (ε)**

| ε | Held-out return | Std | Vet calls |
|---|---|---|---|
| 0.01 | 0.593 | 0.014 | 0.563 |
| 0.1 | **0.658** | 0.003 | 0.101 |
| 0.5 | 0.656 | 0.004 | 0.113 |
| decaying 1 / (1 + episode / 1000) | 0.655 | 0.003 | 0.162 |

With almost no exploration (ε = 0.01) Q-learning gets stuck calling the vet too often (0.56 calls per case) and falls below the rule.

**Ablation (vet effect)**

| Vet effect | Rule return | Q-learning return | Vet calls |
|---|---|---|---|
| 0.1 | 0.636 | 0.636 ± 0.006 | 0.097 |
| 0.3 | 0.645 | 0.658 ± 0.003 | 0.101 |
| 0.5 | 0.642 | 0.657 ± 0.019 | 0.211 |

As with PPO, the gain disappears when the vet helps little and the vet is called more when it helps more.

### 7.3 Offline Double DQN and DQN (real transitions only, FQE)

**Held-out cows** (value estimated by FQE at the start of each held-out case; all policies keep the Urgent → vet rule)

| Policy | Held-out value (FQE) | Share of vet calls | Checks per day |
|---|---|---|---|
| Priority rule (Urgent vet, High 6 h, Medium 12 h, Low 24 h) | 0.716 | 0.029 | 1.75 |
| Vet for High too, 24 h otherwise | 0.739 | 0.141 | 0.86 |
| Monitor every 6 h | 0.678 | 0.029 | 3.88 |
| Monitor every 24 h | **0.797** | 0.029 | 0.97 |
| Offline Double DQN (mean ± std, 3 seeds) | 0.777 ± 0.018 | 0.052 | 1.28 |
| Offline DQN (mean ± std, 3 seeds) | 0.776 ± 0.022 | 0.047 | 1.41 |

Both learners beat the team's rule (+0.06) but **not** the simple "monitor every 24 h" baseline (0.797). In the real records, most cows recover on their own, so checking less often costs nothing and saves staff time, and the networks have learned mostly that.

**Learned policy** (share of held-out states, averaged over Double DQN seeds)

| Priority | Vet | Monitor 6 h | Monitor 12 h | Monitor 24 h |
|---|---|---|---|---|
| Low | 0.00 | 0.09 | 0.02 | 0.89 |
| Medium | 0.05 | 0.06 | 0.04 | 0.86 |
| High | 0.00 | 0.31 | 0.09 | 0.60 |
| Urgent | 1.00 | 0 | 0 | 0 |

Unlike the simulator agents, offline Double DQN **never calls the vet for High cows**. In the real held-out records, High cows the farm treated got better less often than untreated ones (61 % against 75–91 %; mean reward −0.87 against +0.16 to +0.33), because farms treat only the cows that are really sick. A learner using only real data cannot separate the effect of the vet from this selection.

**Overestimation check:** Double DQN and DQN behave the same here. Both *under*estimate their held-out value by about 0.09 (own estimate 0.689 and 0.690 against FQE 0.777 and 0.776). Re-training with C = 1 (no target network) changes the FQE value only from 0.756 to 0.750, so on this data neither the Double DQN target nor the target network makes a measurable difference.

### 7.4 Summary

| Approach | Data / scoring | Rule | Agent | Gain over rule | Main learned behaviour |
|---|---|---|---|---|---|
| PPO | Simulator, INRAE + MmCows | 0.670 | 0.679 ± 0.000 | +0.009 | Vet for High > 24 h |
| Q-learning | Simulator, INRAE only | 0.645 | 0.658 ± 0.003 | +0.013 | Vet for High > 24 h |
| PPO (same data as Q-learning) | Simulator, INRAE only | 0.645 | 0.658 ± 0.002 | +0.013 | Vet for High > 24 h |
| Offline Double DQN | Real transitions, FQE | 0.716 | 0.777 ± 0.018 | +0.061 | Monitor 24 h almost everywhere, no vet for High |
| Offline DQN | Real transitions, FQE | 0.716 | 0.776 ± 0.022 | +0.060 | Same as Double DQN |

In the simulator, PPO and Q-learning agree on both the return and the policy, so the result does not depend on the learner. In the offline setting, the gain over the rule comes from checking less often, not from calling the vet, and a fixed "monitor every 24 h" rule does even better.

## 8. Repository layout

```
.
├── README.md
├── Dockerfile
├── requirements.txt              pinned library versions
├── evaluate.py                   default entry point: loads saved models, evaluates, prints results
├── notebook/
│   ├── ppo-approach.ipynb        full pipeline: data, simulator, training, evaluation (Kaggle)
│   ├── qlearning-approach.ipynb  tabular Q-learning in the same simulator
│   └── ddqn-approach.ipynb       offline Double DQN + DQN baseline on real transitions
├── outputs_qlearning/            produced by the Q-learning notebook
│   ├── farmpulse_qlearning.npz        Q-tables and training history per seed, transition table
│   ├── qlearning_results_heldout.csv
│   ├── qlearning_results_by_state.csv
│   ├── qlearning_policy.csv
│   ├── qlearning_epsilon.csv
│   └── qlearning_ablation_vet_effect.csv
├── outputs_ddqn/                 produced by the Double DQN notebook
│   ├── offline_{ddqn,dqn}_seed{0,1,2}.pt       Q-network weights per seed
│   ├── offline_{ddqn,dqn}_seed{0,1,2}_history.csv
│   ├── heldout_evaluation.csv
│   ├── overestimation_check.csv
│   ├── learned_policy.csv
│   ├── priority_action_review.csv
│   └── real_transitions.csv
└── outputs/                      produced by the PPO notebook
    ├── farmpulse_ppo_seed{0,1,2}.pt   actor, critic and training history per seed
    ├── farmpulse_simulator.npz        transition table, start states, vet effect
    ├── farmpulse_records.csv          6-hourly levels of every cow
    ├── results_heldout.csv
    ├── results_by_state.csv
    ├── learned_policy.csv
    ├── ablation_vet_effect.csv
    └── simulator_check.csv
```

## 9. How to run

### Docker (evaluation only, no training)

```bash
docker pull <dockerhub-user>/dsai402-2627-<team-name>:final
docker run --rm <dockerhub-user>/dsai402-2627-<team-name>:final
```

The container loads the saved PPO weights and the simulator built from real data, evaluates the priority rule and the three PPO seeds on the held-out cows, and prints the results tables and the learned policy. It runs on CPU only, needs no internet and finishes in under 5 minutes.

To build it yourself:

```bash
docker build -t <dockerhub-user>/dsai402-2627-<team-name>:final .
docker push <dockerhub-user>/dsai402-2627-<team-name>:final
```

### Notebook (full pipeline with training)

1. Open `notebook/ppo-approach.ipynb` on Kaggle (CPU is enough, Internet on).
2. Add the inputs `alimohab/rl-data` and, if available, `alimohab/farmpulse-mmcows`.
3. Run all cells (about 10 minutes on Kaggle CPU). Results and weights are written to `/kaggle/working/outputs`.

## 10. Reproducibility

- Fixed seeds: data split `random_state=42`, behaviour classifier `SEED = 7`, PPO seeds 0, 1, 2, Q-learning seeds 0–4, evaluation seed 100; Double DQN / DQN seeds 100, 101, 102 and FQE seed 7.
- Library versions are pinned in `requirements.txt`; the Docker image uses the same versions, so the printed numbers match across machines.
- CPU only (`torch.set_num_threads(2)`), no GPU code.

## 11. Limitations

- **The vet effect is an assumption.** Real records can't show what a vet visit does, because farms only treat cows that are really sick (an offline PPO on real records alone learned nothing beyond the rule for this reason). The ablation shows how the policy depends on this number, and the mentor confirms the value used.
- **The levels come from behaviour only.** The severity score is a behavioural alert, not a diagnosis; INRAE has no drinking data, so INRAE cows use three measures.
- **MmCows is small** (10 cows, about two weeks), and its behaviour labels come from a classifier (drinking precision 0.58 and recall 0.49 on unseen cows).
- **Rare long cases.** Few real cows stay sick for more than 3 days, so the simulator is least certain exactly where the agent changes the most.
- **The runs are not on identical data.** The Q-learning run did not load MmCows and the Double DQN run loaded no MmCows health records, so the methods are compared with the rule in their own run; a final comparison should rerun all three notebooks on the same data.
- **Offline Double DQN is limited by the farm's own decisions.** Vet transitions exist only where the farm treated (398 training transitions against 47,272 per monitor action), so its vet Q-values are mostly extrapolation, and FQE scores of policies that call the vet more than the farm did are less reliable.
- FarmPulse recommends; every vet call still needs a person's approval. It is not a validated veterinary decision system.

## 12. Mentor verification

`<Mentor name, role>` reviewed the output of the container on `<date>`:

> `<mentor's comment on whether the recommendations are reasonable for the domain, and on the vet effect value>`

## 13. References and licences

- INRAE dataset: doi [10.15454/52J8YS](https://doi.org/10.15454/52J8YS). Cite as required by the data repository.
- MmCows: Vu et al., *MmCows: A Multimodal Dataset for Dairy Cattle Monitoring*, NeurIPS 2024 Datasets and Benchmarks. Licence CC BY-NC-SA 4.0, so the MmCows subset is used for non-commercial, academic purposes only and kept in a private dataset.
- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017.
- Watkins and Dayan, *Q-learning*, Machine Learning, 1992.
- Mnih et al., *Human-level control through deep reinforcement learning*, Nature, 2015.
- van Hasselt, Guez and Silver, *Deep Reinforcement Learning with Double Q-learning*, AAAI 2016.
- DSAI 402 Lecture 8 (Q-learning), Lecture 9 (DQN), Lecture 11 (PPO).