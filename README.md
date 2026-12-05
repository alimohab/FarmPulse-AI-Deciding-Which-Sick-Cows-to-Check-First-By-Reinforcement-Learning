# FarmPulse-AI-Deciding-Which-Sick-Cows-to-Check-First-By-Reinforcement-Learning
# FarmPulse AI: PPO for Fattening-Cow Care

Team: `04` · Track: `Scientist` · Mentor: `Mohamed Gaber`

FarmPulse watches each cow's behaviour, gives her a priority level and decides, for every sick cow, whether to **call the vet now** or **keep monitoring** at the interval her priority sets. The decision policy is trained with **PPO** in a simulator built from real farm data (INRAE + MmCows), compared with the team's priority rule on held-out cows, across three seeds and under different assumptions about how much the vet helps.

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

## 5. Agent: PPO

- **Actor and critic:** tables over the 15 discrete states (`nn.Embedding`), 2 logits and 1 value per state.
- **Rollouts:** 64 episodes per iteration. Training episodes start from real sick snapshots of training cows, drawn evenly across the 12 level × age states, so the agent also practises on the rare long cases.
- **Update:** Monte Carlo return $G_t$ with per-decision discount, advantage $A_t = G_t - V(s_t)$ (normalised), 4 epochs of the clipped objective $-\min(r_t A_t,\ \mathrm{clip}(r_t, 0.8, 1.2)\,A_t)$ plus $0.5\,(V(s_t) - G_t)^2$, Adam lr 0.03.
- **Training:** 1,000 iterations × 3 seeds (0, 1, 2).
- **Baseline (non-RL):** the team's priority rule: vet only for Urgent, monitor everything else.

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

> Numbers below are from a test run on INRAE farm 4 only. **Replace them with the numbers from the final Kaggle run (with MmCows) before submitting.**

**Held-out cows**

| Policy | Return | Vet calls per case | Days to Normal |
|---|---|---|---|
| Priority rule | 0.645 | 0.046 | 0.449 |
| PPO (mean ± std, 3 seeds) | **0.658 ± 0.002** | 0.116 | 0.443 |

**Learned policy:** call the vet for High cows whose case has lasted more than 24 hours (P(vet) ≥ 0.99 in all seeds); monitor all other non-urgent cows.

**Where it helps:** High cows sick 1–3 days (return −0.017 → 0.189) and more than 3 days (−0.901 → 0.052). For young cases it behaves like the rule.

**Where it fails or is uncertain:** for Medium cows sick 1–3 days the seeds disagree (P(vet) 0.33 ± 0.46) and PPO is slightly below the rule (−0.023). The simulator is least certain for cases over 3 days, which rest on few real steps.

**Ablation (vet effect)**

| Vet effect | Rule return | PPO return | P(vet), High 1–3 days |
|---|---|---|---|
| 0.1 | 0.636 | 0.637 | 0.01 |
| 0.3 | 0.645 | 0.658 | 1.00 |
| 0.5 | 0.642 | 0.666 | 0.99 |

The weaker the vet, the less PPO calls it and the smaller its gain; with a strong vet it also starts calling the vet for long Medium cases.

## 8. Repository layout

```
.
├── README.md
├── Dockerfile
├── requirements.txt              pinned library versions
├── evaluate.py                   default entry point: loads saved models, evaluates, prints results
├── notebook/
│   └── ppo-approach.ipynb        full pipeline: data, simulator, training, evaluation (Kaggle)
└── outputs/                      produced by the notebook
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

- Fixed seeds: data split `random_state=42`, behaviour classifier `SEED = 7`, PPO seeds 0, 1, 2, evaluation seed 100.
- Library versions are pinned in `requirements.txt`; the Docker image uses the same versions, so the printed numbers match across machines.
- CPU only (`torch.set_num_threads(2)`), no GPU code.

## 11. Limitations

- **The vet effect is an assumption.** Real records can't show what a vet visit does, because farms only treat cows that are really sick (an offline PPO on real records alone learned nothing beyond the rule for this reason). The ablation shows how the policy depends on this number, and the mentor confirms the value used.
- **The levels come from behaviour only.** The severity score is a behavioural alert, not a diagnosis; INRAE has no drinking data, so INRAE cows use three measures.
- **MmCows is small** (10 cows, about two weeks), and its behaviour labels come from a classifier (drinking precision 0.58 and recall 0.49 on unseen cows).
- **Rare long cases.** Few real cows stay sick for more than 3 days, so the simulator is least certain exactly where the agent changes the most.
- FarmPulse recommends; every vet call still needs a person's approval. It is not a validated veterinary decision system.

## 12. Mentor verification

`<Mentor name, role>` reviewed the output of the container on `<date>`:

> `<mentor's comment on whether the recommendations are reasonable for the domain, and on the vet effect value>`

## 13. References and licences

- INRAE dataset: doi [10.15454/52J8YS](https://doi.org/10.15454/52J8YS). Cite as required by the data repository.
- MmCows: Vu et al., *MmCows: A Multimodal Dataset for Dairy Cattle Monitoring*, NeurIPS 2024 Datasets and Benchmarks. Licence CC BY-NC-SA 4.0, so the MmCows subset is used for non-commercial, academic purposes only and kept in a private dataset.
- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017.
- DSAI 402 Lecture 11 (PPO).