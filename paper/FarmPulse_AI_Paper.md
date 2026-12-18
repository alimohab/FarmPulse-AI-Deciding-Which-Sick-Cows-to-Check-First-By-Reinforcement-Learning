# FarmPulse AI: Reinforcement Learning for Follow-up Decisions on Dairy Cows with Behaviour Alerts

*Ali Mohab, Mohamed Khaled, Mohamed Hatem, Mazen Ahmed*

*Reinforcement Learning course project, Team 04, Scientist track, December 2026*

## Abstract

A sick cow often eats less, walks less or lies down more before anyone notices. Many such changes also clear up on their own, so calling a veterinarian for every alert is wasteful. We study the follow-up decision: for a cow whose behaviour has raised an alert, call the vet now, or check her again in 6, 12 or 24 hours. We turn hourly behaviour of 309 cows into a severity score and priority levels, build a simulator from the training cows' real hour-to-hour level changes with a memory of recent severity, and train PPO, tabular Q-learning and Double DQN, all written in NumPy. In the simulator, the exact return is 0.701 for the team's priority rule, 0.730 to 0.741 for the three agents and 0.748 for the best possible policy. All agents beat the rule. A much simpler policy, checking every cow again in 24 hours, reaches 0.733: only PPO is clearly above it inside the training simulator, and no agent is clearly above it in a second simulator built from unseen cows. The severity score itself is only slightly better than chance at finding recorded health events (AUPRC 0.0061 against 0.0045). The results therefore say how follow-up should be timed inside a data-based simulator; they are not evidence of earlier disease detection on a farm.

## 1. Introduction

On a dairy farm, staff cannot examine every cow every day. Activity sensors can flag a cow whose behaviour differs from her own usual days, but a flag does not say what to do next. Calling the vet for every flag costs money and time; waiting too long lets a real problem get worse. The choice made now changes what happens later, and its value is only seen hours or days afterwards. This makes it a sequential decision problem, which reinforcement learning (RL) is designed for [1].

Our research question is: **can an RL agent choose between calling the vet and checking again later better than a fixed priority rule and simple baselines, in a simulator built from real cow data?** Our proposal also aimed at choosing which cows to check first under a daily limit. That herd-level problem is not solved here and is described in Section 11.

The contributions of this work are:

- A decision problem with four actions, built on a severity score from hourly behaviour, with all data split by cow.
- A one-hour simulator counted from real transitions, with an illness load that makes long alerts behave more like those of real cows.
- Three RL algorithms written from scratch, compared with simple baselines, a library DQN and the exact best policy.
- Tests of how far the conclusions hold: paired evaluation, unseen cows, the assumed vet effect, the reward weights, and the severity score against recorded health events.
- An account of four versions of the simulator and what each one changed.

## 2. Related work

**Behaviour as a health signal.** Activity data recorded by positioning or sensor systems has been used to detect abnormal behaviour in cows. Wagner et al. [2] applied machine learning to cows with induced sub-acute ruminal acidosis and reported that the best model found 83% of cases but also produced many false positives. Lardy et al. [3] used activity time series to detect and tell apart pathological, reproductive and stress conditions, and noted that sensitivity still had to improve for farm use. The data we use for farm 4 comes from the public dataset described by Lardy et al. [4].

**Sequential decisions in animal health.** Dynamic programming has been used to value decisions about clinical mastitis in dairy cows [5]. Markov decision processes have been used to coordinate disease control in pig herds [6], and RL has been used to learn state-dependent responses to livestock disease outbreaks [7]. These works optimise treatment, herd or regional policies; our question is the timing of one cow's follow-up after a behaviour alert.

**Algorithms.** We use Proximal Policy Optimization [8] with generalised advantage estimation [9], Q-learning [10] and SARSA [11], and Double DQN [12], which builds on DQN [13]. Stable Baselines3 [14] is used only to check our DQN code.

## 3. Data and behavioural severity score

**Sources.** Farm 4 is a commercial farm from the INRAE dataset [4] (299 cows, hourly eating, walking and resting time, with health events recorded by staff). Farm 5 is MmCows [15] (10 cows, which also has drinking). The other INRAE farms are experimental or were not used.

**Split.** Cows, not hours, are split, so no cow appears in two sets.

**Table 1. Data used by version 4.**

| Set | Cows | Hourly snapshots | Cases | Used for |
|---|---|---|---|---|
| Training | 216 | 1,503,835 | 45,455 | simulator and agent training |
| Validation | 31 | 205,925 | 6,164 | model choices and checkpoint |
| Test | 62 | 440,390 | 13,310 | reported results |

**Severity score.** Each hour, every measure is summed over the last 24 hours and compared with the same cow at the same hour on the previous 1 to 7 days (at least 3), as a robust z-score (median and median absolute deviation). A measure is flagged when it moves the unhealthy way by more than 2: eating, walking or drinking down, lying up. The score is

> S = 10 · Σ λₖ xₖ / Σ λₖ,   λ = walking 0.15, eating 0.25, lying 0.15, drinking 0.15

where xₖ is 1 for a flagged measure and 0 otherwise, and the sums run over the measures the cow has. The levels and the team's priority rule are in Table 2. A **case** starts at the first hour a cow is not Normal and ends after 6 Normal hours in a row.

**Table 2. Priority levels and the rule used as the main baseline.**

| Level | Score | Priority rule |
|---|---|---|
| Normal | S < 1 | no decision |
| Low | 1 ≤ S < 3 | check again in 24 h |
| Medium | 3 ≤ S < 6 | check again in 12 h |
| High | 6 ≤ S < 8 | check again in 6 h |
| Urgent | S ≥ 8 | call the vet now (safety rule) |

## 4. Problem formulation

![Figure 1. From behaviour records to a suggestion.](figures/pipeline.png)

*Figure 1. From behaviour records to a suggestion.*

**Table 3. The Markov decision process.**

| Element | Definition |
|---|---|
| State seen by the agent | priority level (Low to Urgent) × case age (< 24 h, 24 to 72 h, > 72 h): 12 sick states, plus Normal |
| Actions | call the vet (covers 24 h), check in 6, 12 or 24 h; Urgent cows always get the vet |
| Time step | 1 hour; a decision lasts until its interval ends (longer if the cow only looks Normal then) |
| Action cost | vet 0.3, check in 6 h 0.06, in 12 h 0.03, in 24 h 0 |
| Welfare cost per 6 h | Low 0, Medium −0.15, High −0.5, Urgent −1.0 |
| Discount | γ = 0.95 per 6 hours, so 0.95^(1/6) per hourly step |
| End | 6 Normal hours in a row, or 14 days |

The reward of a decision that lasts k hours is

> r = −c(a) + Σⱼ γʲ [ sign(lⱼ − lⱼ₊₁) + w(lⱼ) / 6 ],   j = 0 … k−1

where lⱼ is the level in hour j, c(a) the action cost and w the welfare cost. The first term rewards each hour in which the level improves and penalises each hour in which it worsens, whatever the size of the change.

## 5. Simulator

**Natural course.** The chance of the next hour's level is counted from the training cows, using only 1-hour steps with no recorded health event (283,939 sick steps), given the current level, the illness load and the case age. Rare combinations are smoothed with 20 pseudo-counts from pooled rows. After an hour that looks Normal, separate probabilities give the chance of falling sick again.

**Illness load.** A counter from 0 to 48 gives the simulator a memory: each hour it changes by −3 (Normal), −1 (Low), +1 (Medium) or +2 (High or Urgent). The agents do not see it. The weights were chosen on validation cows.

**Vet effect.** During the 24 hours after a vet call, the cow gets one level better with probability 0.3 per 6 hours (0.05 per hour), on top of the natural course. Real records cannot show what a visit does, so this value is an assumption and is varied in Section 8.5.

**Validation against real cows.** Over all sick states and 6, 12 and 24 hours ahead, the average error in the share of test cows still sick is 0.069 with the illness load and 0.131 without it. For cows High and sick for 24 to 72 hours, 31% are still High or Urgent a day later, against 19% in the simulator and 3% without the load (Figure 2). The simulator is closer to real cows, not exact.

![Figure 2. Cows High and sick for 24 to 72 hours: real test cows against the simulator.](figures/simulator_check.png)

*Figure 2. Cows High and sick for 24 to 72 hours: real test cows against the simulator.*

## 6. Agents and baselines

**Table 4. Training settings. Each algorithm is trained with seeds 0, 1 and 2; the checkpoint is chosen on validation cows.**

| Agent | Model | Decisions per seed | Main settings |
|---|---|---|---|
| PPO | actor and critic, one-hot state, 2 × 64 units | 150,000 | GAE λ 0.95, clip 0.2, rollout 2,048, 10 epochs, batch 256, entropy 0.01, learning rates 3e-4 and 1e-3 |
| Q-learning | table of states × actions | 200,000 | α = 1/(1+n)^0.6 (at least 0.005), ε from 1 to 0.05 over 60% of training |
| Double DQN | 15 → 64 → 64 → 4 | 60,000 | buffer 50,000, batch 128, learning rate 1e-3, target copy every 500 steps, Huber loss |

The baselines are the priority rule, a random choice, always calling the vet and always checking in 24 hours. A Stable Baselines3 DQN (not a Double DQN) with matched settings checks our implementation. The **best possible policy** is computed by value iteration over everything the simulator uses, including the illness load and the exact case age, which the agents do not see; it is an upper bound.

## 7. Evaluation protocol

- **Start states** are random sick hours of test cows, so long cases weigh more than short ones. The transition probabilities come from training cows.
- **Exact return.** Because the transitions are known, each policy's expected discounted return is computed without sampling. This is the main measure.
- **Sampled return.** Ten evaluation seeds (100 to 109) of 2,000 cases, which also give vet calls and checks per case.
- **Paired comparison.** Case i of a seed has the same start and the same random numbers under every policy. Differences are averaged per seed and given a 95% t-interval over the 10 seeds.
- **Unseen cows.** A second simulator is built from the 62 test cows only, with intervals from resampling cows 200 times.

## 8. Results

### 8.1 Main comparison

**Table 5. Version 4 results. Share of the possible gain: 0% is the priority rule, 100% the best possible policy.**

| Policy | Exact return | Sampled return | Vet calls per case | Checks per case | Share of possible gain |
|---|---|---|---|---|---|
| Random choice | 0.641 | 0.634 | 0.400 | 1.03 | below the rule |
| Always call the vet | 0.521 | 0.520 | 1.156 | 0.00 | below the rule |
| Priority rule | 0.701 | 0.691 | 0.053 | 1.48 | 0% |
| Always check in 24 h | 0.733 | 0.719 | 0.038 | 1.16 | 68% |
| Q-learning | 0.730 | 0.718 | 0.075 | 1.24 | 62% |
| Double DQN | 0.735 | 0.723 | 0.072 | 1.19 | 72% |
| SB3 DQN (not Double) | 0.736 | 0.725 | 0.074 | 1.15 | 75% |
| PPO | 0.741 | 0.726 | 0.119 | 1.06 | 84% |
| Best possible | 0.748 | 0.731 | 0.114 | 1.07 | 100% |

![Figure 3. Exact return of each policy.](figures/exact_returns.png)

*Figure 3. Exact return of each policy.*

All three agents beat the priority rule. PPO calls the vet 2.2 times as often as the rule and Double DQN 1.4 times. Always checking in 24 hours already captures 68% of the possible gain, with the fewest vet calls, so much of the agents' advantage over the rule comes from checking less often. Our DQN and the library DQN give nearly the same return (0.735 and 0.736).

### 8.2 Paired comparison

**Table 6. Paired differences in return (same cases and random numbers for every policy), 95% intervals over 10 seeds.**

| Agent | Gain over priority rule | Seeds above 0 | Gain over always 24 h | Seeds above 0 |
|---|---|---|---|---|
| PPO | +0.042 ± 0.005 | 10 of 10 | +0.007 ± 0.005 | 8 of 10 |
| Q-learning | +0.030 ± 0.002 | 10 of 10 | -0.005 ± 0.003 | 0 of 10 |
| Double DQN | +0.035 ± 0.003 | 10 of 10 | +0.000 ± 0.003 | 5 of 10 |

Each agent beats the rule in every seed. Against always checking in 24 hours, PPO is slightly better (+0.007), Double DQN is equal and Q-learning is worse (-0.005).

### 8.3 What the agents learned

**Table 7. Choice in each state. Three entries are the three training seeds. For the best policy: share of test cases per choice.**

| State | Rule | PPO | Q-learning | Double DQN | Best possible |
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
| Urgent, <24h | vet | vet | vet | vet | vet 100% |
| Urgent, 24-72h | vet | vet | vet | vet | vet 100% |
| Urgent, >72h | vet | vet | vet | vet | vet 100% |

For Low cows the agents mostly keep the rule's 24 hours, and for Medium cows they mostly wait 24 hours where the rule checks after 12. For High cows sick more than 72 hours all call the vet. For newly High cows they mostly wait 24 hours where the rule checks after 6; a veterinarian should review this before any use. Checking such cows every 6 hours instead lowers the gain over the rule of the agents' common policy from 0.040 to 0.035.

### 8.4 Unseen cows

**Table 8. Trained policies in a simulator built only from test cows (exact return, 95% intervals from resampling cows).**

| Policy | Gain over priority rule | Gain over always 24 h |
|---|---|---|
| Always check in 24 h | +0.032 (+0.029 to +0.034) |  |
| PPO | +0.041 (+0.028 to +0.054) | +0.010 (-0.002 to +0.021) |
| Q-learning | +0.032 (+0.022 to +0.042) | +0.000 (-0.008 to +0.009) |
| Double DQN | +0.037 (+0.027 to +0.047) | +0.005 (-0.003 to +0.014) |

Each agent's gain over the rule stays above zero. No agent's gain over always checking in 24 hours is certain, including PPO's: the result depends on which cows were studied.

### 8.5 Sensitivity

**Vet effect.** The trained policies are scored with other vet effects (Figure 4). PPO is the best of the five only if a visit works at least about as well as assumed; below that, the 24-hour check is better.

![Figure 4. Exact return when the vet effect differs from the assumed 0.3.](figures/vet_effect.png)

*Figure 4. Exact return when the vet effect differs from the assumed 0.3.*

**Table 9. Reward-weight ablation: agents retrained with scaled costs; share of the possible gain for those costs.**

| Vet cost × | Check costs × | Always 24 h | PPO | Q-learning | Double DQN |
|---|---|---|---|---|---|
| 0.5 | 0.5 | 31% | 74% | 40% | 63% |
| 0.5 | 1 | 49% | 63% | 60% | 80% |
| 0.5 | 2 | 67% | 86% | 86% | 87% |
| 1 | 0.5 | 51% | 67% | 31% | 64% |
| 1 | 1 | 68% | 84% | 62% | 72% |
| 1 | 2 | 81% | 90% | 78% | 90% |
| 2 | 0.5 | 89% | 75% | 33% | 73% |
| 2 | 1 | 94% | 94% | 68% | 74% |
| 2 | 2 | 97% | 98% | 76% | 90% |

All retrained agents beat the priority rule in all nine settings. Whether they beat always checking in 24 hours depends mostly on the vet cost: with a cheaper vet they do, with a dearer vet they mostly behave like it or fall below it.

### 8.6 Does the severity score find recorded health events?

**Table 10. The priority level against recorded health events (hourly data, farms 4 and 5; 207 events in 128 cows).**

|  | Low+ | Medium+ | High+ | Urgent+ |
|---|---|---|---|---|
| Share of hours with a record that are alerted | 29% | 21% | 9% | 1% |
| Share of all hours alerted | 19% | 11% | 3% | 1% |
| Events with an alert within 24 h | 96% | 85% | 52% | 20% |
| Quiet control windows with an alert | 91% | 77% | 35% | 11% |

The area under the precision-recall curve is 0.0061, against 0.0045 for a score with no information (ROC AUC 0.556). On 6-hour data for all farms the picture is the same (0.0105 against 0.0091). The levels are a behaviour alert and not a diagnosis. The recorded events are also incomplete, and farm staff may record them late. This test counts a record from the previous 24 hours; it does not use the proposal's window of three days before an event.

### 8.7 Four versions of the simulator

**Table 11. The four versions. Returns are not comparable between versions because their simulators and cases differ.**

|  | Version 1 | Version 2 | Version 3 | Version 4 |
|---|---|---|---|---|
| A case ends | at the first Normal hour | after 6 Normal hours | data: 6 Normal hours; simulator: first | after 6 Normal hours |
| Illness load | no | no | no | yes |
| Cases | 152,475 | 64,997 | 64,929 | 64,929 |
| Priority rule return | 0.911 | 0.773 | 0.911 | 0.691 |
| Agents' return | 0.941 to 0.946 | 0.796 to 0.799 | 0.941 to 0.946 | 0.718 to 0.726 |

![Figure 5. Gain over the priority rule by version. Intervals are over 10 seeds; the policies of one seed share the seed but not every case.](figures/gain_by_version.png)

*Figure 5. Gain over the priority rule by version. Intervals are over 10 seeds; the policies of one seed share the seed but not every case.*

In every version each algorithm beats the rule by about +0.03 with four actions, and by much less with only two (vet or monitor). Choosing the interval between checks matters more than the choice of algorithm. The policies do change: for High cows sick 24 to 72 hours the agents call the vet in versions 1 and 3, check in 24 hours in version 2, and in version 4 either call the vet (PPO) or check in 6 hours.

## 9. Discussion

RL found policies that are better than the team's rule in every version and every sensitivity setting of the reward weights. The practical message is narrower than the numbers suggest. The rule checks too often for this simulator, and the single largest improvement is simply to check less often. PPO adds a small further gain by calling the vet for High cows whose alert has lasted a day or more, but that extra gain depends on the assumed vet effect and is not certain on unseen cows.

For a farm, the simulator can suggest a follow-up schedule to test, not a validated one. A person must approve every vet call, and a veterinarian should judge the vet effect, the costs and the long wait for newly High cows.

## 10. Limitations

- **Alerts, not disease.** The states come from behaviour only, and the score barely separates recorded events from quiet periods (Section 8.6).
- **The natural course excludes recorded events.** Transitions are counted only from hours with no health record, so the simulator does not show how a diagnosed, untreated disease develops.
- **Assumed vet effect and costs.** Neither is measured, and no veterinary review of them is recorded.
- **A check has no effect by itself** in the simulator; it only gives a chance to act sooner.
- **One cow at a time.** There is no daily limit on checks, so nothing here decides which cow comes first.
- **Narrow data.** Almost all cows come from one commercial farm; test cows are new, the farm is not. Long alerts are rare.
- **Proposal hypothesis not tested.** Detection delay and false alarms were not measured, and no threshold X was fixed.

## 11. Future work

The following parts of the proposal need more data or substantially more work than this project had. They are the next steps.

### 11.1 From one cow to a herd under a daily limit

- Add a daily check limit B, the checks left and the time of day to the state, and mask actions that would exceed the limit.
- Compare with random choice within the budget, and with checking the top k cows by risk and by rising risk.
- Study how the results change with the limit.

### 11.2 Better detection

- Train a sequence classifier (the proposed GRU) on the last 72 hours, with labels that include the three days before an event, and report AUPRC and recall.
- Measure detection delay, missed sick cows and false alarms per day, and fix the success threshold before the experiments.

### 11.3 Generalisation

- Test the classifier on the ruminal acidosis (SARA) dataset [16] without retraining, and build a second simulator from those cows if the features match.
- Leave one farm out, using more farms with recorded health events.

### 11.4 Realism and validation

- Remove the cow's history (case age) from the state and measure what is lost.
- Set the transitions of diseased cows and the vet effect with veterinary experts or published trials, and record their review.
- A prospective pilot on a farm, then delivery of alerts through a dashboard or messages, and camera input.

## 12. Reproducibility

All code, trained models, data needed for training and result tables are in the public project repository. Version 4 uses `data/episodes_v3.zip`; the notebooks are in `Notebokos/v4/`, their outputs in `New-outputs/v4/`, and the analyses in `baselines/`. `baselines/paired_comparison.py` produces Table 6. A web app for versions 3 and 4 is in `webapp/`.

Before writing, we re-checked version 4. The saved simulator equals one rebuilt from the data; a separately written simulator reproduces the exact returns within sampling error; and the saved agents reproduce the 10-seed table. We also found that the notebooks' evaluation shares only the random seed between policies, not every case: after the first decision that differs, the cases differ. Sampled results made that way remain fair estimates but are not paired, which is why Table 6 is computed with common random numbers.

## Appendix. Changes from the proposal

**Table 12. What was done differently.**

| Proposal | This work |
|---|---|
| GRU suspicion classifier | rule-based severity score from behaviour |
| PyTorch | NumPy |
| One decision every 6 hours | 1-hour simulator steps; decisions last 6, 12 or 24 hours |
| Actions: vet, check in 6 h, in 24 h, keep watching | vet, check in 6, 12 or 24 h |
| Herd episode with a daily check limit | one cow's case, no limit |
| Simulator transitions assumed | natural course counted from data; only the vet effect assumed |
| Double DQN | Double DQN, plus PPO and Q-learning |
| Four INRAE farms | INRAE farm 4 and MmCows |

## Acknowledgements

We thank our mentor, Dr. Mohamed Ali Gaber Mansour (Giza Governorate Veterinary Medicine Directorate), who validated the problem statement in the project proposal. No review of the results in this paper by the mentor is recorded.

## References

1. R. S. Sutton and A. G. Barto. Reinforcement Learning: An Introduction, 2nd ed. MIT Press, 2018.
2. N. Wagner, V. Antoine, M.-M. Mialon, R. Lardy, M. Silberberg, J. Koko and I. Veissier. Machine learning to detect behavioural anomalies in dairy cows under subacute ruminal acidosis. Computers and Electronics in Agriculture, 170:105233, 2020. doi:10.1016/j.compag.2020.105233
3. R. Lardy, Q. Ruin and I. Veissier. Discriminating pathological, reproductive or stress conditions in cows using machine learning on sensor-based activity data. Computers and Electronics in Agriculture, 204:107556, 2023. doi:10.1016/j.compag.2022.107556
4. R. Lardy et al. Understanding anomalies in animal behaviour: data on cow activity in relation to health and welfare. 2022. HAL hal-03663748; dataset doi:10.15454/52J8YS
5. D. Bar, L. W. Tauer, G. Bennett, R. N. González, J. A. Hertl, Y. H. Schukken, H. F. Schulte, F. L. Welcome and Y. T. Gröhn. The cost of generic clinical mastitis in dairy cows as estimated by using dynamic programming. Journal of Dairy Science, 91(6):2205–2214, 2008.
6. A.-F. Viet, S. Krebs, O. Rat-Aspert, L. Jeanpierre, C. Belloc and P. Ezanno. A modelling framework based on MDP to coordinate farmers' disease control decisions at a regional scale. PLOS ONE, 2018. doi:10.1371/journal.pone.0197612
7. W. J. M. Probert et al. Context matters: using reinforcement learning to develop human-readable, state-dependent outbreak response policies. Philosophical Transactions of the Royal Society B, 374:20180277, 2019. doi:10.1098/rstb.2018.0277
8. J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov. Proximal policy optimization algorithms. arXiv:1707.06347, 2017.
9. J. Schulman, P. Moritz, S. Levine, M. Jordan and P. Abbeel. High-dimensional continuous control using generalized advantage estimation. ICLR, 2016.
10. C. J. C. H. Watkins and P. Dayan. Q-learning. Machine Learning, 8:279–292, 1992.
11. G. A. Rummery and M. Niranjan. On-line Q-learning using connectionist systems. Technical report CUED/F-INFENG/TR 166, Cambridge University, 1994.
12. H. van Hasselt, A. Guez and D. Silver. Deep reinforcement learning with double Q-learning. AAAI, 2016.
13. V. Mnih et al. Human-level control through deep reinforcement learning. Nature, 518:529–533, 2015.
14. A. Raffin, A. Hill, A. Gleave, A. Kanervisto, M. Ernestus and N. Dormann. Stable-Baselines3: reliable reinforcement learning implementations. Journal of Machine Learning Research, 22(268):1–8, 2021.
15. H. Vu, O. Prabhune, U. Raskar, D. Panditharatne, H. Chung, C. Choi and Y. Kim. MmCows: a multimodal dataset for dairy cattle monitoring. NeurIPS Datasets and Benchmarks, 2024. Licence CC BY-NC-SA 4.0.
16. INRAE ruminal acidosis (SARA) dataset. doi:10.57745/MH3CIN
