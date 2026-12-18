# FarmPulse AI: report on the four versions

Team 04, Scientist track. This report compares the four versions of the project: what each one changed, what each one found, and which one to use. Every number comes from a file in the repository (the README, `webapp/data/`, `baselines/results/`). The numbers in the tables are copied from those files, not retyped from memory.

## Summary

- **The question.** For a sick cow, should the farm call the vet now, or check her again in 6, 12 or 24 hours? Three learners (PPO, Q-learning and Double DQN) are trained in a simulator built from real farm data and compared with the team's priority rule on cows they never saw.
- **All four versions agree on the main result.** Each of the three learners beats the priority rule. With four actions the gain is about +0.03 in return, and from version 2 on its 95% interval stays above zero.
- **The choice of actions matters more than the algorithm.** With only two actions (vet, or monitor) the gain is +0.003 to +0.016. With four it is +0.026 to +0.035. The three algorithms end up within about 0.01 of each other.
- **The versions differ in how true the simulator is, not in the headline gain.** Version 1 ended a case at the first normal hour. Versions 2 and 3 made cases longer. Version 4 added a memory of how sick the cow has been, which brought the simulator closer to real cows.
- **Version 4 adds a more careful check, and it changes the message.** A simple baseline, checking every cow again in 24 hours, gets 68% of the possible gain. PPO beats it in 10 of 10 training seeds on the exact return, but on a second set of cows no agent's gain over it is certain.
- **Use version 4.** It has the most realistic simulator and the most checks. Version 3 stays as the simpler reference. Versions 1 and 2 are kept in the repository as history.

## 1. The four versions at a glance

|  | Version 1 | Version 2 | Version 3 | Version 4 (final) |
|---|---|---|---|---|
| A case ends | at the first normal hour | after 6 normal hours in a row | after 6 normal hours in the data; at the first normal hour in the simulator | after 6 normal hours in a row |
| Sick cases | 152,475 | 64,997 | 64,929 | 64,929 (as version 3) |
| Median case | 2 hours | 9 hours | 10 hours (the last 6 normal) | 10 hours (the last 6 normal) |
| Can a cow fall sick again in the simulator? | no, the case is over | yes, with probabilities counted from real cows | no | yes, and it remembers how sick she was |
| What the simulator remembers | level and case age | level and case age | level and case age | level, case age and an illness load (0 to 48) |
| Agents' return, rule against agents | 0.911 against 0.941 to 0.946 | 0.773 against 0.796 to 0.799 | 0.911 against 0.941 to 0.946 | 0.691 against 0.718 to 0.726 |
| Notebooks | `Notebokos/` | `Notebokos/v2-6h-normal/` | `Notebokos/v3/` | `Notebokos/v4/` |
| Saved models | `New-outputs/` | `New-outputs/v2/` | `New-outputs/(1hour)&condition/` | `New-outputs/v4/` |
| In the web app | no longer | no longer | yes, at `/v3/` | yes, at `/v4/` and the site's root |

The README counts a case one hour shorter than the dashboard does, so version 2's 9 hours and version 3's 10 hours are the same kind of case.

**Returns are not comparable between versions**, because each version's simulator and cases differ. A return of 0.94 in version 3 and 0.72 in version 4 does not mean version 4 is worse. What can be compared is the gain over the priority rule inside each version, and what the agents choose to do.

## 2. Version by version

**Version 1: cases end at the first normal hour.** The first version turned the raw data into one case per illness, ending the first hour the cow looks normal. That makes cases very short: half last an hour or less, and 93% end within 6 hours. On 2,000 test cases the rule returns 0.911 and the agents 0.941 to 0.946, and they call the vet more often (about 0.05 calls per case against 0.03). The weakness is that one illness is cut into many short cases.

**Version 2: cases end after 6 normal hours in a row.** One illness now stays one case (median 9 hours, 64,997 cases). In the simulator a cow that looks normal can fall sick again, with chances counted from real cows (22% after 1 normal hour, 11% after 5). The gain over the rule with four actions is +0.031 ± 0.005 for PPO, +0.026 ± 0.005 for Q-learning and +0.029 ± 0.006 for Double DQN. The limit: for High cows sick more than 72 hours, 13% of hourly steps improve in the simulator against 30% in real validation cows.

**Version 3: the data of version 2, rebuilt.** The cases in the data are rebuilt: 64,929 cases, 999,464 hourly steps, 309 cows. Mohamed Khaled's notebooks train in a simulator where a case ends at the first normal hour, as in version 1, so a cow that looks normal cannot fall sick again there. Because the simulator is the same as in version 1, its returns come out the same as version 1's (rule 0.911, PPO 0.946, Q-learning 0.9446, Double DQN 0.941). The gain over the rule is +0.028 ± 0.008, +0.028 ± 0.008 and +0.026 ± 0.006, above zero in all 10 seeds.

**Version 4: the simulator remembers.** In real cows, one that has just become High often improves within the hour, while one that has been High for half a day rarely does. The older simulators gave both the same chances, so long illnesses ended much too soon. Version 4 gives each simulated cow an illness load from 0 to 48. Every hour it changes by −3 (Normal), −1 (Low), +1 (Medium) or +2 (High or Urgent), and the chances of getting better or worse depend on it. On test cows that are High and sick for 24 to 72 hours, the share still High or Urgent a day later is 31% in real cows, 19% in the version 4 simulator and 3% in the same simulator without the load. Over all states, 6 to 24 hours ahead, the average error in the share of cows still sick falls from 13 to 7 percentage points. The agents still see only the level and the case age.

## 3. Comparing the versions

### 3.1 The gain over the priority rule

![Figure 1. Gain in return over the priority rule, by version. Versions 2 to 4 come from `webapp/data/`, made by the same script (10 seeds; the policies of a seed share the seed, not every case). Version 1 is from the README (10-seed means against the rule's return).](gain_by_version.png)

*Figure 1. Gain in return over the priority rule, by version. Versions 2 to 4 come from `webapp/data/`, made by the same script (10 seeds; the policies of a seed share the seed, not every case). Version 1 is from the README (10-seed means against the rule's return).*

| Version | PPO | Q-learning | Double DQN | Two actions (PPO / Q / DQN) |
|---|---|---|---|---|
| 1 | +0.035 | +0.035 | +0.031 | Q-learning only: +0.016 (0.927 against 0.911) |
| 2 | +0.031 ± 0.005 | +0.026 ± 0.005 | +0.029 ± 0.006 | +0.004 / +0.003 / +0.004 |
| 3 | +0.028 ± 0.008 | +0.028 ± 0.008 | +0.026 ± 0.006 | +0.009 / +0.009 / +0.008 |
| 4 | +0.035 ± 0.008 | +0.029 ± 0.009 | +0.029 ± 0.008 | +0.015 / +0.010 / +0.015 |

- **The gain is stable.** Across four different simulators, each learner gains about +0.03 with four actions.
- **Four actions beat two in every version.** The extra choices of checking in 6, 12 or 24 hours are worth more than the choice of algorithm.
- **The algorithms are close.** In version 4, with 3 training seeds each, PPO is best, then Double DQN, then Q-learning, but their intervals overlap. Q-learning changes most from seed to seed.

### 3.2 What the agents do

What changes between versions is less how much the agents gain than what they choose. The clearest case is a High cow that has been sick for 24 to 72 hours. The rule checks her every 6 hours. Most common choice over the seeds (3 seeds for version 1, 10 for the others), with four actions:

| Version | PPO | Q-learning | Double DQN |
|---|---|---|---|
| 1 | call the vet | call the vet | call the vet |
| 2 | check in 24 h | check in 24 h | check in 24 h |
| 3 | call the vet | call the vet | call the vet |
| 4 | call the vet | check in 6 h | check in 6 h |

In every version the agents mostly check a newly High cow (under 24 hours) only once a day, where the rule checks every 6 hours (in version 4 the 3 Q-learning training seeds split between 6, 12 and 24 hours), and every version calls the vet for High cows sick more than 72 hours. **A vet should review the once-a-day check for newly High cows before the system is used.** In version 4, checking them every 6 hours instead lowers the gain over the rule only from 0.040 to 0.035, so being more careful costs little.

### 3.3 Why version 4 is the one to use

- Its simulator is the closest to real cows (error 7 points, against 13).
- It is the only version checked against simple baselines, the best possible policy and another set of cows.
- It keeps the same states, actions, reward and evaluation as the earlier versions, so the comparison with them is fair.

## 4. Version 4 in detail

Ten evaluation seeds (100 to 109), each 2,000 test cases, the same seeds for every policy. Urgent cows always get the vet. Agents are the mean of 3 training seeds. The exact return is computed from the simulator's known transitions without sampling, so it separates close policies better. The last column runs from the priority rule (0%) to the best possible policy (100%).

| Policy | Return, 10 seeds | Vet calls per case | Checks per case | Exact return | Share of the possible gain |
|---|---|---|---|---|---|
| Random choice | 0.634 | 0.400 | 1.03 | 0.641 | worse than the rule |
| Always call the vet | 0.520 | 1.156 | 0.00 | 0.521 | worse than the rule |
| Always check in 24 h | 0.719 | 0.038 | 1.16 | 0.733 | 68% |
| Priority rule | 0.691 | 0.053 | 1.48 | 0.701 | 0% |
| PPO | 0.726 | 0.119 | 1.06 | 0.741 | 84% |
| Q-learning | 0.718 | 0.075 | 1.24 | 0.730 | 62% |
| Double DQN | 0.723 | 0.072 | 1.19 | 0.735 | 72% |
| SB3 DQN (not Double) | 0.725 | 0.074 | 1.15 | 0.736 | 75% |
| Best possible | 0.731 | 0.114 | 1.07 | 0.748 | 100% |

- **All three agents beat the priority rule.** PPO has the best return but calls the vet about twice as often as the rule (0.119 against 0.053 per case). Double DQN calls about 1.4 times as often.
- **“Always check in 24 h” is a strong baseline.** It gets 68% of the possible gain with the fewest vet calls. Most of the agents' gain over the rule comes from checking less often.
- **The training seed matters, most for Q-learning.** With 10 training seeds each, all 30 agents beat the priority rule on the exact return. “Always check in 24 h” is beaten by PPO in 10 of 10 seeds, by Double DQN in 8 and by Q-learning in 2.
- **Stable Baselines3 check.** SB3's DQN reaches an exact return of 0.736 against 0.735 for our NumPy Double DQN. SB3's DQN is not a Double DQN, so this checks our code and is not a comparison of the two methods.
- **The best possible policy** (value iteration) also sees the illness load and the exact case age, which the agents do not, so part of the remaining gap is information the agents lack.

**Does it hold on other cows?** A second simulator is built from the 62 test cows only, and the trained policies are played in it. The intervals come from drawing the cows again 200 times.

| Policy | Gain over the rule (95% interval) | Gain over “always 24 h” (95% interval) |
|---|---|---|
| Always check in 24 h | +0.032 (+0.029 to +0.034) |  |
| PPO | +0.041 (+0.028 to +0.054) | +0.010 (-0.002 to +0.021) |
| Q-learning | +0.032 (+0.022 to +0.042) | +0.000 (-0.008 to +0.009) |
| Double DQN | +0.037 (+0.027 to +0.047) | +0.005 (-0.003 to +0.014) |

Every agent's gain over the priority rule holds, because its interval stays above zero. No agent's gain over “always check in 24 h” is certain, because every interval includes zero.

**If the vet effect is wrong.** The vet effect (0.3 chance per 6 hours of getting one level better) is an assumption. The trained policies scored with other values:

| Vet effect per 6 h | Priority rule | Always check in 24 h | PPO | Q-learning | Double DQN |
|---|---|---|---|---|---|
| 0 | 0.689 | 0.725 | 0.703 | 0.704 | 0.711 |
| 0.1 | 0.693 | 0.728 | 0.717 | 0.714 | 0.720 |
| 0.2 | 0.696 | 0.730 | 0.729 | 0.722 | 0.728 |
| 0.3 | 0.700 | 0.732 | 0.740 | 0.729 | 0.735 |
| 0.5 | 0.706 | 0.736 | 0.758 | 0.741 | 0.746 |

PPO is best only if a vet visit works at least about as well as assumed. If it works less well, the 24-hour check is better. A vet should judge this value before the model is used.

### 4.1 Added after the first version of this report

**Re-check of version 4.** The saved simulator equals one rebuilt from the data, a separately written simulator reproduces the exact returns, and the saved agents reproduce the 10-seed table. One earlier statement was wrong: the notebooks' evaluation shares only the random seed between policies, not every case, so the sampled differences are not paired.

| Agent (version 4) | Paired gain over the rule | Paired gain over always 24 h |
|---|---|---|
| PPO | +0.042 ± 0.005 | +0.007 ± 0.005 |
| Q-learning | +0.030 ± 0.002 | -0.005 ± 0.003 |
| Double DQN | +0.035 ± 0.003 | +0.000 ± 0.003 |

**Reward weights** (`baselines/reward_ablation.py`). With the vet and check costs halved or doubled and the agents retrained, every agent still beats the priority rule in all nine settings. Whether they beat always checking in 24 hours depends mostly on the vet cost.

**The severity score against recorded health events** (`baselines/severity_detection.py`). The area under the precision-recall curve is 0.0061, against 0.0045 for a score with no information. The score is only slightly better than chance, so the levels are a behaviour alert and not a diagnosis.

## 5. Limits that apply to every version

- **The vet effect is an assumption**, not measured. The README says the mentor confirmed it, but the repository holds no record of that review: section 11 of the README is still a template.
- **The simulator is not real life.** In version 4, High cows sick for 24 to 72 hours still recover faster in it than real ones do, and those sick longer recover more slowly.
- **Only two farms.** Farm 4 (299 cows) and farm 5 (10 cows) supply all the cases, with 62 test cows.
- **Suggestions only.** The system proposes; a person approves every vet call. It is a demonstration, not a validated veterinary tool.
- **Parts of the proposal are not done.** They are listed as future work below.

## Future work

These parts of the proposal need more data or substantially more work than this project had:

- **A herd under a daily check limit:** checks left in the state, action masking, top-k baselines by risk and by rising risk, and the effect of changing the limit.
- **Better detection:** the proposed GRU classifier with labels that include the three days before an event; detection delay, missed sick cows and false alarms per day; a success threshold fixed in advance.
- **Generalisation:** the SARA dataset and a second simulator, and leaving one farm out.
- **Realism and validation:** removing the cow's history from the state, expert review of the vet effect and costs, and a pilot on a farm.

## 6. Recommendation

- **Use version 4 as the final version** and present its results, including the honest finding that a simple 24-hour check is close behind.
- **Keep version 3 in the web app** as the simpler reference, and keep the notebooks, models and data of versions 1 and 2 in the repository as history.
- **Before any farm use:** have a vet review the vet effect and the once-a-day check for newly High cows, and fill in the mentor review.

## Where things are

| What | Where |
|---|---|
| Version 4 notebooks, models, results | `Notebokos/v4/`, `New-outputs/v4/`, `baselines/results/` |
| Baselines, best possible policy, SB3 check, other-cows check | `baselines/` |
| Web app (versions 3 and 4) | `webapp/`, published from `docs/` |
| Data the notebooks train on | `data/episodes_v1.zip`, `episodes_v2.zip`, `episodes_v3.zip` |
| Ten-seed tables of versions 2 to 4 | `webapp/data/v2/`, `v3/`, `v4/` |
