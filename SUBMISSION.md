# Submission checklist (DSAI 402, project submission rubric)

Docker Hub user `aliabozekry`, team 4 (`team4`): image `aliabozekry/dsai402-2627-team4:final`.

## 1. Docker image (due Dec 14)

| Rubric requirement | How this repository meets it |
|---|---|
| Repository `dsai402-2627-team4`, tag `final` | `scripts/publish.ps1 -DockerUser aliabozekry -Team team4` builds and pushes exactly that name |
| Private, three instructors with read access | Manual, on Docker Hub (steps below) |
| Code, trained weights and README inside the image | `farmpulse/`, `app/`, `models/` (weights, test data, training curves), `README.md`, `SUBMISSION.md`, the notebook and the tests are all copied in (`Dockerfile`) |
| Running the image loads the system and runs it, no training | The default command loads the saved agents, evaluates them on the held-out farm, prints the numbers, then serves the cow simulator. Nothing is trained |
| One default command | `docker run --rm -p 8000:8000 aliabozekry/dsai402-2627-team4:final` (the `-p` only matters for opening the web app) |
| CPU only, laptop without GPU | CPU-only PyTorch wheel; built for `linux/amd64` and `linux/arm64` (Apple silicon) |
| Evaluation under 5 minutes | The full evaluation (7 policies x 10 seeds x 300 cases, plus the analyses) takes 10–40 s (10 s in the container) |
| Pinned versions, fixed seeds, same numbers on every machine | `requirements.txt` pins every package (compiled lock), `torch==2.15.0` and `python:3.12-slim`; all seeds are fixed; inference runs on one thread with deterministic kernels; the test data ships in `models/records.csv.gz`. The run ends with a **results checksum**: the same checksum means the same numbers |

### Steps

1. Install Docker Desktop and sign in: `docker login`.
2. From the repository folder:
   ```powershell
   .\scripts\publish.ps1 -DockerUser aliabozekry -Team team4
   ```
3. On hub.docker.com: open the repository, **Settings → Visibility → Private**; then **Settings → Collaborators** and add the three instructor usernames (announced later).
4. Test on a clean machine (another laptop, or after `docker system prune -a`):
   ```powershell
   docker pull aliabozekry/dsai402-2627-team4:final
   docker run --rm -p 8000:8000 aliabozekry/dsai402-2627-team4:final
   ```
   The last evaluation line must read `results checksum 29d45e3b59f0de84` (the value in
   `README.md`). Then open <http://localhost:8000>.

### Other commands in the image

```powershell
docker run --rm <image> evaluate          # only the evaluation, then exit
docker run --rm <image> evaluate --quick  # 3 seeds x 100 cases, ~10 s
docker run --rm -p 8000:8000 <image> serve   # only the web app
docker run --rm <image> test              # the test suite
docker run --rm -e FARMPULSE_SERVE=0 <image> # default evaluation, then exit
```

## 2. Moodle PDF (due Sat Dec 20)

- Docker Hub link: `https://hub.docker.com/r/aliabozekry/dsai402-2627-team4`
- Commands:
  ```
  docker pull aliabozekry/dsai402-2627-team4:final
  docker run --rm -p 8000:8000 aliabozekry/dsai402-2627-team4:final
  ```
- Final report, slides, mentor comment (section 4).

## 3. Presentation (15 + 5 min): where each required part comes from

| Required part | Material |
|---|---|
| Track on slide 1 | **Engineer** fits this deliverable best (running system, reproducibility, inference cost); choose as a team |
| Problem and domain | README introduction; the notebook's first section |
| MDP formulation | Web app, **Model & results** tab (states, actions, reward, γ); README "The MDP" |
| Environment | `farmpulse/env.py`; **Herd simulator** tab (one cow per episode, 6-hour steps) |
| Non-RL baseline | R1 fixed rule (+ always/never vet, random); evaluation section 1 and 2 |
| Trained agent + training curves | **Model & results** tab, training curves (3 seeds per agent, vs R1 and the exact optimum); `models/*_curve.csv` |
| Where it works and where it fails | Evaluation sections 3 (by starting state), 4 (what each policy learned) and 5 (seed variance) |
| Live container run | `docker run --rm -p 8000:8000 <image>`: numbers print, then show the simulator |
| Engineer extras | Robustness: the safety guard caps vet calls and puts the sickest cows first; reproducibility: checksum; cost of inference: one 26 -> 64 -> 64 -> 3 MLP, well under a millisecond per cow on one CPU thread |

Every member speaks.

## 4. Mentor verification

Run the container with your mentor (or at the demo) and show: the evaluation tables, evaluation section 6 (the priority + action list for the busiest moment on the test farm), and the **Assess a cow** tab with realistic readings. Ask for a short written note, for example:

> I saw the FarmPulse agent's output on [date]. For cows with [signs], it recommended [action], and its ranking of which cows to check first is / is not reasonable for dairy herd health management because [reason].
> Name, role, signature

The project's data note matters here: by default the herd is **simulated** from the notebook's formulation (see README, Data). Tell the mentor so; if you retrain on the real INRAE data before submission (`python -m farmpulse.download`, then `python -m farmpulse.train`), the same commands apply.
