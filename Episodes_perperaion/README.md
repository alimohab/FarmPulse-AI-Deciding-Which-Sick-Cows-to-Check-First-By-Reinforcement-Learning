# Episode preparation (scripts)

The script version of `prepare-episodes-1-hour-cheack.ipynb`. It does the data work once, so the PPO, Q-learning,
SARSA and Double DQN notebooks all train and test on **the same cows, the same levels and the same split**. The logic
is the notebook's, unchanged: one snapshot every hour (`STEP_HOURS = 1`), each scoring the last 24 hours, τ = 2, the
team's λ weights and levels Normal to Urgent.

## Episodes

Each tuple `[state, action]` is one hour; the next tuple is the same cow's next hour (rows sorted by `cow_id`, then
`ts`). States are S1 Urgent, S2 High, S3 Medium, S4 Low and Normal; actions are A1 call vet now, A2/A3/A4 check again
in 6/12/24 h. Normal hours get no action (`null`).

- **Start:** the cow's first hour that is not Normal, or the first one after the previous episode ended.
- **End**, only these two rules (`end_reason` in `episodes.csv`):
  1. `recovered_6_normal`: `NORMAL_STREAK = 6` Normal hours in a row. The episode ends at the 6th, keeps the 6 Normal
     tuples as its last tuples, and the final tuple has action `null`. Fewer Normal hours in a row do not end it.
  2. `cow_changed`: the next row belongs to another cow. The episode ends at the cow's last row (action `null`).
- There is no horizon and no split at data gaps. The run ends with a report of the number of episodes, their length
  (median, p90, max) and the count per `end_reason`, and how many steps follow a data gap.

`python test_episodes.py` (or `pytest test_episodes.py`) checks these rules on a hand-made sequence of 2 cows.

## Folder layout

```
Episodes_perperaion/
├── data/                   put the dataset here (see below)
├── outputs/                created by the run
│   ├── episodes/           records.csv, decision.csv, steps.csv, episodes.csv,
│   │                       episodes_tuples.json, split.csv, config.json
│   ├── episodes_overview.png
│   ├── farmpulse_episodes.zip
│   └── data/mmcows/        MmCows files, if they were downloaded
├── prepare_episodes.py     entry point: runs every step in order
├── config.py               section 2: all settings
├── data_sources.py         section 3: find INRAE and MmCows
├── load_inrae.py           section 4.1: INRAE hourly behaviour
├── load_mmcows.py          sections 4.2–4.4: MmCows behaviour, health events, extras
├── snapshots.py            section 5: snapshots, S, levels, graded and herd-adjusted columns
├── episodes.py             section 6: logged action, episodes, (s, a) tuples, figure
├── split.py                section 7: split by cow
├── checks_and_save.py      section 8: checks, save, zip
├── test_episodes.py        test of the episode rules on 2 hand-made cows
└── requirements.txt
```

## Input

Put the four INRAE files (doi [10.15454/52J8YS](https://doi.org/10.15454/52J8YS)) anywhere under `data/`:

```
data/dataset1-1.csv
data/dataset2-1.csv
data/dataset3-1.csv
data/dataset4-1.csv
```

They can also stay inside a zip in `data/` (for example the INRAE download as it comes). On the first run the script
extracts the four files to `data/inrae/` and reads them from there.

MmCows is optional. The script looks for it in this order, like the notebook:

1. an extracted MmCows folder (one that contains `main_data/uwb`) under `data/`;
2. a zip under `data/` that contains the MmCows folders;
3. a download of only the folders it needs (about 66 MB) from Hugging Face, which needs internet.

If none of these works, it continues with INRAE only and prints a warning.

## Run

```bash
pip install -r requirements.txt
python prepare_episodes.py                  # input ./data, output ./outputs/episodes
python prepare_episodes.py --no-download    # never download MmCows
python prepare_episodes.py --no-zip         # skip the final zip
```

Other folders can be used through environment variables, as in the notebook:
`FARMPULSE_INPUT=/path/to/data FARMPULSE_OUT=/path/to/out python prepare_episodes.py`.

The full run needs several GB of RAM. With hourly snapshots `decision.csv` and `records.csv` are about 600 MB each.

## Differences from the notebook

Only the parts that cannot work outside a notebook were changed:

- **Paths.** The defaults are `data/` and `outputs/episodes/` in this folder instead of `/kaggle/input` and
  `/kaggle/working/episodes`.
- **Tables and figures.** `display(...)` became `print(...)`. The figure from section 6.3 is saved to
  `outputs/episodes_overview.png` instead of being shown.
- **Globals.** `mm_root` and `mm_year` are passed as arguments instead of being read as globals.
- **The zip** is written next to the output folder instead of to a fixed Kaggle path.
- **`--no-download`** is a new switch to skip the Hugging Face download. By default the script tries the download, as
  the notebook does.

## Using the outputs in the training notebooks

This is section 9 of the notebook. Point `EP` at `outputs/episodes` (or at the Kaggle dataset you upload it to):

```python
import json
from pathlib import Path
import pandas as pd

EP = Path("Episodes_perperaion/outputs/episodes")
config = json.load(open(EP / "config.json"))
records = pd.read_csv(EP / "records.csv", parse_dates=["ts"])        # all farms
decision = pd.read_csv(EP / "decision.csv", parse_dates=["ts"])      # farms 4 + 5, repo columns + episode columns
decision["gap"] = pd.to_timedelta(decision["gap_hours"], unit="h")
steps = pd.read_csv(EP / "steps.csv", parse_dates=["ts"])            # only the snapshots inside episodes
episodes = pd.read_csv(EP / "episodes.csv", parse_dates=["start_ts", "end_ts"])
split = pd.read_csv(EP / "split.csv")

SPLIT = "split_repo"   # "split_strat" for new experiments (train / val / test)
train_cows = split.loc[split[SPLIT] == "train", "cow_id"]
test_cows = split.loc[split[SPLIT] == "test", "cow_id"]
train = decision[decision["cow_id"].isin(train_cows)].copy()
test = decision[decision["cow_id"].isin(test_cows)].copy()
```

The training notebooks must also move to hourly steps. They need P per hour (built from rows with `gap_hours == 1`),
γ per hour (0.95 per 6 h is 0.95^(1/6) per hour), the welfare cost per hourly step divided by 6, and the check
intervals (6, 12, 24 h) as 6, 12 and 24 steps. Episodes have no fixed horizon any more: they end after 6 Normal hours
in a row or at the cow's last row, and Normal hours inside an episode appear as `["Normal", null]` tuples.
