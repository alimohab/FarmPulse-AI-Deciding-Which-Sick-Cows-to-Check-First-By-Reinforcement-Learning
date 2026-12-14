"""FarmPulse AI: episode preparation (INRAE + MmCows), the script version of prepare-episodes-1-hour-cheack.ipynb.

Runs the notebook's sections in the same order with the same logic:

    3   find the INRAE CSVs and MmCows            data_sources.py
    4   hourly behaviour (INRAE, MmCows, extras)  load_inrae.py, load_mmcows.py
    5   hourly snapshots, S and level             snapshots.py
    6   logged action, episodes, (s, a) tuples    episodes.py
    7   split by cow                              split.py
    8   checks, save, zip                         checks_and_save.py

Usage (from this folder):

    python prepare_episodes.py                    # input: ./data, output: ./outputs/episodes
    python prepare_episodes.py --no-download      # do not try to download MmCows from Hugging Face
    python prepare_episodes.py --no-zip           # skip the final zip
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
from checks_and_save import run_checks, save_outputs, zip_outputs  # noqa: E402
from data_sources import find_inrae_paths, get_mm_root  # noqa: E402
from episodes import (all_episode_tuples, build_decision, build_episodes, episode_report,  # noqa: E402
                      plot_episodes, show_example)
from load_inrae import load_inrae_hourly  # noqa: E402
from load_mmcows import load_mm_extras, load_mm_hourly  # noqa: E402
from snapshots import add_scores, build_records  # noqa: E402
from split import make_split  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)


def section(title):
    print(f"\n{'=' * 8} {title} {'=' * (100 - len(title))}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-download", action="store_true", help="never download MmCows from Hugging Face")
    parser.add_argument("--no-zip", action="store_true", help="skip zipping the output folder")
    args = parser.parse_args(argv)

    np.random.seed(config.SEED)
    print("input folder: ", config.INPUT_ROOT)
    print("output folder:", config.OUT_DIR)

    section("3. Data sources")
    inrae_paths = find_inrae_paths(config.INPUT_ROOT)
    mm_root = get_mm_root(config.INPUT_ROOT, config.MM_ROOT, allow_download=not args.no_download)
    use_mmcows = mm_root is not None

    section("4.1 INRAE: hourly behaviour")
    inrae_hourly = load_inrae_hourly(inrae_paths)

    section("4.2 / 4.3 MmCows: behaviour classifier, hourly behaviour and health events")
    mm_hourly = load_mm_hourly(mm_root) if use_mmcows else {}

    section("4.4 MmCows: optional CBT, milk and THI")
    mm_extras = load_mm_extras(mm_root) if use_mmcows and config.USE_MM_EXTRAS else {}

    section("5. Hourly snapshots, severity score and level")
    records = build_records(inrae_hourly, mm_hourly, mm_extras)
    records = add_scores(records)

    section("6.1 Case age, next step, logged action")
    decision = build_decision(records)

    section("6.2 Cutting the snapshots into episodes")
    print(f"An episode ends at {config.NORMAL_STREAK} Normal hours in a row or at the cow's last row")
    snapshots, steps, episodes = build_episodes(decision)

    section("6.3 What the episodes look like")
    plot_episodes(episodes, config.OUT_DIR.parent / "episodes_overview.png")

    section("6.4 Episodes as [(s, a), ..., (s_T, None)]")
    tuples = all_episode_tuples(steps)
    show_example(episodes, tuples)

    section("7. Split by cow")
    split, episodes, steps, train_cows = make_split(decision, episodes, steps)

    section("8. Checks and save")
    run_checks(decision, steps, train_cows, config.INPUT_ROOT)
    save_outputs(config.OUT_DIR, records, snapshots, steps, episodes, split, tuples, use_mmcows)
    if not args.no_zip:
        zip_outputs(config.OUT_DIR)

    section("Episode report")
    episode_report(episodes, steps)


if __name__ == "__main__":
    main()
