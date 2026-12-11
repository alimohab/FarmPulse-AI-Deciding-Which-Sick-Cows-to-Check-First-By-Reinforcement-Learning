"""Section 7 of the notebook: split by cow. Both splits keep whole cows together.

- ``split_repo``: the repo's 80 / 20 split (train_test_split(..., test_size=0.2, random_state=42) over the decision
  cows in the same order), so the new files reproduce the existing results.
- ``split_strat``: train 70 % / validation 10 % / test 20 %, stratified by farm, so the 10 MmCows cows are spread over
  all three sets. Use it for new experiments and for tuning.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import SPLIT_SEED


def make_split(decision, episodes, steps):
    """Returns (split, episodes, steps, train_cows) with the split columns merged into episodes and steps."""
    cows = decision["cow_id"].unique()
    train_cows, test_cows = train_test_split(cows, test_size=0.2, random_state=SPLIT_SEED)
    split = pd.DataFrame({"cow_id": cows})
    split["farm"] = split["cow_id"].str.split("_").str[0].astype(int)
    split["split_repo"] = np.where(split["cow_id"].isin(test_cows), "test", "train")

    rest, test_s = train_test_split(split, test_size=0.2, random_state=SPLIT_SEED, stratify=split["farm"])
    train_s, val_s = train_test_split(rest, test_size=0.125, random_state=SPLIT_SEED, stratify=rest["farm"])
    split["split_strat"] = "train"
    split.loc[split["cow_id"].isin(val_s["cow_id"]), "split_strat"] = "val"
    split.loc[split["cow_id"].isin(test_s["cow_id"]), "split_strat"] = "test"

    episodes = episodes.merge(split[["cow_id", "split_repo", "split_strat"]], on="cow_id", how="left")
    steps = steps.merge(split[["cow_id", "split_repo", "split_strat"]], on="cow_id", how="left")

    print(pd.concat({"cows (repo)": split.groupby(["farm", "split_repo"]).size().unstack(fill_value=0),
                     "cows (stratified)": split.groupby(["farm", "split_strat"]).size().unstack(fill_value=0),
                     "episodes (stratified)": episodes.groupby(["farm", "split_strat"]).size().unstack(fill_value=0)},
                    axis=1))
    return split, episodes, steps, train_cows
