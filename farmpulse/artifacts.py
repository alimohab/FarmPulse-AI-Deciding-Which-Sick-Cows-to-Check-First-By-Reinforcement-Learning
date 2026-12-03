"""The saved system: trained weights, the cow records they were trained and tested on, and metadata.

``python -m farmpulse.train`` writes these files to ``models/``; the evaluation and the web
app only read them. They are committed to the repository and copied into the Docker image.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import MODEL_DIR, TEST_FARMS, TRAIN_FARMS
from .mdp import transition_matrix, value_iteration

RECORDS_FILE = "records.csv.gz"


def save_records(records: pd.DataFrame, model_dir: Path = MODEL_DIR):
    records.to_csv(model_dir / RECORDS_FILE, index=False, float_format="%.6g", compression="gzip")


def read_records(model_dir: Path = MODEL_DIR) -> pd.DataFrame:
    records = pd.read_csv(model_dir / RECORDS_FILE, parse_dates=["ts"], dtype={"cow_id": str})
    records["level"] = records["level"].astype(int)
    return records


@dataclass
class Artifacts:
    meta: dict
    records: pd.DataFrame
    dqn: object = None
    ppo: object = None
    dqn_seeds: list = field(default_factory=list)
    ppo_seeds: list = field(default_factory=list)

    def __post_init__(self):
        self.train = self.records[self.records["farm"].isin(TRAIN_FARMS)]
        self.test = self.records[self.records["farm"].isin(TEST_FARMS)]
        self.P_train, self.P_test = transition_matrix(self.train), transition_matrix(self.test)
        self.Q_train, self.V_train = value_iteration(self.P_train)
        self.Q_test, self.V_test = value_iteration(self.P_test)


def available(model_dir: Path = MODEL_DIR) -> bool:
    return (model_dir / "meta.json").exists() and (model_dir / RECORDS_FILE).exists()


def load_artifacts(model_dir: Path = MODEL_DIR, agents: bool = True) -> Artifacts:
    if not available(model_dir):
        raise FileNotFoundError(f"no saved models in {model_dir}: run `python -m farmpulse.train` first")
    meta = json.loads((model_dir / "meta.json").read_text())
    art = Artifacts(meta=meta, records=read_records(model_dir))
    if agents:
        from .agents import load_dqn, load_ppo
        art.dqn = load_dqn(model_dir / "double_dqn.pt")
        art.ppo = load_ppo(model_dir / "ppo.pt")
        art.dqn_seeds = [load_dqn(p) for p in sorted(model_dir.glob("double_dqn_seed*.pt"))]
        art.ppo_seeds = [load_ppo(p) for p in sorted(model_dir.glob("ppo_seed*.pt"))]
    return art
