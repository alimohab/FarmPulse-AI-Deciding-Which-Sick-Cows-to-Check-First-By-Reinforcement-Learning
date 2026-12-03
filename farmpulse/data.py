"""Cow snapshot records every 6 hours, the severity score and the state.

Two sources:

* ``inrae``: the real INRAE dataset (doi 10.15454/52J8YS). Put ``dataset1-1.csv`` ..
  ``dataset4-1.csv`` under ``$FARMPULSE_DATA_DIR/inrae_main`` (or run
  ``python -m farmpulse.download``). The processing is the notebook's, unchanged.
* ``synthetic``: a herd simulator that produces records with the same columns, so the
  app runs offline and inside Docker without the 18 GB MmCows download. Each cow has a
  hidden illness course; sick cows drift away from their own baseline in the
  direction the notebook flags (eating, walking, drinking, standing and milk fall;
  lying and body temperature rise), and medical records appear more often the sicker
  she is. Every farm records the five behaviours (walking, eating, lying, drinking,
  standing) from a behaviour classifier, as MmCows does; farm 5 also has core body
  temperature and milk yield.

Either way, the severity score, the states, the transition matrices and everything
downstream are computed exactly as in the notebook.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .config import (
    BEHAVIOUR_MEASURES, BEHAVIOURS, BETA, DATA_DIR, FLAG_RULES, HEALTH_COLS, HIGH, LAMBDA, LOW, MEASURES, MEDIUM,
    NORMAL, STEP_HOURS, TAU, URGENT, Z_FLOOR,
)

INRAE_DIR = DATA_DIR / "inrae_main"
INRAE_FILES = [f"dataset{f}-1.csv" for f in range(1, 5)]

# Typical healthy daily values and the spread used to turn z-scores into readings.
BASELINE = {"walking": 3.0, "eating": 5.0, "lying": 12.0, "drinking": 0.5, "standing": 3.5,
            "temperature": 38.8, "milk": 30.0}
SPREAD = {"walking": 0.5, "eating": 0.6, "lying": 1.2, "drinking": 0.08, "standing": 0.6,
          "temperature": 0.25, "milk": 2.5}
UNITS = {"walking": "h/day", "eating": "h/day", "lying": "h/day", "drinking": "h/day", "standing": "h/day",
         "temperature": "°C", "milk": "kg/day"}


# ---------------------------------------------------------------- severity score
def severity_score(df: pd.DataFrame):
    flags = {}
    for k in MEASURES:
        z = df[f"z_{k}"]
        flag = (z < -TAU) if FLAG_RULES[k] == "low" else (z > TAU)
        flags[k] = flag.astype(float).where(z.notna())
    weighted = sum(LAMBDA[k] * flags[k].fillna(0) for k in MEASURES)
    available = sum(LAMBDA[k] * flags[k].notna() for k in MEASURES)
    return 10 * (BETA * df["record"] + (1 - BETA) * weighted / available), flags


def score_to_level(score):
    return np.select([score < 1, score < 3, score < 6, score < 8], [NORMAL, LOW, MEDIUM, HIGH], URGENT)


def add_levels(records: pd.DataFrame) -> pd.DataFrame:
    records = records.copy()
    records["S"], flags = severity_score(records)
    for k, v in flags.items():
        records[f"x_{k}"] = v
    records["level"] = score_to_level(records["S"]).astype(int)
    return records


# ---------------------------------------------------------------- INRAE (real data)
def robust_z(series, floor=0.25, min_days=3):
    lags = pd.concat([series.shift(24 * k) for k in range(1, 8)], axis=1)
    enough = lags.notna().sum(axis=1) >= min_days
    med = lags.median(axis=1)
    mad = lags.sub(med, axis=0).abs().median(axis=1) * 1.4826
    return ((series - med) / np.maximum(mad.fillna(floor), floor)).where(enough)


def snapshot_frame(hourly, farm, cow_id):
    out = pd.DataFrame(index=hourly.index)
    for name in MEASURES:
        if name not in hourly or hourly[name].isna().all():
            out[name], out[f"z_{name}"] = np.nan, np.nan
            continue
        if name in ("walking", "eating", "lying", "drinking", "standing"):
            value = hourly[name].rolling(24, min_periods=16).mean() * 24
        elif name == "temperature":
            value = hourly[name].rolling(24, min_periods=16).mean()
        else:
            value = hourly[name]
        out[name] = value
        out[f"z_{name}"] = robust_z(value, Z_FLOOR[name])
    out["record"] = hourly["record"].fillna(0).rolling(24, min_periods=1).max()
    out = out[out.index.hour % STEP_HOURS == STEP_HOURS - 1]
    out = out.dropna(subset=["z_walking", "z_eating", "z_lying"])
    out["farm"], out["cow_id"] = farm, cow_id
    return out


def inrae_available() -> bool:
    return all((INRAE_DIR / f).exists() for f in INRAE_FILES)


def load_inrae() -> pd.DataFrame:
    frames = []
    for farm in range(1, 5):
        df = pd.read_csv(INRAE_DIR / f"dataset{farm}-1.csv")
        df["farm"] = farm
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw[HEALTH_COLS] = raw[HEALTH_COLS].fillna(0)
    raw["ts"] = pd.to_datetime(raw["date"]) + pd.to_timedelta(raw["hour"], unit="h")
    raw["cow_id"] = raw["farm"].astype(str) + "_" + raw["cow"].astype(str)
    raw["record"] = raw[HEALTH_COLS].max(axis=1)
    rows = []
    for (farm, cow_id), d in raw.groupby(["farm", "cow_id"]):
        d = d.drop_duplicates("ts").set_index("ts").sort_index()
        d = d.reindex(pd.date_range(d.index.min().normalize(), d.index.max(), freq="h"))
        hourly = pd.DataFrame({name: d[col] / 3600 for name, col in BEHAVIOURS.items()}, index=d.index)
        hourly["record"] = d["record"]
        rows.append(snapshot_frame(hourly, farm, cow_id))
    return pd.concat(rows).reset_index(names="ts")


# ---------------------------------------------------------------- synthetic herd
# Hidden illness grades 0 (healthy) .. 4 (critical), per 6-hour step.
ONSET = 0.012
WORSEN = np.array([0.0, 0.07, 0.08, 0.07, 0.0])
IMPROVE = np.array([0.0, 0.16, 0.11, 0.09, 0.08])
P_FLAG = np.array([0.015, 0.3, 0.5, 0.72, 0.9])
P_RECORD = np.array([0.005, 0.08, 0.55, 0.9, 1.0])
SYNTH_FARMS = {  # farm: (cows, days, measures, recovery multiplier)
    1: (40, 60, BEHAVIOUR_MEASURES, 1.0), 2: (40, 60, BEHAVIOUR_MEASURES, 1.1),
    3: (40, 60, BEHAVIOUR_MEASURES, 0.95), 4: (60, 60, BEHAVIOUR_MEASURES, 0.9),
    5: (10, 14, MEASURES, 1.0),
}


def _synthetic_cow(rng, farm, cow, days, measured, recover):
    steps = days * 24 // STEP_HOURS
    start = pd.Timestamp("2024-03-01") + pd.Timedelta(hours=STEP_HOURS - 1)
    ts = start + pd.to_timedelta(np.arange(steps) * STEP_HOURS, unit="h")
    personal = {k: BASELINE[k] + rng.normal(0, SPREAD[k]) for k in MEASURES}
    grade, record_left = 0, 0
    rows = []
    for t in range(steps):
        u = rng.random()
        if grade == 0:
            grade = 1 if u < ONSET else 0
        elif u < WORSEN[grade]:
            grade += 1
        elif u < WORSEN[grade] + min(IMPROVE[grade] * recover, 0.9):
            grade -= 1
        if rng.random() < P_RECORD[grade]:
            record_left = 4  # a record counts for the next 24 h, like the notebook's rolling max
        row = {"ts": ts[t], "farm": farm, "cow_id": f"{farm}_{cow}", "record": float(record_left > 0)}
        record_left = max(record_left - 1, 0)
        for k in MEASURES:
            if k not in measured:
                row[k] = row[f"z_{k}"] = np.nan
                continue
            z = rng.normal(0, 0.8)
            if rng.random() < P_FLAG[grade]:
                z = abs(z) + TAU + 0.2 + rng.exponential(0.6 + 0.3 * grade)
                z = -z if FLAG_RULES[k] == "low" else z
            row[f"z_{k}"] = z
            row[k] = personal[k] + z * SPREAD[k]
        rows.append(row)
    return rows


def synthetic_records(seed: int = 2024) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for farm, (cows, days, measured, recover) in SYNTH_FARMS.items():
        for cow in range(1, cows + 1):
            rows += _synthetic_cow(rng, farm, cow, days, measured, recover)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- entry point
def load_records(source: str | None = None) -> tuple[pd.DataFrame, str]:
    """Return the scored snapshot table and the name of the source used."""
    source = (source or os.environ.get("FARMPULSE_DATA", "auto")).lower()
    if source == "inrae" or (source == "auto" and inrae_available()):
        raw, used = load_inrae(), "inrae"
    else:
        raw, used = synthetic_records(), "synthetic"
    records = add_levels(raw).sort_values(["cow_id", "ts"]).reset_index(drop=True)
    return records, used
