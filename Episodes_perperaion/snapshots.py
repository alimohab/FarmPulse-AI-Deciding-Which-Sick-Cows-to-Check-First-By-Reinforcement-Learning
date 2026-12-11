"""Section 5 of the notebook: hourly snapshots, severity score and level.

Each measure is summed over the last 24 hours and compared with the same cow's previous days at the same hour (up to 7,
at least 3) as a robust z-score; binary flags at tau = 2 give S and the level. New columns are added beside them and
change nothing in S or ``level``:

- ``g_<measure>``: graded flag, clip((|z| - tau) / (Z_MAX - tau), 0, 1) in the unhealthy direction, and ``S_graded``,
  ``level_graded``.
- ``hz_<measure>``: z-score minus the median z of the same farm at the same snapshot (herd adjustment).
"""
import numpy as np
import pandas as pd

from config import (FLAG_RULES, HIGH, IMPUTE_DRINKING, LAMBDA, LEVELS, LOW, MEASURES, MEDIUM, NORMAL, STEP_HOURS,
                    TAU, URGENT, Z_FLOOR, Z_MAX)


def robust_z(series, floor=0.25, min_days=3):
    lags = pd.concat([series.shift(24 * k) for k in range(1, 8)], axis=1)
    enough = lags.notna().sum(axis=1) >= min_days
    med = lags.median(axis=1)
    mad = lags.sub(med, axis=0).abs().median(axis=1) * 1.4826
    return ((series - med) / np.maximum(mad.fillna(floor), floor)).where(enough)


def snapshot_frame(hourly, farm, cow_id, extras=None):
    out = pd.DataFrame(index=hourly.index)
    for name in MEASURES:
        if name not in hourly or hourly[name].isna().all():
            out[name], out[f"z_{name}"] = np.nan, np.nan
            continue
        value = hourly[name].rolling(24, min_periods=16).mean() * 24
        out[name] = value
        out[f"z_{name}"] = robust_z(value, Z_FLOOR[name])
    if extras is not None and len(extras.columns):
        extras = extras.reindex(hourly.index)
        for name in extras.columns:
            out[name] = extras[name].rolling(24, min_periods=12).mean()
            if name in ("cbt", "milk"):
                out[f"z_{name}"] = robust_z(out[name], 0.05)
    out["record"] = hourly["record"].fillna(0).rolling(24, min_periods=1).max()
    out = out[out.index.hour % STEP_HOURS == STEP_HOURS - 1]
    out = out.dropna(subset=["z_walking", "z_eating", "z_lying"])
    out["farm"], out["cow_id"] = farm, cow_id
    return out


def build_records(inrae_hourly, mm_hourly, mm_extras):
    all_hourly = {**inrae_hourly, **mm_hourly}
    if IMPUTE_DRINKING:
        raise NotImplementedError("IMPUTE_DRINKING = True is not carried over here; the repo runs use False.")

    records = pd.concat([snapshot_frame(h, farm, cow_id, mm_extras.get((farm, cow_id)))
                         for (farm, cow_id), h in all_hourly.items()])
    records = records.reset_index(names="ts").sort_values(["cow_id", "ts"]).reset_index(drop=True)
    records["drinking_measured"] = (records["farm"] == 5).astype(float)

    coverage = records.groupby("farm")[[f"z_{m}" for m in MEASURES]].apply(lambda d: d.notna().mean()).round(2)
    coverage.columns = MEASURES
    coverage.insert(0, "cows", records.groupby("farm")["cow_id"].nunique())
    coverage.insert(1, "snapshots", records.groupby("farm").size())
    print(f"{len(records):,} snapshots from {records['cow_id'].nunique()} cows")
    print(coverage)
    return records


def severity_score(df):
    flags = {}
    for k in MEASURES:
        z = df[f"z_{k}"]
        flag = (z < -TAU) if FLAG_RULES[k] == "low" else (z > TAU)
        flags[k] = flag.astype(float).where(z.notna())
    weighted = sum(LAMBDA[k] * flags[k].fillna(0) for k in MEASURES)
    available = sum(LAMBDA[k] * flags[k].notna() for k in MEASURES)
    return 10 * weighted / available, flags


def graded_score(df):
    flags = {}
    for k in MEASURES:
        z = df[f"z_{k}"]
        bad = -z if FLAG_RULES[k] == "low" else z
        flags[k] = ((bad - TAU) / (Z_MAX - TAU)).clip(0, 1).where(z.notna())
    weighted = sum(LAMBDA[k] * flags[k].fillna(0) for k in MEASURES)
    available = sum(LAMBDA[k] * flags[k].notna() for k in MEASURES)
    return 10 * weighted / available, flags


def score_to_level(score):
    return np.select([score < 1, score < 3, score < 6, score < 8], [NORMAL, LOW, MEDIUM, HIGH], URGENT)


def add_scores(records):
    records["S"], flags = severity_score(records)
    for k, v in flags.items():
        records[f"x_{k}"] = v
    records["level"] = score_to_level(records["S"]).astype(int)

    records["S_graded"], gflags = graded_score(records)
    for k, v in gflags.items():
        records[f"g_{k}"] = v
    records["level_graded"] = score_to_level(records["S_graded"]).astype(int)

    for k in MEASURES:
        herd = records.groupby(["farm", "ts"])[f"z_{k}"].transform("median")
        records[f"hz_{k}"] = records[f"z_{k}"] - herd

    counts = records.groupby(["farm", "level"]).size().unstack(fill_value=0)
    counts.columns = [LEVELS[c] for c in counts.columns]
    print(counts)
    return records
