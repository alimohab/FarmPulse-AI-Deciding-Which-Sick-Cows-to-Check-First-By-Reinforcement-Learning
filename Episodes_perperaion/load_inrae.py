"""Section 4.1 of the notebook: hourly behaviour of every INRAE cow (repo code)."""
import pandas as pd

from config import BEHAVIOURS, HEALTH_COLS


def load_inrae_hourly(inrae_paths):
    frames = []
    for farm in range(1, 5):
        df = pd.read_csv(inrae_paths[f"dataset{farm}-1.csv"])
        df["farm"] = farm
        frames.append(df)

    raw = pd.concat(frames, ignore_index=True)
    raw[HEALTH_COLS] = raw[HEALTH_COLS].fillna(0)
    raw["ts"] = pd.to_datetime(raw["date"]) + pd.to_timedelta(raw["hour"], unit="h")
    raw["cow_id"] = raw["farm"].astype(str) + "_" + raw["cow"].astype(str)
    raw["record"] = raw[HEALTH_COLS].max(axis=1)

    inrae_hourly = {}
    for (farm, cow_id), d in raw.groupby(["farm", "cow_id"]):
        d = d.drop_duplicates("ts").set_index("ts").sort_index()
        d = d.reindex(pd.date_range(d.index.min().normalize(), d.index.max(), freq="h"))
        hourly = pd.DataFrame({name: d[col] / 3600 for name, col in BEHAVIOURS.items()}, index=d.index)
        hourly["record"] = d["record"]
        inrae_hourly[(farm, cow_id)] = hourly

    print(f"INRAE: {len(inrae_hourly)} cows, {sum(len(h) for h in inrae_hourly.values()):,} cow-hours")
    return inrae_hourly
