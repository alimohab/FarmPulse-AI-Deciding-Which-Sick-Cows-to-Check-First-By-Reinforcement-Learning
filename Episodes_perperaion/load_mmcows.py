"""Sections 4.2 to 4.4 of the notebook: MmCows behaviour, health events and optional extras (repo code).

The notebook used the globals ``mm_root`` and ``mm_year``; here they are passed as arguments, nothing else changes.
"""
import re

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

from config import SEED

MM_COWS = list(range(1, 11))
MM_LABEL_DAY = "0725"
MM_BEHAVIOURS = {1: "walking", 2: "standing", 3: "feed up", 4: "feed down", 5: "licking", 6: "drinking", 7: "lying"}
MM_GROUPS = {"walking": [1, 2, 5], "eating": [3, 4], "drinking": [6], "lying": [7]}
MM_UTC_OFFSET = 5 * 3600

HEALTH_EVENTS = (r"mastitis|lame|ketosis|metritis|fever|pneumonia|scour|diarrh|sick|injur|treat|abscess|dermatitis"
                 r"|foot rot|hoof rot|ulcer|displaced|retained|hypocalc|bloat|acidosis|abort|infection|swollen")


# ---------------------------------------------------------------- 4.2 helpers and behaviour classifier

def mm_files(mm_root, sub, key):
    folder = mm_root / sub
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".csv", ".xlsx", ".xls") and key in p.as_posix())


def read_table(p):
    return pd.read_excel(p) if p.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(p)


def read_all(files):
    return pd.concat([read_table(p) for p in files], ignore_index=True) if files else pd.DataFrame()


def value_columns(df):
    skip = {"timestamp", "datetime", "behavior", "date", "time"}
    return [c for c in df.columns if str(c).lower() not in skip and pd.api.types.is_numeric_dtype(df[c])]


def to_local(ts_seconds):
    return pd.to_datetime(ts_seconds - MM_UTC_OFFSET, unit="s")


def cow_number(value):
    found = re.findall(r"\d+", str(value))
    return int(found[0]) if found else None


def parse_days(values, mm_year):
    if pd.api.types.is_numeric_dtype(values) and values.dropna().gt(1e9).all():
        return to_local(values).dt.normalize()
    days = pd.to_datetime(values, errors="coerce", format="mixed")
    year = mm_year if days.dt.year.min() < 2000 else None
    if year:
        days = days.map(lambda d: d.replace(year=year) if pd.notna(d) else d)
    return days.dt.normalize()


def mm_position_features(mm_root, cow):
    uwb = read_all(mm_files(mm_root, "main_data/uwb", f"T{cow:02d}"))
    ankle = read_all(mm_files(mm_root, "main_data/ankle", f"C{cow:02d}"))
    feats = uwb[["timestamp"] + value_columns(uwb)].dropna().astype("float64").sort_values("timestamp")
    if len(ankle):
        ankle = ankle[["timestamp"] + value_columns(ankle)].astype("float64").sort_values("timestamp")
        feats = pd.merge_asof(feats, ankle, on="timestamp", direction="nearest")
    return feats.dropna()


def train_behaviour_classifier(mm_root):
    """Checks a random forest on cows 9 and 10, then fits it on every labelled cow.

    Returns (mm_feats, mm_year, behaviour_clf, feature_cols).
    """
    mm_feats = {c: mm_position_features(mm_root, c) for c in MM_COWS}
    mm_year = int(to_local(pd.Series([next(iter(mm_feats.values()))["timestamp"].iloc[0]])).dt.year.iloc[0])
    labelled = []
    for c, f in mm_feats.items():
        lab = read_all(mm_files(mm_root, "behavior_labels/individual", f"C{c:02d}_{MM_LABEL_DAY}"))
        if len(lab):
            lab = lab.loc[lab["behavior"] != 0, ["timestamp", "behavior"]].astype("float64")
            labelled.append(f.merge(lab, on="timestamp").assign(cow=c))
    mm_train = pd.concat(labelled, ignore_index=True)
    feature_cols = [c for c in mm_train.columns if c not in ("timestamp", "behavior", "cow")]

    held_out = mm_train["cow"].isin([9, 10])
    check = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1)
    check.fit(mm_train.loc[~held_out, feature_cols], mm_train.loc[~held_out, "behavior"].astype(int))
    pred = check.predict(mm_train.loc[held_out, feature_cols])
    present = sorted(set(mm_train["behavior"].astype(int)))
    print("Behaviour classifier on cows 9 and 10 (not used in training):")
    print(classification_report(mm_train.loc[held_out, "behavior"].astype(int), pred, labels=present,
                                target_names=[MM_BEHAVIOURS[b] for b in present], zero_division=0))

    behaviour_clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1)
    behaviour_clf.fit(mm_train[feature_cols], mm_train["behavior"].astype(int))
    return mm_feats, mm_year, behaviour_clf, feature_cols


# ---------------------------------------------------------------- 4.3 hourly behaviour and health events

def mm_hourly_behaviour(mm_feats, cow, behaviour_clf, feature_cols):
    f = mm_feats[cow].copy()
    f["behavior"] = behaviour_clf.predict(f[feature_cols])
    hour = to_local(f["timestamp"]).dt.floor("h")
    hourly = pd.DataFrame({g: f["behavior"].isin(ids).groupby(hour).mean() for g, ids in MM_GROUPS.items()})
    counts = f.groupby(hour).size()
    return hourly[counts >= 120]


def mm_health_table(mm_root, mm_year):
    rows = []
    for p in mm_files(mm_root, "sub_data/health_records", ""):
        df = read_table(p)
        if df.empty:
            continue
        cow = cow_number(p.stem)
        date_col = next((c for c in df.columns if "date" in str(c).lower() or "time" in str(c).lower()), df.columns[0])
        text = df.drop(columns=[date_col]).fillna("").astype(str).agg(" ".join, axis=1)
        rows.append(pd.DataFrame({"cow": cow, "day": parse_days(df[date_col], mm_year), "event": text,
                                  "health": text.str.lower().str.contains(HEALTH_EVENTS)}))
    table = pd.concat(rows, ignore_index=True).dropna(subset=["day"]) if rows else pd.DataFrame(columns=["cow", "day", "event", "health"])
    kind = table["event"].str.split().str[0]
    print("MmCows record types, kept as health events or dropped:")
    print(pd.crosstab(kind, table["health"].map({True: "kept", False: "dropped"})).sort_values("dropped", ascending=False).head(20))
    return table[table["health"]]


def load_mm_hourly(mm_root):
    """Runs 4.2 and 4.3. Returns {(5, '5_Cxx'): hourly frame}."""
    mm_feats, mm_year, behaviour_clf, feature_cols = train_behaviour_classifier(mm_root)
    mm_hourly = {}
    health = mm_health_table(mm_root, mm_year)
    print(f"health events kept: {len(health)}")
    for c in MM_COWS:
        behaviour = mm_hourly_behaviour(mm_feats, c, behaviour_clf, feature_cols)
        grid = pd.date_range(behaviour.index.min().normalize(), behaviour.index.max(), freq="h")
        hourly = behaviour.reindex(grid)
        sick_days = set(health.loc[health["cow"] == c, "day"])
        hourly["record"] = pd.Series(grid.normalize(), index=grid).isin(sick_days).astype(float)
        mm_hourly[(5, f"5_C{c:02d}")] = hourly
    print(f"MmCows: {len(mm_hourly)} cows, {sum(len(h) for h in mm_hourly.values()):,} cow-hours")
    return mm_hourly


# ---------------------------------------------------------------- 4.4 optional CBT, milk and THI

def mm_extra_hourly(mm_root, sub, cow_keys, how="mean"):
    """Hourly series from one MmCows folder: the first numeric column that is not a timestamp."""
    files = [p for key in cow_keys for p in mm_files(mm_root, sub, key)]
    if not files:
        return None
    df = read_all(files)
    cols = value_columns(df)
    if "timestamp" not in df.columns or not cols:
        print(f"  {sub}: could not find a timestamp and a value column in {list(df.columns)[:8]}")
        return None
    hour = to_local(df["timestamp"].astype("float64")).dt.floor("h")
    return getattr(df[cols[0]].astype("float64").groupby(hour), how)()


def load_mm_extras(mm_root):
    mm_extras = {}
    for sub in ("main_data/cbt", "main_data/milk", "main_data/thi"):
        found = sorted((mm_root / sub).rglob("*.*"))[:5] if (mm_root / sub).exists() else []
        print(f"{sub}: e.g. {[p.name for p in found]}")
        if found:
            try:
                print("  columns:", list(read_table(found[0]).columns)[:10])
            except Exception as e:
                print("  could not read:", e)
    thi_herd = None
    try:
        thi_herd = mm_extra_hourly(mm_root, "main_data/thi", [""])
    except Exception as e:
        print("THI skipped:", e)
    for c in MM_COWS:
        extra = {}
        for name, sub in (("cbt", "main_data/cbt"), ("milk", "main_data/milk")):
            try:
                s = mm_extra_hourly(mm_root, sub, [f"T{c:02d}", f"C{c:02d}"])
                if s is not None:
                    extra[name] = s
            except Exception as e:
                print(f"cow {c}: {name} skipped ({e})")
        if thi_herd is not None:
            extra["thi"] = thi_herd
        mm_extras[(5, f"5_C{c:02d}")] = pd.DataFrame(extra)
    print("extra measures loaded for", sum(len(v.columns) > 0 for v in mm_extras.values()), "cows")
    return mm_extras
