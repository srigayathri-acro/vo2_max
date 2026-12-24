"""Loader for CPET-aligned HR + RMS + VO2 files (needed to train the 'hr_rms' model).

data/paired/profiles.csv : athlete_id, age, sex, height_cm, weight_kg
data/paired/<anything>.csv: athlete_id, time_s, hr, rms, vo2_ml_kg_min     (one row per wearable sample)
Create these with tools/align_paired.py (see README).
"""
from pathlib import Path

import pandas as pd


def load_paired_folder(folder):
    folder = Path(folder)
    prof_path = folder / "profiles.csv"
    items = []
    if not prof_path.exists():
        return items
    profiles = pd.read_csv(prof_path).set_index("athlete_id")
    for p in sorted(folder.glob("*.csv")):
        if p.name == "profiles.csv":
            continue
        d = pd.read_csv(p)
        need = {"athlete_id", "time_s", "hr", "rms", "vo2_ml_kg_min"}
        if not need <= set(d.columns):
            print(f"[skip] {p.name}: missing columns {need - set(d.columns)}")
            continue
        aid = str(d["athlete_id"].iloc[0])
        if aid not in profiles.index:
            print(f"[skip] {p.name}: athlete_id {aid!r} not in profiles.csv")
            continue
        pr = profiles.loc[aid]
        profile = {"athlete_id": aid, "file": p.name, "age": float(pr["age"]), "sex": str(pr["sex"]),
                   "height_cm": float(pr["height_cm"]), "weight_kg": float(pr["weight_kg"])}
        df = d.rename(columns={"time_s": "t"})[["t", "hr", "rms", "vo2_ml_kg_min"]]
        items.append({"df": df, "profile": profile, "lab": {}})
    return items
