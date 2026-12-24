"""Readers for the wearable export (Netrin-style zips: Corrected-HR sessions + Accelerometer-RMS).

Expected folder:  data/wearable/<Athlete name>/*Corrected-HR-Training-Sessions*.zip
                                              /*Accelerometer-RMS*.zip
Each csv inside a zip: athlete_id, session_id, timestamp, value   (3 s epochs).
"""
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def _read_zip(zip_path):
    out = []
    with zipfile.ZipFile(zip_path) as z:
        for n in sorted(x for x in z.namelist() if x.lower().endswith(".csv")):
            d = pd.read_csv(io.BytesIO(z.read(n)))
            if len(d):
                out.append(d)
    return out


def _first(folder, pattern):
    hits = sorted(Path(folder).glob(pattern))
    return hits[0] if hits else None


def _merge(hr_df, rms_df):
    h = hr_df[["timestamp", "value"]].rename(columns={"value": "hr"}).copy()
    h["timestamp"] = pd.to_datetime(h["timestamp"], utc=True, format="mixed")
    h = h.sort_values("timestamp")
    if rms_df is not None:
        r = rms_df[["timestamp", "value"]].rename(columns={"value": "rms"}).copy()
        r["timestamp"] = pd.to_datetime(r["timestamp"], utc=True, format="mixed")
        h = pd.merge_asof(h, r.sort_values("timestamp"), on="timestamp", direction="nearest",
                          tolerance=pd.Timedelta("1500ms"))
    else:
        h["rms"] = np.nan
    h = h.dropna(subset=["hr"]).reset_index(drop=True)
    h["t"] = (h["timestamp"] - h["timestamp"].iloc[0]).dt.total_seconds() if len(h) else []
    return h


def load_athlete_sessions(person_dir):
    """-> list of DataFrames [session_id, timestamp, t, hr, rms], one per training session."""
    hr_zip = _first(person_dir, "*Corrected-HR-Training-Sessions*.zip")
    rms_zip = _first(person_dir, "*Accelerometer-RMS*.zip")
    if hr_zip is None:
        return []
    rms_by = {d["session_id"].iloc[0]: d for d in _read_zip(rms_zip)} if rms_zip else {}
    sessions = []
    for h in _read_zip(hr_zip):
        sid = h["session_id"].iloc[0]
        m = _merge(h, rms_by.get(sid))
        if len(m) > 20:
            m["session_id"] = sid
            sessions.append(m[["session_id", "timestamp", "t", "hr", "rms"]])
    return sessions


def load_labels(labels_csv):
    """labels.csv -> DataFrame with profile columns; adds 'sex_num' etc. unchanged."""
    return pd.read_csv(labels_csv)


def profile_from_label(row):
    return {"athlete_id": row["person_id"], "age": float(row["age"]), "sex": str(row["sex"]),
            "height_cm": float(row["height_cm"]), "weight_kg": float(row["weight_kg"])}
