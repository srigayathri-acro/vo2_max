import numpy as np, pandas as pd
from . import config as C
from .cpet_loader import load_test, find_cpet_files
from .features import build_features


def build_table(files, step=1):
    """Stack all tests into one feature table (one row per second) with subject id and target."""
    rows, infos = [], []
    for f in files:
        r = load_test(f); d, i = r["df"], r["info"]
        F = build_features(d["hr"].values, i["hrmax"], d["rf"].values)
        F["pct"] = (d["vo2"] / i["vo2max"]).values
        F["vo2"] = d["vo2"].values
        F["vo2max"] = i["vo2max"]; F["hrmax"] = i["hrmax"]
        F["subject"] = i["subject"]; F["t"] = d["t"].values; F["phase"] = d["phase"].values
        F = F.dropna(subset=["pct"]).iloc[::step]
        rows.append(F); infos.append(i)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(infos)
