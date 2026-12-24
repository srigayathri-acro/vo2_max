"""Build model-ready tables (features + target) from CPET and/or paired HR+RMS+VO2 data."""
import numpy as np
import pandas as pd

import config
from . import data_paired
from . import features
from . import io_cpet


def table_from_items(items, mode):
    parts = []
    for it in items:
        df, pr = it["df"], it["profile"]
        w = pr["weight_kg"]
        if "vo2_abs" in df.columns:                                   # CPET file (no RMS available)
            if mode == "hr_rms":
                raise ValueError("CPET lab files contain no RMS; 'hr_rms' needs paired data (README, step 'RMS')")
            f = features.build_features(df[["t", "hr"]], pr, mode)
            sm_abs, sm_rel = features.make_target(df["t"], df["vo2_abs"], w)
            f["vo2_abs_raw"] = df["vo2_abs"].values
        else:                                                         # paired file
            cols = ["t", "hr", "rms"] if mode == "hr_rms" else ["t", "hr"]
            d = df.sort_values("t").reset_index(drop=True)
            f = features.build_features(d[cols], pr, mode)
            sm_rel = d["vo2_ml_kg_min"].values
            sm_abs = sm_rel * w
            f["vo2_abs_raw"] = sm_abs
        f["vo2_abs"], f["vo2_rel"] = sm_abs, sm_rel
        f["athlete_id"], f["file"] = pr["athlete_id"], pr["file"]
        f["lab_vo2max_rel"] = it["lab"].get("vo2max_rel", np.nan)
        parts.append(f)
    if not parts:
        return pd.DataFrame()
    D = pd.concat(parts, ignore_index=True)
    need = features.FEATURE_MODES[mode] + ["vo2_rel"]
    return D.dropna(subset=need).reset_index(drop=True)


def load_training_table(mode, include_holdout=False):
    items = []
    if mode == "hr":
        items += io_cpet.load_cpet_folder(config.TRAIN_CPET_DIR)
        if include_holdout:
            items += io_cpet.load_cpet_folder(config.HOLDOUT_DIR)
    items += data_paired.load_paired_folder(config.PAIRED_DIR)
    if not items:
        raise SystemExit(f"No training data found for mode '{mode}'. Check the folders in config.py")
    return table_from_items(items, mode)


def load_cpet_table(folder, mode="hr"):
    return table_from_items(io_cpet.load_cpet_folder(folder), mode)
