"""Learn the RELATIONSHIP  RMS (movement) -> expected HR  from the wearable data (ExtraTreesRegressor).

    python training/train_rms_hr.py

Why: (1) the segmenter uses it as a coherence check (does the measured HR make sense for the movement?);
     (2) it gives the link  RMS -> HR -> VO2  when only RMS is available (prediction/pipeline.py, column vo2_from_rms).
Inputs : athlete-normalised RMS (RMS / the athlete's own 95th percentile) at the current moment and averaged over
         the last 15/30/60/120/180 s, plus age, sex, height, weight.  Target: measured HR.
Validation: leave-athletes-out (an athlete never in train and test together).
Also writes outputs/athlete_calibration.csv (rms_ref, hr_max_obs, hr_rest_proxy per athlete).
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

import config
from common import calibration, features, io_wearable
from common.metrics_utils import regression_metrics

warnings.filterwarnings("ignore")


def build_table():
    labels = io_wearable.load_labels(config.LABELS_CSV)
    parts, cal_rows = [], []
    for _, lab in labels.iterrows():
        folder = config.WEARABLE_DIR / lab["person_id"]
        sessions = io_wearable.load_athlete_sessions(folder) if folder.exists() else []
        if not sessions:
            continue
        prof = io_wearable.profile_from_label(lab)
        cal = calibration.compute_calibration(sessions)
        cal_rows.append({"athlete_id": lab["person_id"], **cal})
        for s in sessions:
            s = s.dropna(subset=["rms"])
            if len(s) < 60:
                continue
            f = features.build_rms_hr_features(s[["t", "rms"]], prof, cal["rms_ref"])
            f["hr"] = s["hr"].values
            f = f[(f["hr"] > config.HR_MIN) & (f["hr"] < config.HR_MAX)]
            f = f.iloc[::config.RMS_HR_STRIDE]
            f["athlete_id"] = lab["person_id"]
            parts.append(f)
    calibration.save_calibration(cal_rows)
    D = pd.concat(parts, ignore_index=True).dropna(subset=features.RMS2HR_FEATS + ["hr"])
    return D


def make_model():
    return ExtraTreesRegressor(n_estimators=config.RMS_HR_TREES, min_samples_leaf=config.RMS_HR_MIN_LEAF,
                               max_features=0.8, n_jobs=-1, random_state=config.RANDOM_STATE)


def main():
    D = build_table()
    if len(D) > config.RMS_HR_MAX_ROWS:
        D = D.sample(config.RMS_HR_MAX_ROWS, random_state=config.RANDOM_STATE).reset_index(drop=True)
    cols = features.RMS2HR_FEATS
    ath = D["athlete_id"].nunique()
    print(f"RMS->HR table: {len(D)} rows, {ath} athletes")

    oof = np.zeros(len(D))
    for tr, va in GroupKFold(n_splits=min(5, ath)).split(D, groups=D["athlete_id"]):
        oof[va] = make_model().fit(D.iloc[tr][cols], D.iloc[tr]["hr"]).predict(D.iloc[va][cols])
    m = regression_metrics(D["hr"], oof)
    resid_sd = float(np.std(D["hr"].values - oof))
    base = regression_metrics(D["hr"], np.full(len(D), D["hr"].mean()))
    print("leave-athletes-out  RMS->HR :", {k: round(v, 3) for k, v in m.items() if k in ("R2", "RMSE", "MAE")})
    print("guess-the-mean HR           :", {k: round(v, 3) for k, v in base.items() if k in ("R2", "RMSE", "MAE")})
    per = []
    for a, g in D.assign(oof=oof).groupby("athlete_id"):
        r = regression_metrics(g["hr"], g["oof"])
        per.append({"athlete": a, "n": len(g), "R2": r["R2"], "RMSE": r["RMSE"], "bias": r["Bias"]})
    P = pd.DataFrame(per).round(2)
    print(P.to_string(index=False))
    P.to_csv(config.OUT_DIR / "rms_to_hr_per_athlete.csv", index=False)

    art = {"type": "rms_to_hr", "features": cols, "model": make_model().fit(D[cols], D["hr"]),
           "coherence_bpm": float(config.COHERENCE_K * resid_sd), "residual_sd": resid_sd,
           "cv": m, "version": 1}
    joblib.dump(art, config.RMS_HR_MODEL)
    with open(config.OUT_DIR / "rms_to_hr_report.json", "w") as fh:
        json.dump({"leave_athletes_out": m, "baseline_mean": base, "coherence_bpm": art["coherence_bpm"]}, fh, indent=2, default=float)
    print(f"coherence tolerance = {art['coherence_bpm']:.1f} bpm  | saved -> {config.RMS_HR_MODEL}")


if __name__ == "__main__":
    main()
