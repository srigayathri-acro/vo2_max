"""Honest end-to-end check on YOUR wearable athletes that have a lab VO2max in data/labels.csv.

    python prediction/validate_on_wearable.py
For each athlete: run all sessions through segmentation + HR->VO2, estimate VO2max (2 methods), compare with the lab value.
Athletes whose CPET file is in the TRAINING set are marked leak=True and excluded from the headline numbers.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd

import config
from common import calibration, inference, io_wearable
from common.metrics_utils import regression_metrics
from prediction import pipeline


def main():
    base = inference.load_artifact(str(config.BASE_MODEL))
    rms_hr = joblib.load(config.RMS_HR_MODEL) if config.RMS_HR_MODEL.exists() else None
    train_names = {a.lower().split()[0] for a in base["train_athletes"]}
    labels = io_wearable.load_labels(config.LABELS_CSV)
    rows = []
    for _, lab in labels.iterrows():
        folder = config.WEARABLE_DIR / lab["person_id"]
        sessions = io_wearable.load_athlete_sessions(folder) if folder.exists() else []
        if not sessions:
            continue
        prof = io_wearable.profile_from_label(lab)
        cal = calibration.compute_calibration(sessions)
        S = []
        for s in sessions:
            o = pipeline.process_session(base, s[["t", "hr", "rms"]], prof, cal["rms_ref"], cal["hr_max_obs"], rms_hr)
            S.append(pipeline.summarize(o, base, prof, cal["hr_max_obs"]))
        S = pd.DataFrame(S)
        rows.append({"athlete": lab["person_id"], "lab_vo2max": lab["vo2max"], "sessions": len(S),
                     "reliable_%": S["reliable_share_%"].mean(),
                     "peak_reliable": S["vo2max_peak_reliable_ml_kg_min"].max(),
                     "at_hrmax": S["vo2max_at_hrmax_ml_kg_min"].max(), "hrmax_obs": cal["hr_max_obs"],
                     "leak": lab["person_id"].lower().split()[0] in train_names})
    T = pd.DataFrame(rows).round(1)
    T.to_csv(config.OUT_DIR / "validation_wearable_vo2max.csv", index=False)
    print(T.to_string(index=False))
    C = T[~T["leak"]]
    print(f"\nClean athletes (not in training): n={len(C)}")
    for col in ("peak_reliable", "at_hrmax"):
        ok = C[col].notna()
        m = regression_metrics(C.loc[ok, "lab_vo2max"], C.loc[ok, col])
        b = regression_metrics(C.loc[ok, "lab_vo2max"], np.full(ok.sum(), C.loc[ok, "lab_vo2max"].mean()))
        print(f"  {col:14s} MAE={m['MAE']:.2f} RMSE={m['RMSE']:.2f} bias={m['Bias']:+.2f} | guess-the-mean MAE={b['MAE']:.2f} RMSE={b['RMSE']:.2f}")


if __name__ == "__main__":
    main()
