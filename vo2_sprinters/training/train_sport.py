"""Specialise the BASE model for ONE sport, keeping the base model untouched.

    python training/train_sport.py --sport football --data-dir data/football_cpet

How: sport_prediction = base_prediction + ExtraTrees(residual), where the residual model learns the
systematic error the base model makes for that sport (e.g. HR/VO2 relation differs in football).
The base file is embedded in the sport file, so models/sport_<name>.joblib is self-contained and
predict.py / realtime.py / evaluate.py accept it exactly like a base model.
Use CPET data of that sport that was NOT used to train the base model, otherwise the residuals are ~0.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

import config
from common import dataset, inference
from common.metrics_utils import regression_metrics

warnings.filterwarnings("ignore")


def make_res(msl):
    return ExtraTreesRegressor(n_estimators=config.N_ESTIMATORS, min_samples_leaf=msl, max_features=1.0,
                               n_jobs=-1, random_state=config.RANDOM_STATE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sport", required=True)
    ap.add_argument("--data-dir", required=True, help="folder of CPET .xlsx/.xlsm for this sport")
    ap.add_argument("--base", default=str(config.BASE_MODEL))
    ap.add_argument("--min-leaf", type=int, default=60, help="bigger = more conservative correction")
    a = ap.parse_args()

    base = inference.load_artifact(a.base)
    D = dataset.load_cpet_table(a.data_dir, base["mode"])
    base_pred = base["model"].predict(D[base["features"]])
    D["resid"] = D["vo2_rel"] - base_pred
    cols = base["features"]
    athletes = D["athlete_id"].nunique()
    print(f"{a.sport}: {len(D)} rows, {D['file'].nunique()} tests, {athletes} athletes")

    n_splits = min(config.CV_SPLITS, athletes)
    if n_splits < 2:
        raise SystemExit("need at least 2 athletes for validation")
    oof = np.zeros(len(D))
    for tr, va in GroupKFold(n_splits=n_splits).split(D, groups=D["athlete_id"]):
        oof[va] = make_res(a.min_leaf).fit(D.iloc[tr][cols], D.iloc[tr]["resid"]).predict(D.iloc[va][cols])
    m_base = regression_metrics(D["vo2_rel"], base_pred)
    m_sport = regression_metrics(D["vo2_rel"], base_pred + oof)
    print("base only      :", {k: round(v, 3) for k, v in m_base.items() if k in ("R2", "RMSE", "MAE")})
    print("base + residual:", {k: round(v, 3) for k, v in m_sport.items() if k in ("R2", "RMSE", "MAE")})

    art = {"type": "sport", "name": f"sport_{a.sport}", "sport": a.sport, "mode": base["mode"], "features": cols,
           "base": base, "residual_model": make_res(a.min_leaf).fit(D[cols], D["resid"]),
           "hr_range": base["hr_range"], "vo2_rel_range": [float(D["vo2_rel"].min()), float(D["vo2_rel"].max())],
           "version": 1}
    out = config.MODEL_DIR / f"sport_{a.sport}.joblib"
    joblib.dump(art, out)
    with open(config.OUT_DIR / f"sport_{a.sport}_report.json", "w") as fh:
        json.dump({"base_only_cv": m_base, "base_plus_residual_cv": m_sport}, fh, indent=2, default=float)
    print("saved ->", out, "\nKeep it only if 'base + residual' beats 'base only' on your validation.")


if __name__ == "__main__":
    main()
