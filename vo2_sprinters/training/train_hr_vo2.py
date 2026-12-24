"""Train the BASE HR->VO2 model (ExtraTreesRegressor) on all training data, validate, test on the held-out 400 m set.

    python training/train_hr_vo2.py                    # HR + profile model (works with your current lab data)
    python training/train_hr_vo2.py --features hr_rms  # HR + RMS + profile (needs CPET-aligned RMS data in data/paired)
    python training/train_hr_vo2.py --include-holdout  # final production fit that ALSO uses the 400 m folder
"""
import argparse
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

import config
from common import dataset, features
from common.metrics_utils import regression_metrics
from training import evaluate

warnings.filterwarnings("ignore")


def make_model(**kw):
    return ExtraTreesRegressor(n_estimators=config.N_ESTIMATORS, n_jobs=-1, random_state=config.RANDOM_STATE, **kw)


def grouped_cv(D, cols, params, n_splits):
    pred = np.zeros(len(D))
    for tr, va in GroupKFold(n_splits=n_splits).split(D, groups=D["athlete_id"]):
        m = make_model(**params).fit(D.iloc[tr][cols], D.iloc[tr]["vo2_rel"])
        pred[va] = m.predict(D.iloc[va][cols])
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="hr", choices=list(features.FEATURE_MODES))
    ap.add_argument("--include-holdout", action="store_true", help="also train on the 400 m folder (production fit)")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    mode = a.features
    cols = features.FEATURE_MODES[mode]
    name = a.name or ("base_sprint_hr_vo2" if mode == "hr" else "base_sprint_hr_rms_vo2")

    D = dataset.load_training_table(mode, include_holdout=a.include_holdout)
    athletes = sorted(D["athlete_id"].unique())
    print(f"Training table: {len(D)} rows | {D['file'].nunique()} tests | {len(athletes)} athletes | mode={mode}")
    print("Features used:", cols)

    # ---- 1. choose ExtraTrees hyper-parameters by leave-athletes-out cross-validation
    n_splits = min(config.CV_SPLITS, len(athletes))
    results = []
    for msl, mf in itertools.product(config.GRID["min_samples_leaf"], config.GRID["max_features"]):
        p = {"min_samples_leaf": msl, "max_features": mf}
        t0 = time.time()
        oof = grouped_cv(D, cols, p, n_splits)
        m = regression_metrics(D["vo2_rel"], oof)
        results.append({**p, **m})
        print(f"  CV {p}  R2={m['R2']:.3f} RMSE={m['RMSE']:.2f} MAE={m['MAE']:.2f}  ({time.time() - t0:.0f}s)")
    R = pd.DataFrame(results).sort_values("RMSE")
    R.round(4).to_csv(config.OUT_DIR / f"{name}_cv_grid.csv", index=False)
    best = {"min_samples_leaf": int(R.iloc[0]["min_samples_leaf"]), "max_features": float(R.iloc[0]["max_features"])}
    print("Best:", best)

    # ---- 2. out-of-fold report for the best setting
    oof = grouped_cv(D, cols, best, n_splits)
    cv_res, cv_T, cv_D = evaluate.evaluate_table({"model": type("O", (), {"predict": lambda self, X: oof})(),
                                                  "features": cols, "skip_hrmax": True}, D, f"{n_splits}-fold leave-athletes-out CV")
    cv_T.round(2).to_csv(config.OUT_DIR / f"{name}_cv_per_test.csv", index=False)

    # ---- 3. final fit on ALL training data
    final = make_model(**best).fit(D[cols], D["vo2_rel"])
    art = {"type": "base", "name": name, "sport": "sprint", "mode": mode, "features": cols, "model": final, "params": best,
           "hr_range": [config.HR_MIN, config.HR_MAX],
           "vo2_rel_range": [float(D["vo2_rel"].min()), float(D["vo2_rel"].max())],
           "train_athletes": athletes, "includes_holdout": bool(a.include_holdout), "version": 1}
    joblib.dump(art, config.MODEL_DIR / f"{name}.joblib")
    imp = pd.Series(final.feature_importances_, index=cols).sort_values(ascending=False)
    imp.round(4).to_csv(config.OUT_DIR / f"{name}_feature_importance.csv", header=["importance"])
    print("\nTop features:\n", imp.head(8).round(3).to_string())

    report = {"mode": mode, "features": cols, "best_params": best, "n_rows": int(len(D)),
              "n_athletes": len(athletes), "cross_validation": cv_res,
              "train_in_sample": evaluate.evaluate_table(art, D, "train in-sample")[0]["curve"]}

    # ---- 4. test on the held-out 400 m set (never used for fitting, unless --include-holdout)
    if mode == "hr" and not a.include_holdout and any(config.HOLDOUT_DIR.glob("*.xls*")):
        H = dataset.load_cpet_table(config.HOLDOUT_DIR, mode)
        overlap = set(H["athlete_id"]) & set(athletes)
        if overlap:
            print("[warn] same athlete name in train and holdout:", overlap)
        h_res, h_T, h_D = evaluate.evaluate_table(art, H, "HOLDOUT 400 m (never trained on)")
        h_T.round(2).to_csv(config.OUT_DIR / f"{name}_holdout_400m_per_test.csv", index=False)
        evaluate.plot_set(h_D, h_T, config.OUT_DIR / f"{name}_holdout_400m_curves.png", "Held-out 400 m athletes")
        report["holdout_400m"] = h_res
        print("\n===== HOLDOUT 400 m =====")
        print(h_T.round(2).to_string(index=False))
        print(json.dumps({k: h_res[k] for k in h_res if k != "set"}, indent=2, default=float))

    print("\n===== CROSS-VALIDATION =====")
    print(json.dumps(cv_res, indent=2, default=float))
    with open(config.OUT_DIR / f"{name}_report.json", "w") as fh:
        json.dump(report, fh, indent=2, default=float)
    print(f"\nSaved model -> {config.MODEL_DIR / (name + '.joblib')}")


if __name__ == "__main__":
    main()
