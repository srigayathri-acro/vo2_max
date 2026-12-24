"""
TRAINING - fit the v16 equation   VO2max = intercept + bmi_coef x BMI + slope_coef x slope
=========================================================================================
1. For every training athlete: load wearable data -> segments -> stitched slope
   (exactly the same code as predict.py uses, so training and prediction slopes match).
2. Huber regression (robust to one or two odd athletes) on BMI + slope.
   Training set = free-training athletes with a CPET VO2max + the 4 ramp-test athletes.
3. Honest accuracy: leave-one-athlete-out over the free-training CPET athletes
   (each athlete predicted by an equation fitted without them).
4. Writes models/vo2max_v16_equation.json (predict.py uses it from then on)
   and output/training/training_table.csv + leave_one_out.csv.

Run (from the vo2max_v16 folder):   .venv\\Scripts\\python.exe training.py
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import segment_extraction_and_cleaning as sec
import hr_rms_relationship as hrr

warnings.filterwarnings("ignore")
PROJECT_DIR = Path(__file__).resolve().parent
LABELS_FILE = PROJECT_DIR / "DATA" / "training_labels.csv"   # VO2max, weight, height, CPET time per athlete
OUT_DIR = PROJECT_DIR / "output" / "training"
EQUATION_FILE = PROJECT_DIR / "models" / "vo2max_v16_equation.json"

V11 = PROJECT_DIR.parent / "vo2max_v11" / "data" / "dataset" / "WEARABLE"
BR = PROJECT_DIR.parent / "vo2_framework_with_breath_rate" / "data" / "sprint" / "wearable"
RAMP_FOLDER = V11 / "Yesh_Ganesh_Abhisek_Karthikrishna"     # 4 athletes' lab ramp tests in one folder
RAMP_TEST_DURATION_S, RAMP_PADDING_S = 1800, 120

# athlete -> wearable folder(s). Several folders are merged (duplicates removed).
TRAINING_ATHLETES = {
    "Yesh": [RAMP_FOLDER], "Ganesh": [RAMP_FOLDER], "Abhisek": [RAMP_FOLDER], "Karthikrishna": [RAMP_FOLDER],
    "Nirmal Kumar": [V11 / "Nirmal Kumar", BR / "Nirmal Kumar"],
    "Surendhar G": [V11 / "Surendhar G"],
    "Manoj Kumar S": [V11 / "Manoj kumar S", BR / "Manojkumar S"],
    "Niruba": [V11 / "Niruba"],
    "Pragadeesh SK": [V11 / "Pragadeesh SK", BR / "Pragadesh sk"],
    "Gokul V": [V11 / "Gokul V", BR / "Gokul V"],
    "Akash Raj": [V11 / "Akash Raj", BR / "Akash Raj"],
    "Rahul Balaji": [V11 / "Rahul Balaji", BR / "Rahul Balaji"],
    "Vasan C": [V11 / "Vasan C"],
    "Ajay D": [V11 / "Ajay D", BR / "Ajay D"],
    "Sarabeshwar L": [V11 / "Sarabeshwar L", BR / "Sarabeshwar L"],
    "Vignesh V": [BR / "Vignesh V"],
    "Sri Ashwath": [BR / "Sriaswath"],
}
FEATURES = ["bmi", "slope"]


def athlete_slope(name, folders, label) -> dict:
    hr, rms = sec.load_wearable_folder(folders)
    test_time = float(label.cpet_epoch) if np.isfinite(label.cpet_epoch) else None
    if label.type == "ramp_test":          # shared folder: keep only this athlete's test sessions
        hr, rms = sec.keep_sessions_overlapping(hr, rms, test_time - RAMP_PADDING_S,
                                                test_time + RAMP_TEST_DURATION_S + RAMP_PADDING_S)
    summary = hrr.analyse_athlete(hr, rms, label.type, test_time)["summary"]
    return dict(athlete=name, type=label.type, label=label.label, actual_vo2max=label.vo2max,
                bmi=label.weight_kg / (label.height_cm / 100) ** 2, **summary)


def build_training_table() -> pd.DataFrame:
    labels = pd.read_csv(LABELS_FILE).set_index("athlete")
    rows = []
    for name, folders in TRAINING_ATHLETES.items():
        try:
            row = athlete_slope(name, folders, labels.loc[name])
            rows.append(row)
            print(f"  {name:16s} {row['hours_used']:6.1f} h  slope {row['slope']:.5f}  CPET {row['actual_vo2max']}", flush=True)
        except Exception as error:
            print(f"  {name:16s} SKIPPED: {error}")
    return pd.DataFrame(rows)


def new_model():
    return make_pipeline(StandardScaler(), HuberRegressor(max_iter=2000))


def plain_coefficients(model) -> dict:
    """Undo the scaling so the equation uses raw BMI and slope."""
    scaler, huber = model.steps[0][1], model.steps[1][1]
    coef = huber.coef_ / scaler.scale_
    return dict(intercept=float(huber.intercept_ - coef @ scaler.mean_), bmi_coef=float(coef[0]), slope_coef=float(coef[1]))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Step 1: slopes of the training athletes")
    table = build_training_table()
    table.to_csv(OUT_DIR / "training_table.csv", index=False)
    ok = table.dropna(subset=FEATURES + ["actual_vo2max"])
    free = ok[(ok.type == "free_training") & (ok.label == "cpet")]
    ramp = ok[ok.type == "ramp_test"]
    print(f"\nStep 2-3: {len(free)} free-training + {len(ramp)} ramp-test athletes; leave-one-athlete-out")

    loo = []
    for name in free.athlete:
        model = new_model().fit(pd.concat([free[free.athlete != name], ramp])[FEATURES],
                                pd.concat([free[free.athlete != name], ramp]).actual_vo2max)
        row = free[free.athlete == name]
        loo.append(dict(athlete=name, actual=row.actual_vo2max.iloc[0], predicted=model.predict(row[FEATURES])[0]))
    loo = pd.DataFrame(loo)
    loo["error"] = loo.predicted - loo.actual
    loo.to_csv(OUT_DIR / "leave_one_out.csv", index=False)
    print(loo.round(2).to_string(index=False))
    e = loo.error.to_numpy()
    metrics = dict(n=len(e), MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()),
                   within_5_pct=float(100 * (np.abs(e) <= 5).mean()),
                   baseline_MAE_group_mean=float(np.abs(free.actual_vo2max - free.actual_vo2max.mean()).mean()))
    print("metrics:", {k: round(v, 2) for k, v in metrics.items()})

    final = new_model().fit(pd.concat([free, ramp])[FEATURES], pd.concat([free, ramp]).actual_vo2max)
    equation = {**plain_coefficients(final), "median_bmi_if_unknown": float(free.bmi.median()),
                "leave_one_out_metrics": metrics, "fit_settings": hrr.FIT_SETTINGS,
                "segment_settings": sec.SETTINGS}
    EQUATION_FILE.parent.mkdir(exist_ok=True)
    EQUATION_FILE.write_text(json.dumps(equation, indent=2))
    print(f"\nStep 4: VO2max = {equation['intercept']:.3f} {equation['bmi_coef']:+.4f} x BMI "
          f"{equation['slope_coef']:+.3f} x slope  ->  {EQUATION_FILE}")


if __name__ == "__main__":
    main()
