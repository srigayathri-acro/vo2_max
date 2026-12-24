"""
PREDICT - VO2max for a new athlete from wearable training data + height + weight
================================================================================
    VO2max (ml/kg/min) = intercept + bmi_coef x BMI + slope_coef x slope
        BMI   = weight_kg / (height_m)^2
        slope = HR-vs-RMS slope of the athlete's stitched reliable segments (hr_rms_relationship.py)

Coefficients come from models/vo2max_v16_equation.json (written by training.py).
If that file does not exist yet, the original v16 coefficients below are used.

Run (from the vo2max_v16 folder):
    .venv\\Scripts\\python.exe predict.py --folder "DATA\\Ajay D" --height 183.8 --weight 74.5
Optional:  --name "Ajay D"   --test-date 2025-03-03   --actual 59.4
Outputs:   output/predictions/<name>/  <name>_hr_rms.png, <name>_segments.csv, <name>_result.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import segment_extraction_and_cleaning as sec
import hr_rms_relationship as hrr

warnings.filterwarnings("ignore")
PROJECT_DIR = Path(__file__).resolve().parent
EQUATION_FILE = PROJECT_DIR / "models" / "vo2max_v16_equation.json"
ORIGINAL_V16_EQUATION = dict(intercept=103.967, bmi_coef=-1.8599, slope_coef=-146.723, median_bmi_if_unknown=21.5)


def load_equation() -> dict:
    if EQUATION_FILE.exists():
        return {**json.loads(EQUATION_FILE.read_text()), "source": EQUATION_FILE.name}
    return {**ORIGINAL_V16_EQUATION, "source": "original v16 coefficients (training.py not run yet)"}


def body_mass_index(weight_kg, height_cm):
    return weight_kg / (height_cm / 100) ** 2


def vo2max_from_slope(slope, bmi, eq):
    if slope is None or not np.isfinite(slope):
        return np.nan
    bmi = bmi if np.isfinite(bmi) else eq["median_bmi_if_unknown"]
    return eq["intercept"] + eq["bmi_coef"] * bmi + eq["slope_coef"] * slope


def date_to_epoch(date_text):
    if not date_text:
        return None
    return (pd.Timestamp(date_text, tz="UTC") - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds()


def predict_athlete(folder, height_cm, weight_kg, name=None, test_date=None, actual=None, out_dir=None):
    """Full prediction for one athlete. Returns the result dict; writes plot + tables to out_dir."""
    folder = Path(folder).resolve()
    name = name or folder.name
    eq = load_equation()
    bmi = body_mass_index(weight_kg, height_cm)

    hr_stream, rms_stream = sec.load_wearable_folder(folder)                   # load
    analysis = hrr.analyse_athlete(hr_stream, rms_stream, "free_training", date_to_epoch(test_date))
    seg = analysis["segments"]
    seg["segment_vo2max"] = [vo2max_from_slope(s, bmi, eq) for s in seg.slope]  # VO2max per segment
    used = seg[seg.used]
    summary = analysis["summary"]
    result = dict(athlete=name, height_cm=height_cm, weight_kg=weight_kg, bmi=bmi, **summary,
                  predicted_vo2max=vo2max_from_slope(summary["slope"], bmi, eq),  # official: pooled slope
                  segment_vo2max_median=float(used.segment_vo2max.median()),
                  actual_vo2max=actual if actual is not None else np.nan, equation_source=eq["source"])
    result["difference"] = result["predicted_vo2max"] - result["actual_vo2max"]

    out_dir = Path(out_dir or PROJECT_DIR / "output" / "predictions" / name.replace(" ", "_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = name.replace(" ", "_")
    seg.to_csv(out_dir / f"{stem}_segments.csv", index=False)
    pd.DataFrame([result]).to_csv(out_dir / f"{stem}_result.csv", index=False)
    result["plot"] = out_dir / f"{stem}_hr_rms.png"
    hrr.plot_athlete(name, analysis, result, result["plot"])
    return result, eq


def print_report(r, eq):
    print("\n================ VO2max v16 prediction ================")
    print(f"Athlete            : {r['athlete']}")
    print(f"Height / weight    : {r['height_cm']:.1f} cm / {r['weight_kg']:.1f} kg  ->  BMI {r['bmi']:.2f}")
    print(f"Data used          : {r['data_period']}, {r['first_date']} to {r['last_date']}")
    print(f"Segments           : {r['n_segments_used']} used / {r['n_segments_reliable']} reliable / "
          f"{r['n_segments_total']} total ({r['n_segments_outlier']} outlier slopes dropped), {r['n_sessions']} sessions")
    print(f"Hours of windows   : {r['hours_used']:.1f} h  ({r['n_fit_windows']} in fit, {r['n_sprint_windows']} sprint)")
    print(f"Predicted VO2max   : {r['predicted_vo2max']:.1f} ml/kg/min")
    print(f"Plot               : {r['plot']}")


def main():
    p = argparse.ArgumentParser(description="VO2max from wearable training data + height + weight")
    p.add_argument("--folder", required=True, help="folder with *Corrected-HR-Training* and *Accelerometer-RMS* exports")
    p.add_argument("--height", required=True, type=float, help="cm")
    p.add_argument("--weight", required=True, type=float, help="kg")
    p.add_argument("--name")
    p.add_argument("--test-date", help="YYYY-MM-DD: use +-120 d around this date instead of the latest 120 d")
    p.add_argument("--actual", type=float, help="known CPET VO2max (comparison only)")
    a = p.parse_args()
    if not Path(a.folder).is_dir():
        sys.exit(f"Folder not found: {a.folder}")
    print_report(*predict_athlete(a.folder, a.height, a.weight, a.name, a.test_date, a.actual))


if __name__ == "__main__":
    main()
