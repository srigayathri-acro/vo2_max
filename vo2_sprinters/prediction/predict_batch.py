"""Predict VO2 and VO2max for NEW HR+RMS data (offline / whole file).

    python prediction/predict_batch.py --input my_sessions.csv --profiles profiles.csv
    python prediction/predict_batch.py --input my.csv --age 22 --sex M --height 178 --weight 65 --athlete-id A001

Input csv : athlete_id (optional), session_id (optional), timestamp, hr, rms
profiles  : athlete_id, age, sex, height_cm, weight_kg
Athlete calibration (rms_ref, hr_max_obs) is read from outputs/athlete_calibration.csv; an athlete missing there
is calibrated from the input file itself (needs a few thousand samples, otherwise RMS checks are skipped).
Outputs (outputs/): <name>_samples.csv (every sample, with reliable flag + VO2), <name>_summary.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd

import config
from common import calibration, inference
from prediction import pipeline


def to_seconds(col):
    num = pd.to_numeric(col, errors="coerce")
    if num.notna().all():
        return num.astype(float) - float(num.iloc[0])
    ts = pd.to_datetime(col, utc=True, format="mixed")
    return (ts - ts.iloc[0]).dt.total_seconds()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--profiles")
    ap.add_argument("--model", default=str(config.BASE_MODEL))
    ap.add_argument("--rms-hr-model", default=str(config.RMS_HR_MODEL))
    ap.add_argument("--athlete-id"); ap.add_argument("--name")
    ap.add_argument("--age", type=float); ap.add_argument("--sex"); ap.add_argument("--height", type=float); ap.add_argument("--weight", type=float)
    a = ap.parse_args()

    base = inference.load_artifact(a.model)
    rms_hr = joblib.load(a.rms_hr_model) if Path(a.rms_hr_model).exists() else None
    cal_all = calibration.load_calibration()
    data = pd.read_csv(a.input)
    if "athlete_id" not in data.columns:
        data["athlete_id"] = a.athlete_id or Path(a.input).stem
    if "session_id" not in data.columns:
        data["session_id"] = "s1"
    profiles = pd.read_csv(a.profiles).astype({"athlete_id": str}).set_index("athlete_id") if a.profiles else None
    if profiles is None and None in (a.age, a.sex, a.height, a.weight):
        raise SystemExit("give --profiles profiles.csv or --age --sex --height --weight")

    samples, summ = [], []
    for aid, ga in data.groupby(data["athlete_id"].astype(str), sort=False):
        if profiles is not None:
            if aid not in profiles.index:
                print(f"[skip] {aid}: not in profiles"); continue
            p = profiles.loc[aid]
            prof = dict(age=float(p["age"]), sex=str(p["sex"]), height_cm=float(p["height_cm"]), weight_kg=float(p["weight_kg"]))
        else:
            prof = dict(age=a.age, sex=a.sex, height_cm=a.height, weight_kg=a.weight)
        cal = cal_all.get(aid)
        if cal is None or not cal.get("rms_ref"):
            tmp = pd.DataFrame({"hr": pd.to_numeric(ga["hr"], errors="coerce"),
                                "rms": pd.to_numeric(ga.get("rms", np.nan), errors="coerce")})
            cal = calibration.compute_calibration([tmp]) if len(tmp) > 2000 else {"rms_ref": None, "hr_max_obs": None}
            print(f"[info] {aid}: calibration computed from the input file ({'ok' if cal.get('rms_ref') else 'too little data - RMS scale check skipped'})")
        sess_out = []
        for sid, g in ga.groupby("session_id", sort=False):
            g = g.sort_values("timestamp").reset_index(drop=True)
            d = pd.DataFrame({"t": to_seconds(g["timestamp"]), "hr": pd.to_numeric(g["hr"], errors="coerce"),
                              "rms": pd.to_numeric(g["rms"], errors="coerce") if "rms" in g.columns else np.nan})
            o = pipeline.process_session(base, d, prof, cal.get("rms_ref"), cal.get("hr_max_obs"), rms_hr)
            o.insert(0, "timestamp", g["timestamp"].values); o.insert(0, "session_id", sid); o.insert(0, "athlete_id", aid)
            sess_out.append(o)
        O = pd.concat(sess_out)
        samples.append(O)
        # athlete-level summary over ALL their sessions (max over sessions for the peak-type estimates)
        per = [pipeline.summarize(s, base, prof, cal.get("hr_max_obs")) for s in sess_out]
        S = pd.DataFrame(per)
        summ.append({"athlete_id": aid, "sessions": len(sess_out),
                     "reliable_share_%": S["reliable_share_%"].mean(), "n_segments": int(S["n_segments"].sum()),
                     "vo2_mean_reliable": S["vo2_mean_reliable_ml_kg_min"].mean(),
                     "vo2max_peak_reliable": S["vo2max_peak_reliable_ml_kg_min"].max(),
                     "vo2max_at_hrmax": S["vo2max_at_hrmax_ml_kg_min"].max(), "hrmax_used": S["hrmax_used_bpm"].max()})
    name = a.name or Path(a.input).stem
    pd.concat(samples).round(3).to_csv(config.OUT_DIR / f"{name}_samples.csv", index=False)
    T = pd.DataFrame(summ).round(2)
    T.to_csv(config.OUT_DIR / f"{name}_summary.csv", index=False)
    print(T.to_string(index=False))
    print("->", config.OUT_DIR / f"{name}_samples.csv")


if __name__ == "__main__":
    main()
