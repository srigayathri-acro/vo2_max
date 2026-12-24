"""Polar-style VO2max from the morning readiness (resting) measurements.

  python scripts/predict_cli.py          -> paste the athlete folder (needs *Readiness-Metrics*.csv)
  python scripts/predict_cli.py "D:/data/Ajay D" --sex M --age 22 --height 178 --weight 70
Output: outputs/<Athlete Name>/polar_vo2max_daily.csv + polar_summary.csv
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src.model import PolarNet, design
from src.profile import athlete_name, get_profile
from src.fitness_class import fitness_class, LABELS

DEFAULT_REST_OFFSET = 25.0   # bpm: lab pre-test resting HR (seated) minus wearable morning HR, mean of 4 paired athletes


def ask(txt, cast=str):
    v = input(txt).strip()
    return cast(v) if v else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("folder", nargs="?")
    ap.add_argument("--sex"); ap.add_argument("--age", type=float); ap.add_argument("--height", type=float)
    ap.add_argument("--weight", type=float); ap.add_argument("--rest-offset", type=float, default=DEFAULT_REST_OFFSET)
    ap.add_argument("--no-hr", action="store_true", help="ignore resting HR (sex/age/height only)")
    a = ap.parse_args()
    folder = Path((a.folder or input("Paste the athlete folder path (with the Readiness-Metrics csv): ")).strip().strip('"\'')).expanduser()
    f = sorted(folder.glob("*Readiness-Metrics*.csv"))
    if not f:
        sys.exit("No '*Readiness-Metrics*.csv' in that folder (morning resting HR + RMSSD are required).")
    name = athlete_name(folder)
    prof = get_profile(name, dict(sex=a.sex, age=a.age, height_cm=a.height, weight_kg=a.weight))
    for k, q, cast in (("sex", "Sex (M/F): ", str), ("age", "Age (years): ", float),
                       ("height_cm", "Height (cm): ", float), ("weight_kg", "Weight (kg): ", float)):
        while prof[k] is None:
            prof[k] = ask(q, cast)
    print(f"Athlete: {name} | {prof['sex']} {prof['age']:.0f} y {prof['height_cm']:.0f} cm {prof['weight_kg']:.0f} kg [{prof['source'] or 'manual'}]")

    R = pd.read_csv(f[0]); R = R[R["report_quality"] >= 0.8].copy()          # drop poor-quality measurements
    R["date"] = pd.to_datetime(R["start_time"], utc=True, format="mixed").dt.tz_convert(None).dt.date
    R = R.sort_values("date")
    net = PolarNet.load(C.MODEL_DIR / ("polar_net_nohr.joblib" if a.no_hr else "polar_net.joblib"))
    X = design(pd.DataFrame({"sex": prof["sex"], "age": prof["age"], "height_cm": prof["height_cm"],
                             "rest_hr": R["avg_hr"].values + a.rest_offset, "hrv_log_rmssd": np.log(R["rmssd"].values)}, index=range(len(R))))
    vo2 = net.predict_relative(X, prof["weight_kg"])
    out = pd.DataFrame({"date": R["date"].values, "rest_hr_wearable": R["avg_hr"].values, "rmssd_ms": R["rmssd"].values,
                        "vo2max_ml_kg_min": vo2})
    out["vo2max_7day_median"] = out["vo2max_ml_kg_min"].rolling(7, min_periods=3).median()   # Polar: repeat tests, same time of day
    ref = out["vo2max_7day_median"].fillna(out["vo2max_ml_kg_min"])
    out["fitness_class"] = [fitness_class(v, prof["age"], prof["sex"]) for v in ref]
    out["fitness_label"] = out["fitness_class"].map(LABELS)
    d = C.OUT_DIR / name; d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / "polar_vo2max_daily.csv", index=False, float_format="%.2f")
    s = dict(athlete=name, days=len(out), vo2max_median=out.vo2max_ml_kg_min.median(), vo2max_p10=out.vo2max_ml_kg_min.quantile(.1),
             vo2max_p90=out.vo2max_ml_kg_min.quantile(.9), fitness_class_median=int(out.fitness_class.median()), **{k: prof[k] for k in ("sex", "age", "height_cm", "weight_kg")},
             rest_offset_bpm=0 if a.no_hr else a.rest_offset, model="sex+age+height" if a.no_hr else "sex+age+height+resting HR")
    pd.DataFrame([s]).to_csv(d / "polar_summary.csv", index=False, float_format="%.2f")
    print(f"VO2max median {s['vo2max_median']:.1f} ml/kg/min (p10-p90 {s['vo2max_p10']:.1f}-{s['vo2max_p90']:.1f}), class {s['fitness_class_median']} "
          f"({LABELS[s['fitness_class_median']]}) over {len(out)} mornings -> {d}")


if __name__ == "__main__":
    main()
