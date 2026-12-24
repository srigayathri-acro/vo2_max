"""Command line entry point.

  python main.py list-sports
  python main.py train    --sport sprint                      # train + validate + test, writes models/sprint/
  python main.py train    --sport sprint --include-test       # final model: refit on train AND test lab files
  python main.py train    --sport generic                     # MAIN model (all sports pooled)
  python main.py evaluate --sport sprint --lab-dir NEW_LAB_FOLDER      # score on new labelled CPET files
  python main.py predict  --sport sprint --input my_hr_rms.csv --athlete "Name" --age 21 --sex M --weight 65 --height 175
  python main.py predict  --sport sprint --athlete-folder data/sprint/wearable/"Ajay D" --profile data/sprint/labels.csv
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

import config
import sports  # noqa: F401  (registers all sports)
from core import io_utils as io
from core.registry import REGISTRY, load_model


def profile_from_args(a, name):
    p = {"age": a.age, "sex": a.sex, "weight": a.weight, "height": a.height}
    if a.profile:
        d = pd.read_csv(a.profile)
        d.columns = [c.lower().strip() for c in d.columns]
        idc = next(c for c in ("athlete", "person_id", "name") if c in d.columns)
        row = d[d[idc].astype(str).str.strip().str.lower() == name.strip().lower()]
        if len(row):
            r = row.iloc[0]
            p["age"] = p["age"] if p["age"] is not None else r["age"]
            p["sex"] = p["sex"] if p["sex"] is not None else r["sex"]
            p["weight"] = p["weight"] if p["weight"] is not None else r.get("weight_kg", r.get("weight"))
            p["height"] = p["height"] if p["height"] is not None else r.get("height_cm", r.get("height"))
    missing = [k for k, v in p.items() if v is None]
    if missing:
        sys.exit(f"Missing athlete profile values: {missing}. Give --age --sex --weight --height or --profile file.csv")
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list-sports")
    t = sub.add_parser("train")
    t.add_argument("--sport", default="sprint")
    t.add_argument("--include-test", action="store_true")
    e = sub.add_parser("evaluate")
    e.add_argument("--sport", default="sprint")
    e.add_argument("--lab-dir", required=True)
    pr = sub.add_parser("predict")
    pr.add_argument("--sport", default="sprint")
    pr.add_argument("--input", help="one csv with timestamp,hr,rms columns")
    pr.add_argument("--hr-csv"), pr.add_argument("--rms-csv")
    pr.add_argument("--athlete-folder", help="wearable-style athlete folder (zips) - predicts every session")
    pr.add_argument("--athlete")
    pr.add_argument("--profile", help="csv with athlete/person_id, age, sex, weight_kg, height_cm")
    pr.add_argument("--age", type=float), pr.add_argument("--sex"), pr.add_argument("--weight", type=float)
    pr.add_argument("--height", type=float), pr.add_argument("--hr-max", type=float)
    pr.add_argument("--out", default=str(config.OUTPUT_DIR))
    pr.add_argument("--plots", action="store_true")
    a = ap.parse_args()

    if a.cmd == "list-sports":
        print("registered sports:", ", ".join(REGISTRY))
    elif a.cmd == "train":
        REGISTRY[a.sport]().train(include_test=a.include_test)
    elif a.cmd == "evaluate":
        m = load_model(a.sport)
        out = Path(config.OUTPUT_DIR) / "_evaluation"
        out.mkdir(parents=True, exist_ok=True)
        print(json.dumps(m.evaluate_lab_folder(a.lab_dir, out / f"{Path(a.lab_dir).name}_vo2max.csv"), indent=2))
    elif a.cmd == "predict":
        m = load_model(a.sport)
        if a.athlete_folder:
            ath = io.read_wearable_athlete(a.athlete_folder)
            name = a.athlete or ath.name
            sessions = [s.df.assign(session_id=s.session_id) for s in ath.sessions]
        else:
            if not (a.input or (a.hr_csv and a.rms_csv)):
                sys.exit("Give --input file.csv   or   --hr-csv + --rms-csv   or   --athlete-folder")
            d = io.read_input(a.input, a.hr_csv, a.rms_csv)
            name = a.athlete or Path(a.input or a.hr_csv).stem
            sessions = [g.reset_index(drop=True) for _, g in d.groupby("session_id")]
        if not sessions:
            sys.exit("No usable HR+RMS sessions found.")
        summ, out_dir = m.predict_athlete(name, sessions, profile_from_args(a, name), a.hr_max, a.out, a.plots)
        print(json.dumps(summ, indent=2, default=str))
        print(f"\nSaved to: {out_dir}")


if __name__ == "__main__":
    main()
