import argparse
import json
import sys
from pathlib import Path

import pandas as pd

import config
import sports  # noqa: F401  (registers all sports)
from core import io_utils as io
from core.registry import REGISTRY, load_model
from core import widerange as wide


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


def wide_profile(a, name, lookup=None):
    """age/sex/weight/height from CLI args, falling back to a profile csv (labels.csv style).
    `lookup` = name to search in the profile csv (defaults to the athlete name; the wearable folder name is tried too)."""
    names = [n for n in (lookup, name) if n]
    p = None
    for n in names:
        try:
            p = profile_from_args(a, n)
            name = n
            break
        except SystemExit:
            continue
    if p is None:
        p = profile_from_args(a, name)          # prints the helpful error and exits
    vo2max_label = None
    if a.profile:
        d = pd.read_csv(a.profile)
        d.columns = [c.lower().strip() for c in d.columns]
        idc = next((c for c in ("athlete", "person_id", "name") if c in d.columns), None)
        if idc and "vo2max" in d.columns:
            row = d[d[idc].astype(str).str.strip().str.lower() == name.strip().lower()]
            if len(row) and pd.notna(row.iloc[0]["vo2max"]):
                vo2max_label = float(row.iloc[0]["vo2max"])
    return p, vo2max_label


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
    wt = sub.add_parser("wide-train", help="train the WIDE-RANGE model (HR + age/sex/height/weight -> VO2, VO2max)")
    wt.add_argument("--public-dir", default=None, help="folder with the PhysioNet treadmill csv files (see tools/fetch_public_data.py)")
    wt.add_argument("--public-sex1-is", choices=["male", "female"], default=None, help="meaning of numeric sex code 1 in the public file")
    wt.add_argument("--trees", type=int, default=300)
    wt.add_argument("--cv-trees", type=int, default=120, help="trees used inside cross-validation (lower = faster smoke test)")
    wt.add_argument("--own-weight", type=float, default=None, help="sample weight of YOUR lab tests vs public tests (default 3 when public data is used)")
    wt.add_argument("--extra-lab-dir", action="append", default=[], help="additional folder(s) of CPET xlsx files")
    wt.add_argument("--no-final-refit", action="store_true", help="ship the model fitted on development persons only")
    we = sub.add_parser("wide-evaluate", help="score the wide model on NEW labelled lab files")
    we.add_argument("--lab-dir", required=True)
    wp = sub.add_parser("wide-predict", help="HR (+profile) -> VO2 csv + VO2max, saved in output/<athlete>/")
    wp.add_argument("--input", help="csv with timestamp,hr  (timestamp = datetime or seconds; optional session_id)")
    wp.add_argument("--athlete-folder", help="wearable-style athlete folder (uses the Corrected-HR-Training zips)")
    wp.add_argument("--athlete")
    wp.add_argument("--profile", help="csv with athlete/person_id, age, sex, weight_kg, height_cm [, vo2max]")
    wp.add_argument("--age", type=float), wp.add_argument("--sex"), wp.add_argument("--weight", type=float)
    wp.add_argument("--height", type=float), wp.add_argument("--hr-max", type=float, help="measured HRmax (else 208-0.7*age)")
    wp.add_argument("--rest-hr", type=float, help="override the automatically detected session resting HR")
    wp.add_argument("--vo2max", type=float, help="KNOWN measured VO2max -> switches to the anchored (more accurate) VO2 curve")
    wp.add_argument("--use-profile-vo2max", action="store_true", help="use the vo2max column of --profile as the known VO2max")
    wp.add_argument("--out", default=str(config.OUTPUT_DIR))
    wp.add_argument("--plots", action="store_true")
    a = ap.parse_args()

    if a.cmd == "list-sports":
        print("registered sports:", ", ".join(REGISTRY))
    elif a.cmd == "train":
        REGISTRY[a.sport]().train(include_test=a.include_test)
    elif a.cmd == "wide-train":
        wide.train(public_dir=a.public_dir, sex1_is=a.public_sex1_is, n_trees=a.trees, cv_trees=a.cv_trees, own_weight=a.own_weight,
                   final_refit=not a.no_final_refit, extra_dirs=a.extra_lab_dir)
    elif a.cmd == "wide-evaluate":
        m = wide.load_wide_model()
        tests = io.read_cpet_folder(a.lab_dir)
        res, F, T = m.evaluate_lab_tests(tests)
        out = Path(config.OUTPUT_DIR) / "_evaluation"
        out.mkdir(parents=True, exist_ok=True)
        T.to_csv(out / f"{Path(a.lab_dir).name}_wide_vo2max.csv", index=False)
        F[["grp", "file", "t", "y", "pred"]].to_csv(out / f"{Path(a.lab_dir).name}_wide_curve.csv", index=False)
        print(json.dumps(res, indent=2, default=float))
    elif a.cmd == "wide-predict":
        m = wide.load_wide_model()
        if a.athlete_folder:
            ath = io.read_wearable_athlete(a.athlete_folder)
            name = a.athlete or ath.name
            sessions = [s.df[["timestamp", "hr"]].reset_index(drop=True) for s in ath.sessions]
        elif a.input:
            sessions = wide.read_hr_csv(a.input)
            name = a.athlete or Path(a.input).stem
        else:
            sys.exit("Give --input file.csv  or  --athlete-folder")
        if not sessions:
            sys.exit("No usable HR sessions found.")
        prof, label = wide_profile(a, name, lookup=Path(a.athlete_folder).name if a.athlete_folder else None)
        known = a.vo2max if a.vo2max else (label if a.use_profile_vo2max else None)
        summ, out_dir = m.predict_athlete(name, sessions, prof, out_root=a.out, plots=a.plots,
                                          hr_max=a.hr_max, rest_hr=a.rest_hr, vo2max_known=known)
        print(json.dumps(summ, indent=2, default=str))
        print(f"\nSaved to: {out_dir}")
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
