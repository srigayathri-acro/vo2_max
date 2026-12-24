"""Paste a path -> get VO2 (over time) and VO2max.

Run from inside the vo2_framework folder:
    python predict_cli.py                      # asks you for the path
    python predict_cli.py "path/to/data"       # or pass it directly
    python predict_cli.py "path" --sport generic --plots

The path can be ANY of:
  1. one athlete folder   (contains *Accelerometer-RMS*.zip + *Corrected-HR-Training*.zip)
  2. a folder of athlete folders (like data/sprint/wearable)
  3. a .zip of (1) or (2)   - the wearable dataset as a zip
  4. one .csv with columns timestamp, hr, rms   (names like heart_rate / accelerometer_rms also work)
  5. a lab CPET .xlsx/.xlsm file or folder of them -> scored against the measured VO2 / VO2max
"""
import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

import config
import sports  # noqa: F401  (registers the sports so the saved model can be loaded)
from core import io_utils as io
from core.registry import load_model

LABELS = config.DATA_DIR / "sprint" / "labels.csv"


def clean(p: str) -> Path:
    return Path(p.strip().strip('"').strip("'")).expanduser()


def is_athlete_dir(d: Path) -> bool:
    return d.is_dir() and any(d.glob("*Accelerometer-RMS*.zip"))


def find_athlete_dirs(root: Path):
    if is_athlete_dir(root):
        return [root]
    return sorted({p.parent for p in root.rglob("*Accelerometer-RMS*.zip")})


def lookup_profile(name, profile_csv):
    if not profile_csv or not Path(profile_csv).exists():
        return {}
    d = pd.read_csv(profile_csv)
    d.columns = [c.lower().strip() for c in d.columns]
    idc = next((c for c in ("person_id", "athlete", "name") if c in d.columns), None)
    if not idc:
        return {}
    r = d[d[idc].astype(str).str.strip().str.lower() == name.strip().lower()]
    if r.empty:
        return {}
    r = r.iloc[0]
    out = {"age": r.get("age"), "sex": r.get("sex"),
           "weight": r.get("weight_kg", r.get("weight")), "height": r.get("height_cm", r.get("height")),
           "true_vo2max": r.get("vo2max")}
    return {k: v for k, v in out.items() if pd.notna(v)}


def ask_profile(name, known, args):
    p = dict(known)
    for k in ("age", "sex", "weight", "height"):
        v = getattr(args, k)
        if v is not None:
            p[k] = v
    labels = {"age": "Age (years)", "sex": "Sex (M/F)", "weight": "Weight (kg)", "height": "Height (cm)"}
    for k, lab in labels.items():
        while k not in p or pd.isna(p[k]):
            v = input(f"  [{name}] {lab}: ").strip()
            if not v:
                continue
            try:
                p[k] = v.upper() if k == "sex" else float(v)
            except ValueError:
                print("   not a valid value, try again")
    return p


def show(summ, true_vo2max=None):
    print("\n" + "=" * 62)
    print(f" {summ['athlete']}")
    print("=" * 62)
    print(f" VO2max estimate : {summ['vo2max_est_ml_kg_min']} ml/kg/min   "
          f"(range {summ['vo2max_low']} - {summ['vo2max_high']})")
    if true_vo2max is not None:
        err = summ["vo2max_est_ml_kg_min"] - float(true_vo2max)
        print(f" Measured VO2max : {true_vo2max} ml/kg/min   (error {err:+.1f})")
    print(f" Peak VO2 (30 s) : {summ['peak_vo2_30s_ml_kg_min']} ml/kg/min")
    print(f" Mean VO2        : {summ['mean_vo2_ml_kg_min']} ml/kg/min")
    print(f" HRmax used      : {summ['hr_max_used']} bpm")
    print(f" Sessions / hours: {summ['n_sessions']} / {summ['hours_recorded']} h")
    print(f" Time share      : rest {summ['share_rest']:.0%}  moving {summ['share_moving']:.0%}  "
          f"sprint {summ['share_sprint']:.0%}  ({summ['sprint_minutes']} sprint min)")


def run_wearable_dirs(model, dirs, args):
    rows = []
    for d in dirs:
        ath = io.read_wearable_athlete(d)
        if not ath.sessions:
            print(f"\n[skip] {d.name}: no sessions with both HR and RMS found")
            continue
        prof = ask_profile(ath.name, lookup_profile(ath.name, args.profile), args)
        true = prof.pop("true_vo2max", None)
        sessions = [s.df.assign(session_id=s.session_id) for s in ath.sessions]
        summ, out_dir = model.predict_athlete(ath.name, sessions, prof, args.hr_max, args.out, args.plots)
        show(summ, true)
        print(f" Saved to        : {out_dir}")
        rows.append({**summ, "vo2max_true": true})
    return rows


def run_csv(model, path, args):
    d = io.read_input(str(path))
    name = args.athlete or path.stem
    prof = ask_profile(name, lookup_profile(name, args.profile), args)
    prof.pop("true_vo2max", None)
    sessions = [g.reset_index(drop=True) for _, g in d.groupby("session_id")]
    summ, out_dir = model.predict_athlete(name, sessions, prof, args.hr_max, args.out, args.plots)
    show(summ)
    print(f" Saved to        : {out_dir}")
    return [summ]


def run_lab(model, path, args):
    tmp = None
    folder = path
    if path.is_file():
        tmp = Path(tempfile.mkdtemp(prefix="cpet_"))
        shutil.copy(path, tmp / path.name)
        folder = tmp
    out = Path(args.out) / "_evaluation"
    out.mkdir(parents=True, exist_ok=True)
    csv = out / f"{path.stem}_vo2max.csv"
    res = model.evaluate_lab_folder(str(folder), csv)
    print("\nVO2 curve  (predicted from HR vs measured breath-by-breath VO2):")
    print(json.dumps(res["vo2_curve"], indent=2))
    print("\nVO2max  (estimated vs measured):")
    print(json.dumps(res["vo2max"], indent=2))
    print(f"\nPer-test VO2max table: {csv}")
    print(pd.read_csv(csv).to_string(index=False))
    print(f"Per-point VO2 curve   : {csv.with_name('curve_' + csv.name)}")
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", help="folder / zip / csv / CPET xlsx")
    ap.add_argument("--sport", default="sprint")
    ap.add_argument("--profile", default=str(LABELS), help="csv with person_id, age, sex, weight_kg, height_cm")
    ap.add_argument("--athlete"), ap.add_argument("--age", type=float), ap.add_argument("--sex")
    ap.add_argument("--weight", type=float), ap.add_argument("--height", type=float)
    ap.add_argument("--hr-max", type=float)
    ap.add_argument("--out", default=str(config.OUTPUT_DIR))
    ap.add_argument("--plots", action="store_true", help="also save a PNG per session")
    args = ap.parse_args()

    raw = args.path or input("Paste the path to your data (folder, .zip, .csv or CPET .xlsx): ")
    path = clean(raw)
    if not path.exists():
        sys.exit(f"Path not found: {path}")

    model = load_model(args.sport)
    tmp = None
    try:
        if path.suffix.lower() == ".zip":
            tmp = Path(tempfile.mkdtemp(prefix="wearable_"))
            with zipfile.ZipFile(path) as z:
                z.extractall(tmp)
            path = tmp
        if path.is_file() and path.suffix.lower() == ".csv":
            rows = run_csv(model, path, args)
        elif path.suffix.lower() in (".xlsx", ".xlsm") or (
                path.is_dir() and not find_athlete_dirs(path) and any(path.glob("*.xls*"))):
            run_lab(model, path, args)
            return
        else:
            dirs = find_athlete_dirs(path)
            if not dirs:
                sys.exit("Nothing usable found. Expected athlete folders containing *Accelerometer-RMS*.zip "
                         "and *Corrected-HR-Training*.zip, or a csv with timestamp,hr,rms.")
            rows = run_wearable_dirs(model, dirs, args)
        if len(rows) > 1:
            t = pd.DataFrame(rows)[["athlete", "vo2max_est_ml_kg_min", "vo2max_low", "vo2max_high",
                                    "peak_vo2_30s_ml_kg_min", "mean_vo2_ml_kg_min", "vo2max_true"]]
            f = Path(args.out) / "all_athletes_summary.csv"
            t.to_csv(f, index=False)
            print("\n\nALL ATHLETES\n" + t.to_string(index=False) + f"\n\nSaved: {f}")
        print("\nNote: VO2max error on unseen athletes is about +-6 ml/kg/min; "
              "read the range, not just the point estimate.")
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
