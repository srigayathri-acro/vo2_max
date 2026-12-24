"""Predict VO2 (second-by-second) and VO2max for one athlete.

  python scripts/predict_cli.py                       -> paste the folder with the athlete's zip files (HR + RMS)
  python scripts/predict_cli.py "D:/data/Ajay D" [--sex M --age 22 --height 178 --weight 70] [--vo2max 58]
Inputs used by the model: heart rate (+ age, sex, height, weight for VO2max). RMS is used ONLY to flag reliable segments.
Output: outputs/<Athlete Name>/  one CSV per session (+ reliable flag), _summary.csv, _profile.csv
"""
import argparse, re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src.cpet_loader import find_cpet_files, load_test
from src.model import Vo2Estimator
from src.vo2max_model import Vo2maxModel
from src.wearable import iter_sessions, to_segments, match_cpet, observed_hrmax


def athlete_name(folder: Path) -> str:
    for f in sorted(folder.glob("*.zip")) + sorted(folder.glob("*.csv")):
        m = re.match(r"^(.+?)_(Corrected|Accelerometer|HR-Quality|Readiness|Training)", f.name)
        if m:
            return m.group(1).replace("-", " ").strip()
    return folder.name


def ask(txt, cast=str):
    v = input(txt).strip()
    return cast(v) if v else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("folder", nargs="?")
    ap.add_argument("--sex"); ap.add_argument("--age", type=float); ap.add_argument("--height", type=float)
    ap.add_argument("--weight", type=float); ap.add_argument("--vo2max", type=float); ap.add_argument("--hrmax", type=float)
    a = ap.parse_args()
    folder = Path((a.folder or input("Paste the folder path containing the HR and RMS zip files: ")).strip().strip('"\'')).expanduser()
    if not folder.is_dir(): sys.exit(f"Folder not found: {folder}")
    if not list(folder.glob("*Corrected-HR-Training*.zip")): sys.exit("No '*Corrected-HR-Training-Sessions*.zip' in that folder.")
    name = athlete_name(folder); est = Vo2Estimator.load(C.MODEL_DIR / "vo2_models.joblib")

    prof = dict(sex=a.sex, age=a.age, height_cm=a.height, weight_kg=a.weight, vo2max=a.vo2max, hrmax=a.hrmax, vo2max_source="")
    hits = match_cpet(name, find_cpet_files(C.TRAIN_DIRS + [C.HOLDOUT_DIR]))
    if hits:                                                       # same athlete has a lab test -> use it
        infos = [load_test(h)["info"] for h in hits]
        for k, v in (("sex", infos[-1]["sex"]), ("age", infos[-1]["age"]), ("height_cm", infos[-1]["height_cm"]), ("weight_kg", infos[-1]["weight_kg"])):
            prof[k] = prof[k] if prof[k] is not None else v
        if prof["vo2max"] is None:
            prof["vo2max"] = max(i["vo2max"] for i in infos); prof["vo2max_source"] = "lab CPET (measured)"
        if prof["hrmax"] is None: prof["hrmax"] = max(i["hrmax"] for i in infos)
    obs = observed_hrmax(folder)
    if prof["hrmax"] is None: prof["hrmax"] = obs
    if prof["vo2max"] is None:                                     # model estimate from age/sex/height/weight
        for k, q, cast in (("sex", "Sex (M/F): ", str), ("age", "Age (years): ", float), ("height_cm", "Height (cm): ", float), ("weight_kg", "Weight (kg): ", float)):
            while prof[k] is None: prof[k] = ask(q, cast)
        vm = Vo2maxModel.load(C.MODEL_DIR / "vo2max_model.joblib")
        prof["vo2max"] = vm.predict(prof["sex"], prof["age"], prof["height_cm"], prof["weight_kg"], prof["hrmax"])
        prof["vo2max_source"] = f"model estimate (typical error +-{vm.loo_mae:.1f} ml/kg/min; pass --vo2max <lab value> to improve)"
    elif not prof["vo2max_source"]:
        prof["vo2max_source"] = "user-provided"
    print(f"Athlete: {name}\nHRmax={prof['hrmax']:.0f} bpm | VO2max={prof['vo2max']:.1f} ml/kg/min [{prof['vo2max_source']}]")

    rms = {n: d.rename(columns={"value": "rms"})[["timestamp", "rms"]].sort_values("timestamp") for n, d in iter_sessions(folder, "Accelerometer-RMS")}
    out = C.OUT_DIR / name; out.mkdir(parents=True, exist_ok=True); summary = []
    for sname, df in iter_sessions(folder):
        parts = []
        for t0, hr in to_segments(df):
            if len(hr) < 120: continue
            vo2 = est.estimate(hr, prof["hrmax"], prof["vo2max"])
            parts.append(pd.DataFrame({"time": t0 + pd.to_timedelta(np.arange(len(hr)), unit="s"), "hr_bpm": hr, "vo2_ml_kg_min": vo2,
                                       "pct_vo2max": 100 * vo2 / prof["vo2max"], "pct_hrmax": 100 * hr / prof["hrmax"]}))
        if not parts: continue
        r = pd.concat(parts, ignore_index=True)
        if sname in rms:
            r = pd.merge_asof(r.sort_values("time"), rms[sname], left_on="time", right_on="timestamp", direction="nearest",
                              tolerance=pd.Timedelta("3s")).drop(columns="timestamp")
        else:
            r["rms"] = np.nan
        jump = (r["hr_bpm"] - r["hr_bpm"].shift(3)).abs().fillna(0) > 25        # RMS-gated reliability flag
        r["reliable"] = (r["hr_bpm"].between(40, 215) & ~jump & r["rms"].notna()).astype(int)
        r.to_csv(out / f"{sname}.csv", index=False, float_format="%.2f")
        g = r[r.reliable == 1]
        summary.append(dict(session=sname, start=r["time"].iloc[0], minutes=len(r) / 60, reliable_minutes=len(g) / 60,
                            mean_hr=g.hr_bpm.mean() if len(g) else np.nan, mean_vo2=g.vo2_ml_kg_min.mean() if len(g) else np.nan,
                            peak_vo2=g.vo2_ml_kg_min.quantile(.99) if len(g) else np.nan, mean_pct_vo2max=g.pct_vo2max.mean() if len(g) else np.nan))
    pd.DataFrame(summary).to_csv(out / "_summary.csv", index=False, float_format="%.2f")
    pd.DataFrame([prof]).to_csv(out / "_profile.csv", index=False)
    print(f"Done: {len(summary)} sessions -> {out}")


if __name__ == "__main__":
    main()
