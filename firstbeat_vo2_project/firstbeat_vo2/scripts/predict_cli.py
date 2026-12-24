"""Interactive VO2 prediction.

  python scripts/predict_cli.py
  -> paste the folder that contains the athlete's zip files (HR + accelerometer RMS)
  -> results are written to  outputs/<Athlete Name>/

Also accepts the path as an argument:  python scripts/predict_cli.py "D:/data/Ajay D"
Optional:  --hrmax 195 --vo2max 55  (otherwise taken from a matching lab CPET / the data itself)
"""
import argparse, io, re, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src.model import Vo2Estimator
from src.wearable import iter_sessions, to_segments, build_profile


def athlete_name(folder: Path) -> str:
    """'Ajay-D_Corrected-HR-Training-Sessions_....zip' -> 'Ajay D'; falls back to the folder name."""
    for f in sorted(folder.glob("*.zip")) + sorted(folder.glob("*.csv")):
        m = re.match(r"^(.+?)_(Corrected|Accelerometer|HR-Quality|Readiness|Training)", f.name)
        if m:
            return m.group(1).replace("-", " ").strip()
    return folder.name


def load_rms(folder: Path) -> dict:
    """session stem -> DataFrame[timestamp, rms] from the Accelerometer-RMS zip (optional)."""
    out = {}
    for name, df in iter_sessions(folder, "Accelerometer-RMS"):
        out[name] = df.rename(columns={"value": "rms"})[["timestamp", "rms"]]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("folder", nargs="?")
    ap.add_argument("--hrmax", type=float); ap.add_argument("--vo2max", type=float)
    ap.add_argument("--variant", default=C.DEFAULT_VARIANT)
    a = ap.parse_args()
    raw = a.folder or input("Paste the folder path containing the HR and RMS zip files: ")
    folder = Path(raw.strip().strip('"').strip("'")).expanduser()
    if not folder.is_dir():
        sys.exit(f"Folder not found: {folder}")
    if not list(folder.glob("*Corrected-HR-Training*.zip")):
        sys.exit("No '*Corrected-HR-Training-Sessions*.zip' file found in that folder.")

    name = athlete_name(folder)
    ov = {}
    if a.hrmax: ov["hrmax"] = a.hrmax
    if a.vo2max: ov["vo2max"] = a.vo2max
    est = Vo2Estimator.load(C.MODEL_DIR / "vo2_models.joblib")
    try:
        pr = build_profile(folder, ov or None, name=name)
    except TypeError:                      # older src/wearable.py without the `name` argument
        pr = build_profile(folder, ov or None)
    print(f"Athlete: {name}\nHRmax={pr['hrmax']:.0f}  VO2max={pr['vo2max']:.1f}  [{pr['source'][:60]}]")
    if pr["source"] == "estimated":
        print("  (VO2max is a rough estimate - pass --vo2max <lab value> for better accuracy)")

    rms = load_rms(folder)
    out = C.OUT_DIR / name; out.mkdir(parents=True, exist_ok=True)
    summary = []
    for sname, df in iter_sessions(folder):
        parts = []
        for t0, hr in to_segments(df):
            if len(hr) < 120:
                continue
            vo2 = est.estimate(hr, pr["hrmax"], pr["vo2max"], a.variant)
            parts.append(pd.DataFrame({"time": t0 + pd.to_timedelta(np.arange(len(hr)), unit="s"),
                                       "hr_bpm": hr, "vo2_ml_kg_min": vo2,
                                       "pct_vo2max": 100 * vo2 / pr["vo2max"], "pct_hrmax": 100 * hr / pr["hrmax"]}))
        if not parts:
            continue
        r = pd.concat(parts)
        if sname in rms:                                   # attach accelerometer RMS (nearest sample within 3 s)
            r = pd.merge_asof(r.sort_values("time"), rms[sname].sort_values("timestamp"),
                              left_on="time", right_on="timestamp", direction="nearest",
                              tolerance=pd.Timedelta("3s")).drop(columns="timestamp")
        r.to_csv(out / f"{sname}.csv", index=False, float_format="%.2f")
        summary.append(dict(session=sname, start=r["time"].iloc[0], minutes=len(r) / 60, mean_hr=r.hr_bpm.mean(),
                            mean_vo2=r.vo2_ml_kg_min.mean(), peak_vo2=r.vo2_ml_kg_min.quantile(.99),
                            mean_pct_vo2max=r.pct_vo2max.mean(), minutes_ge70pct=(r.pct_vo2max >= 70).sum() / 60))
    pd.DataFrame(summary).to_csv(out / "_summary.csv", index=False, float_format="%.2f")
    pd.DataFrame([pr]).to_csv(out / "_profile.csv", index=False)
    print(f"Done: {len(summary)} sessions -> {out}")


if __name__ == "__main__":
    main()
