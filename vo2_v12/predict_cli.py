"""Predict VO2max for a NEW athlete from wearable HR+RMS.

  python predict_cli.py "path/to/athlete_folder" --name "Jane" --weight 62 --height 170 --session-type free_training
  python predict_cli.py "path/to/shared_folder" --name "Jane" --weight 62 --height 170 --session-type ramp_test \
         --start "2026-05-07 12:23" --end "2026-05-07 12:40"          # only the sessions overlapping this clock time are used
The folder must contain the zips: Corrected-HR-Training-Sessions*, Accelerometer-RMS* (as exported by the wearable platform).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import numpy as np
import pandas as pd
from vo2.config import ROOT, load_config
from vo2.dataset import select_sessions
from vo2.features import athlete_features
from vo2.final import load_model
from vo2.io_wearable import load_folder
from vo2.windows import build_windows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder"); ap.add_argument("--name", required=True)
    ap.add_argument("--session-type", choices=["free_training", "ramp_test"], required=True)
    ap.add_argument("--weight", type=float); ap.add_argument("--height", type=float)
    ap.add_argument("--age", type=float); ap.add_argument("--sex", choices=["M", "F"])
    ap.add_argument("--start"); ap.add_argument("--end"); ap.add_argument("--model", default=str(ROOT / "models" / "vo2max_model.pkl"))
    a = ap.parse_args()
    cfg = load_config()
    model, meta = load_model(Path(a.model))
    hr, rms = load_folder(Path(a.folder))
    if a.start and a.end:
        lo, hi = [(pd.Timestamp(x, tz="Asia/Kolkata") - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds() for x in (a.start, a.end)]
        hr, rms, kept = select_sessions(hr, rms, lo, hi)
        if not kept: sys.exit("No wearable session overlaps --start/--end.")
    w = build_windows(hr, rms, cfg)
    if len(w) < 20: sys.exit(f"Only {len(w)} valid windows - not enough data.")
    f = athlete_features(w, cfg)
    row = dict(f, ramp=float(a.session_type == "ramp_test"), age=a.age or np.nan, sex_f=float(a.sex == "F") if a.sex else np.nan,
               weight_kg=a.weight or np.nan, height_cm=a.height or np.nan)
    row["bmi"] = row["weight_kg"] / (row["height_cm"] / 100) ** 2 if a.weight and a.height else np.nan
    need = [x for x in meta["feats"] if not np.isfinite(row.get(x, np.nan))]
    if need: sys.exit(f"Missing inputs for this model: {need}  (pass --weight/--height/--age/--sex as needed).")
    p = float(model.predict(pd.DataFrame([row]))[0]); hw = meta["interval_halfwidth"]
    hours = len(w) * cfg["windowing"]["step_s"] / 3600
    warn = []
    tab = pd.read_csv(ROOT / "output" / "athlete_table.csv") if (ROOT / "output" / "athlete_table.csv").exists() else None
    if tab is not None:
        for k in meta["feats"]:
            g = tab[tab["session_type"] == a.session_type][k]
            if len(g) and not (g.min() - 0.1 * (g.max() - g.min()) <= row[k] <= g.max() + 0.1 * (g.max() - g.min())):
                warn.append(f"{k}={row[k]:.3g} is outside the range seen in training for {a.session_type} ({g.min():.3g}-{g.max():.3g}): extrapolation, trust less.")
    if a.session_type == "free_training" and hours < 20: warn.append(f"only {hours:.1f} h of data (training athletes had 34-98 h): slope may be unreliable.")
    out = dict(athlete=a.name, vo2max_pred=round(p, 1), range_80pct=[round(p - hw, 1), round(p + hw, 1)], features={k: round(float(row[k]), 4) for k in meta["feats"]},
               model=meta["name"], equation=meta["equation"], hours_used=round(hours, 2), warnings=warn)
    d = ROOT / "output" / a.name.replace(" ", "_"); d.mkdir(parents=True, exist_ok=True)
    (d / "prediction.json").write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
