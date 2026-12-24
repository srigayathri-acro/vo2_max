"""Predict VO2max for a NEW athlete from wearable HR + accelerometer-RMS exports.

    python predict_cli.py "path/to/athlete_folder" --name "Jane Doe"
    python predict_cli.py "path/to/folder" --name "Jane" --session-type ramp_test
    python predict_cli.py "path/to/shared_folder" --name "Jane" --start "2026-05-07 12:55" --end "2026-05-07 13:15"

The folder holds the vendor export (zips/CSVs whose names contain 'Corrected-HR-Training' and 'Accelerometer-RMS').
Output: output/<name>/predictions.csv, features.csv, report.md, windows.png
--session-type free_training : weeks of ordinary training data (default)
--session-type ramp_test     : the sensor was worn during a treadmill ramp test to exhaustion
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from vo2.config import load_config
from vo2.features import athlete_features
from vo2.final import load_model, predict_with
from vo2.io_wearable import load_folder
from vo2.windows import build_windows


def _epoch(s: str, tz_h: float) -> float:
    return (pd.Timestamp(s) - pd.Timedelta(hours=tz_h) - pd.Timestamp("1970-01-01")).total_seconds()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--name", required=True)
    ap.add_argument("--session-type", default="free_training", choices=["free_training", "ramp_test"])
    ap.add_argument("--start", default=None, help="local clock time 'YYYY-MM-DD HH:MM' (crop a shared folder)")
    ap.add_argument("--end", default=None)
    ap.add_argument("--age", type=float); ap.add_argument("--weight", type=float); ap.add_argument("--height", type=float)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    model = load_model(cfg["_models_dir"] / "vo2max_model.json")
    hr, rms = load_folder(Path(a.folder))
    tz = float(cfg["cpet"]["timezone_offset_hours"])
    lo = _epoch(a.start, tz) if a.start else None
    hi = _epoch(a.end, tz) if a.end else None
    w = build_windows(hr, rms, cfg, lo, hi)
    if len(w) < 20:
        sys.exit(f"Only {len(w)} valid 60-s windows found - need at least 20.")
    f = athlete_features(w, cfg)
    f.update(age=a.age, weight_kg=a.weight, height_cm=a.height)
    try:
        res = predict_with(model, a.session_type, f)
    except TypeError:
        sys.exit("The selected model needs --age --weight --height.")
    out = cfg["_output_dir"] / a.name.replace(" ", "_")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(athlete=a.name, session_type=a.session_type, model=res["candidate"],
                       predicted_vo2max=round(res["prediction"], 1), interval80_low=round(res["interval_80"][0], 1),
                       interval80_high=round(res["interval_80"][1], 1), loao_mae=round(res["loao_mae"], 2))]).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame([f]).to_csv(out / "features.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(pd.to_datetime(w["t"], unit="s"), w["hr"], ".", ms=1.5, label="HR (60-s mean)")
    ax2 = ax.twinx(); ax2.plot(pd.to_datetime(w["t"], unit="s"), w["rms"], ".", ms=1.5, c="tab:orange"); ax2.set_ylabel("RMS")
    ax.set_ylabel("HR (bpm)"); fig.tight_layout(); fig.savefig(out / "windows.png", dpi=120); plt.close(fig)
    lines = [f"# VO2max prediction - {a.name}", "",
             f"* Session type: **{a.session_type}**, model: `{res['candidate']}`, windows used: {len(w)} ({len(w) * cfg['windowing']['step_s'] / 3600:.1f} h)",
             f"* **Predicted VO2max: {res['prediction']:.1f} mL/kg/min**",
             f"* Typical error of this model in leave-one-athlete-out testing: MAE {res['loao_mae']:.1f} mL/kg/min "
             f"(80 % of athletes within +-{(res['interval_80'][1] - res['interval_80'][0]) / 2:.1f}); range {res['interval_80'][0]:.1f}-{res['interval_80'][1]:.1f}.",
             "* This is NOT a +-2 guarantee; it is the honest error observed on 11 athletes."]
    if res["is_group_average"]:
        lines.append("* NOTE: for this session type the best model is the group average, so this number is not specific to the athlete.")
    for wv in res["warnings"]:
        lines.append(f"* WARNING: {wv}")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines)); print("\nSaved to", out)


if __name__ == "__main__":
    main()
