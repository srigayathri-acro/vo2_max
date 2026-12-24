"""Create ONE paired training file (wearable HR + wearable RMS + lab VO2) for the 'hr_rms' model.

You wear the SAME sensor during the lab CPET test. Then:

    python tools/align_paired.py --cpet "Test.xlsx" --wearable session.csv \
        --cpet-start "2026-10-12T09:15:30+05:30" --athlete-id A001

--wearable : csv with columns timestamp, hr, rms (from tools/merge_hr_rms.py)
--cpet-start: wall-clock time when the CPET file's t=0 happened (note it when pressing start on the lab PC).
Output     : data/paired/<athlete-id>_<test-name>.csv   and a row appended to data/paired/profiles.csv
Check the alignment plot printed path: HR from wearable and lab HR must rise together (error > ~5 s ruins RMS learning).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from common import features
from common import io_cpet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpet", required=True); ap.add_argument("--wearable", required=True)
    ap.add_argument("--cpet-start", required=True); ap.add_argument("--athlete-id", required=True)
    a = ap.parse_args()

    df, prof, lab = io_cpet.load_cpet_file(a.cpet)
    _, vo2_rel = features.make_target(df["t"], df["vo2_abs"], prof["weight_kg"])
    start = pd.Timestamp(a.cpet_start)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    cp = pd.DataFrame({"timestamp": start + pd.to_timedelta(df["t"], unit="s"), "vo2_ml_kg_min": vo2_rel,
                       "hr_lab": df["hr"]}).dropna(subset=["vo2_ml_kg_min"]).sort_values("timestamp")

    w = pd.read_csv(a.wearable)
    w["timestamp"] = pd.to_datetime(w["timestamp"], utc=True, format="mixed")
    w = w.sort_values("timestamp")[["timestamp", "hr", "rms"]]
    m = pd.merge_asof(w, cp, on="timestamp", direction="nearest", tolerance=pd.Timedelta(seconds=3))
    m = m.dropna(subset=["vo2_ml_kg_min", "hr", "rms"])
    if len(m) < 100:
        raise SystemExit(f"only {len(m)} overlapping rows - check --cpet-start / time zone")
    corr = m[["hr", "hr_lab"]].corr().iloc[0, 1]
    print(f"{len(m)} aligned rows | corr(wearable HR, lab HR) = {corr:.3f}  (should be > 0.9)")
    m["athlete_id"] = a.athlete_id
    m["time_s"] = (m["timestamp"] - m["timestamp"].iloc[0]).dt.total_seconds()
    out = config.PAIRED_DIR / f"{a.athlete_id}_{Path(a.cpet).stem}.csv"
    m[["athlete_id", "time_s", "hr", "rms", "vo2_ml_kg_min"]].round(3).to_csv(out, index=False)

    pf = config.PAIRED_DIR / "profiles.csv"
    row = pd.DataFrame([{"athlete_id": a.athlete_id, "age": prof["age"], "sex": prof["sex"],
                         "height_cm": prof["height_cm"], "weight_kg": prof["weight_kg"]}])
    if pf.exists():
        old = pd.read_csv(pf)
        row = pd.concat([old[old["athlete_id"].astype(str) != a.athlete_id], row])
    row.to_csv(pf, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
