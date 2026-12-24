"""Live / replay VO2 stream.

  # live: pipe 'bpm' lines (one per second) from your sensor bridge
  python scripts/realtime.py --hrmax 195 --vo2max 55 --source stdin
  # replay a recorded session at 20x speed
  python scripts/realtime.py --hrmax 195 --vo2max 55 --source csv --file path/to/session.csv --speed 20
Optional R-R (ms) as second column in stdin lines: "72,812 805 798" enables the respiration-based model.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src.model import Vo2Estimator
from src.realtime import RealtimeVO2
from src.wearable import to_segments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hrmax", type=float, required=True); ap.add_argument("--vo2max", type=float, required=True)
    ap.add_argument("--source", choices=["stdin", "csv"], default="stdin"); ap.add_argument("--file")
    ap.add_argument("--speed", type=float, default=1.0, help="csv replay speed-up (1 = real time)")
    a = ap.parse_args()
    rt = RealtimeVO2(Vo2Estimator.load(C.MODEL_DIR / "vo2_models.joblib"), a.hrmax, a.vo2max)
    print("sec,hr,pct_hrmax,pct_vo2max,vo2_ml_kg_min,model")

    def emit(i, o):
        print(f"{i},{o['hr']:.0f},{o['pct_hrmax']:.1f},{o['pct_vo2max']:.1f},{o['vo2']:.1f},{o['model']}", flush=True)

    if a.source == "csv":
        df = pd.read_csv(a.file); df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        for _, hr in to_segments(df):
            rt.reset()
            for i, v in enumerate(hr):
                emit(i, rt.update(v)); time.sleep(1.0 / a.speed)
    else:
        for i, line in enumerate(sys.stdin):
            parts = line.strip().split(",")
            if not parts[0]:
                continue
            rr = [float(x) for x in parts[1].split()] if len(parts) > 1 else None
            emit(i, rt.update(float(parts[0]), rr))


if __name__ == "__main__":
    main()
