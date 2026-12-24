"""Turn your wearable exports (HR zip/csv + Accelerometer-RMS zip/csv, columns timestamp,value[,session_id])
into ONE csv with the model's input format:  timestamp, hr, rms

    python tools/merge_hr_rms.py --hr "Ajay-D_Corrected-HR-Training-Sessions.zip" \
                                 --rms "Ajay-D_Accelerometer-RMS.zip" --out ajay_sessions.csv
Each session becomes its own athlete_id-suffixed block only if you pass --athlete-id (one id for all rows).
"""
import argparse
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd


def read_any(path):
    path = Path(path)
    frames = []
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            for n in sorted(x for x in z.namelist() if x.lower().endswith(".csv")):
                d = pd.read_csv(io.BytesIO(z.read(n)))
                if len(d):
                    d["session_id"] = d["session_id"] if "session_id" in d.columns else Path(n).stem
                    frames.append(d)
    else:
        d = pd.read_csv(path)
        d["session_id"] = d["session_id"] if "session_id" in d.columns else path.stem
        frames.append(d)
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hr", required=True); ap.add_argument("--rms", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--athlete-id", default=None)
    ap.add_argument("--tolerance-s", type=float, default=1.5, help="max time gap when matching an RMS epoch to an HR epoch")
    a = ap.parse_args()
    rms_by = {d["session_id"].iloc[0]: d for d in read_any(a.rms)}
    out = []
    for h in read_any(a.hr):
        sid = h["session_id"].iloc[0]
        h = h[["timestamp", "value"]].rename(columns={"value": "hr"})
        h["timestamp"] = pd.to_datetime(h["timestamp"], utc=True, format="mixed")
        h = h.sort_values("timestamp")
        if sid in rms_by:
            r = rms_by[sid][["timestamp", "value"]].rename(columns={"value": "rms"})
            r["timestamp"] = pd.to_datetime(r["timestamp"], utc=True, format="mixed")
            m = pd.merge_asof(h, r.sort_values("timestamp"), on="timestamp", direction="nearest",
                              tolerance=pd.Timedelta(seconds=a.tolerance_s))
        else:
            print(f"[warn] no RMS for session {sid}", file=sys.stderr)
            m = h.assign(rms=float("nan"))
        m.insert(0, "athlete_id", a.athlete_id or "unknown")
        m["session_id"] = sid
        out.append(m)
    R = pd.concat(out, ignore_index=True)
    R.to_csv(a.out, index=False)
    print(f"{len(R)} rows, {R['session_id'].nunique()} sessions -> {a.out}  (RMS missing in {R['rms'].isna().mean():.1%})")


if __name__ == "__main__":
    main()
