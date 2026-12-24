"""Step 1: decode every hex file with the tempo decoder -> per-session RR beats + 1 Hz HR/RMS (cached parquet-free pickles)."""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tempo-main" / "algorithms"))
from decode_hex import decode_hex, start_time_from_filename  # noqa: E402

HEX = ROOT / "tempo-main" / "hex files"
OUT = Path(__file__).resolve().parents[1] / "cache"
rows = []
for folder in sorted(p for p in HEX.iterdir() if p.is_dir() and p.name != "output"):
    athlete = folder.name.replace("Josep K", "Joseph K J")
    sessions = []
    for f in sorted(folder.glob("*.txt")):
        for k, s in enumerate(decode_hex(f.read_bytes(), start_time_from_filename(f)), 1):
            rr = s[s.data_item == "rrt"].dropna(subset=["value"])
            hr = s[s.data_item == "hr"].dropna(subset=["value"]).set_index("timestamp").value
            rms = s[s.data_item == "rms"].dropna(subset=["value"]).set_index("timestamp").value
            if len(rr) < 300:
                continue
            t0 = s.timestamp.min()
            beats = pd.DataFrame({"t": (rr.timestamp - t0).dt.total_seconds().values, "rr": rr.value.values})
            g = pd.DataFrame({"hr": hr.resample("1s").mean(), "rms": rms.resample("1s").mean()})
            g.index = (g.index - t0).total_seconds()
            sessions.append(dict(file=f.name, session=k, start=t0, beats=beats, grid=g))
            rows.append(dict(athlete=athlete, file=f.name, session=k, start=t0, minutes=round((s.timestamp.max() - t0).total_seconds() / 60, 1),
                             n_rr=len(rr), mean_hr=round(60000 / rr.value.mean(), 1), max_hr=round(hr.quantile(.995), 1),
                             median_rms=round(rms.median(), 1)))
    pickle.dump(sessions, open(OUT / f"{athlete}.pkl", "wb"))
T = pd.DataFrame(rows); T.to_csv(OUT.parent / "output" / "decoded_sessions.csv", index=False)
print(T.to_string()); print(T.groupby("athlete").agg(sessions=("file", "size"), hours=("minutes", lambda m: round(m.sum() / 60, 1))))
