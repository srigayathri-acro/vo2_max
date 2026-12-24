"""v14 step 1: per athlete, merge all wearable sources -> 60-s windows (cached, with timestamps) + label + CPET date.
Writes cache/<athlete>.pkl and output/labels.csv"""
from __future__ import annotations
import logging, pickle, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
from vo2.config import load_config
from vo2.dataset import select_sessions
from vo2.io_cpet import find_cpet_file, read_cpet
from vo2.io_wearable import load_folder
from vo2.windows import build_windows

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / "build.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)])
cfg = load_config()
R = cfg["_roots"]
labs = []
for a in cfg["pool"]:
    name = a["name"]; logging.info("== %s", name)
    if "cpet" in a:
        L = read_cpet(find_cpet_file(R[a["cpet"][0]], a["cpet"][1]), cfg)
        lab = dict(vo2max=L["vo2max"], age=L["age"], sex=L["sex"], weight_kg=L["weight_kg"], height_cm=L["height_cm"],
                   cpet_epoch=L["test_start_epoch"], cpet_date=L["test_date"], rer_peak=L["rer_peak"], cpet_file=L["file"], label="cpet")
    else:
        lab = dict(**a["table"], cpet_epoch=np.nan, cpet_date="", rer_peak=np.nan, cpet_file="", label="labels.csv")
    labs.append(dict(athlete=name, type=a["type"], **lab))
    cp = cfg["_cache_dir"] / f"{name.replace(' ', '_')}.pkl"
    if cp.exists():
        continue
    hrs, rmss = [], []
    for root, fol in a["wear"]:
        h, r = load_folder(R[root] / fol)
        hrs.append(h.assign(session_id=root + ":" + h.session_id.astype(str))); rmss.append(r.assign(session_id=root + ":" + r.session_id.astype(str)))
    hr = pd.concat(hrs).drop_duplicates(["t"]).sort_values(["session_id", "t"])
    rms = pd.concat(rmss).drop_duplicates(["t"]).sort_values(["session_id", "t"])
    if a.get("shared_folder"):
        pad = cfg["shared_session"]["pad_s"]
        hr, rms, _ = select_sessions(hr, rms, L["test_start_epoch"] - pad, L["test_start_epoch"] + L["test_duration_s"] + pad)
    w = build_windows(hr, rms, cfg)
    logging.info("   %d windows (%.1f h), %s .. %s", len(w), len(w) * 10 / 3600,
                 pd.Timestamp(w.t.min(), unit="s").date(), pd.Timestamp(w.t.max(), unit="s").date())
    cp.write_bytes(pickle.dumps(w[["t", "hr", "rms"]].reset_index(drop=True)))
pd.DataFrame(labs).to_csv(ROOT / "output" / "labels.csv", index=False)
print(pd.DataFrame(labs)[["athlete", "type", "vo2max", "cpet_date", "rer_peak", "label"]].to_string(index=False))
