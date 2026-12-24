"""v15-HR step 1: inputs the user can supply at prediction time (resting HR, maximum HR) + HR-dynamics features.
  hr_max_cpet  : measured peak HR in the CPET (highest 15-s mean of the breath-by-breath HR column)   -> 'max HR' input
  hr_max_wear  : 99.5th percentile of the wearable 60-s windows (fallback when no CPET)
  hr_rest_wear : lowest 5-min mean HR in all wearable data                                           -> 'resting/min HR' input
  rel_hr_300   : HR at movement 300 as a fraction of the athlete's own reserve  (hr300 - rest)/(max - rest)
  slope_norm   : slope / (max - rest)    (HR rise per RMS, in fractions of HR reserve)
  hrr60        : median HR drop in the minute after a hard effort (RMS >= 300 -> <= 120)
  hrr60_norm   : hrr60 / (max - rest)
  onset_rate   : median HR rise in the minute after going from easy (<=120) to hard (>=300) movement
Writes output/features_hr.csv"""
from __future__ import annotations
import pickle, sys, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from vo2.config import load_config
from vo2.io_cpet import _secs, find_cpet_file
from vo2.featlib import table

cfg = load_config(); R = cfg["_roots"]


def cpet_peak_hr(path: Path) -> float:
    wb = load_workbook(path, read_only=True, data_only=True)
    rows = [list(r) for r in wb["Data"].iter_rows(values_only=True)]; wb.close()
    hdr = next(i for i, r in enumerate(rows[:12]) if "t" in [str(x).strip().lower() for x in r if x is not None] and
               "hr" in [str(x).strip().lower() for x in r if x is not None])
    low = [str(x).strip().lower() if x is not None else "" for x in rows[hdr]]
    it, ih = low.index("t"), low.index("hr")
    t, h = [], []
    for r in rows[hdr + 1:]:
        if ih < len(r) and isinstance(r[ih], (int, float)) and 40 < r[ih] < 240:
            s = _secs(r[it])
            if np.isfinite(s): t.append(s); h.append(float(r[ih]))
    t, h = np.array(t), np.array(h); o = np.argsort(t); t, h = t[o], h[o]
    g = np.arange(t.min(), t.max() + 1); hh = np.interp(g, t, h)
    return float(np.convolve(hh, np.ones(15) / 15, mode="valid").max())


def dynamics(w: pd.DataFrame) -> dict:
    t, H, Rm = w.t.to_numpy(), w.hr.to_numpy(float), w.rms.to_numpy(float)
    rec, ons = [], []
    for i in range(len(t) - 6):
        if t[i + 6] - t[i] != 60: continue                          # 60 s later, same continuous session
        if Rm[i] >= 300 and Rm[i + 6] <= 120: rec.append(H[i] - H[i + 6])
        if Rm[i] <= 120 and Rm[i + 6] >= 300: ons.append(H[i + 6] - H[i])
    return dict(hrr60=np.median(rec) if len(rec) >= 5 else np.nan, n_recov=len(rec),
                onset_rate=np.median(ons) if len(ons) >= 5 else np.nan)


T = table(120)
LAB = pd.read_csv(ROOT / "output" / "labels.csv").set_index("athlete")
rows = []
pool = {a["name"]: a for a in cfg["pool"]}
for _, r in T.iterrows():
    a = pool[r.athlete]
    hm_c = cpet_peak_hr(find_cpet_file(R[a["cpet"][0]], a["cpet"][1])) if "cpet" in a else np.nan
    wall = pickle.loads((cfg["_cache_dir"] / f"{r.athlete.replace(' ', '_')}.pkl").read_bytes()).sort_values("t").drop_duplicates("t").reset_index(drop=True)
    # resting/min HR: lowest 5-min mean (30 consecutive 10-s-step windows) in ALL wearable data
    hr_s = pd.Series(wall.hr.to_numpy(), index=pd.to_datetime(wall.t, unit="s")).rolling("300s", min_periods=25).mean()
    rest = float(np.nanpercentile(hr_s, 1)) if hr_s.notna().sum() else np.nan
    # dynamics on the +-120 d data
    k = (wall.t >= r.get("cpet_epoch", np.nan) - 120 * 86400) & (wall.t <= r.get("cpet_epoch", np.nan) + 120 * 86400) \
        if "cpet_epoch" in r and np.isfinite(r.get("cpet_epoch", np.nan)) else np.ones(len(wall), bool)
    d = dynamics(wall[k] if k.sum() > 1000 else wall)
    rows.append(dict(athlete=r.athlete, hr_max_cpet=hm_c, hr_rest_wear=rest, **d))
F = T.merge(pd.DataFrame(rows), on="athlete")
F["hr_max_in"] = F.hr_max_cpet.fillna(F.hr_max)                 # the max-HR input (CPET measured; wearable if no CPET)
F["hr_rest_in"] = F.hr_rest_wear
F["reserve_in"] = F.hr_max_in - F.hr_rest_in
F["uth_in"] = 15.3 * F.hr_max_in / F.hr_rest_in
F["rel_hr_300"] = (F.hr_at_300 - F.hr_rest_in) / F.reserve_in
F["slope_norm"] = F.slope / F.reserve_in
F["hrr60_norm"] = F.hrr60 / F.reserve_in
F.to_csv(ROOT / "output" / "features_hr.csv", index=False)
pd.set_option("display.width", 250)
print(F[["athlete", "label", "vo2max", "hr_max_cpet", "hr_max", "hr_rest_in", "slope", "rel_hr_300", "slope_norm", "hrr60", "onset_rate", "n_recov"]].round(3).to_string(index=False))
print(F[["vo2max", "slope", "bmi", "hr_max_in", "hr_rest_in", "uth_in", "rel_hr_300", "slope_norm", "hrr60", "hrr60_norm", "onset_rate"]][F.label == "cpet"].corr()["vo2max"].round(2))
