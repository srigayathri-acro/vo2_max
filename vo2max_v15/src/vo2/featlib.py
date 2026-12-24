"""Feature extraction (from v14): 60-s windows -> HR/RMS features, with wearable data restricted around the CPET date."""
from __future__ import annotations
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from .config import load_config
ROOT = Path(__file__).resolve().parents[2]
cfg = load_config()
labels = pd.read_csv(ROOT / "output" / "labels.csv")

# ---------------- features ----------------
def feats(w: pd.DataFrame) -> dict:
    H, R = w.hr.to_numpy(float), w.rms.to_numpy(float)
    m = (R > 50) & (R < 700)
    d = dict(hours=len(w) * 10 / 3600, n_fit=int(m.sum()))
    if m.sum() < 30:
        return d
    s, a = np.polyfit(R[m], H[m], 1)
    hub = HuberRegressor().fit(R[m, None] / 100, H[m])
    bins = np.arange(50, 701, 50); mid, med = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        k = (R >= lo) & (R < hi)
        if k.sum() >= 10: mid.append((lo + hi) / 2); med.append(np.median(H[k]))
    sb = np.polyfit(mid, med, 1)[0] if len(mid) >= 3 else np.nan
    hr_rest, hr_max = np.percentile(H, 2), np.percentile(H, 99.5)
    hrr = (H - hr_rest) / max(hr_max - hr_rest, 1)
    band = (hrr >= .5) & (hrr < .8) & (R > 20)
    d.update(slope=s, a=a, slope_huber=hub.coef_[0] / 100, slope_binned=sb,
             hr_at_100=a + 100 * s, hr_at_300=a + 300 * s,
             hr_rest=hr_rest, hr_p10=np.percentile(H, 10), hr_p50=np.percentile(H, 50), hr_max=hr_max,
             hr_reserve=hr_max - hr_rest, uth=15.3 * hr_max / hr_rest,
             pulse=np.median(R[band] / H[band]) if band.sum() > 10 else np.nan,
             rms_p50=np.median(R[m]), rms_p90=np.percentile(R[m], 90),
             frac_hr_gt_160=float(np.mean(H > 160)), corr_hr_rms=float(np.corrcoef(R[m], H[m])[0, 1]))
    return d


def table(days: float | None, min_h: float = 15.0) -> pd.DataFrame:
    rows = []
    for _, L in labels.iterrows():
        w = pickle.loads((cfg["_cache_dir"] / f"{L.athlete.replace(' ', '_')}.pkl").read_bytes())
        used = "all"
        if days is not None and np.isfinite(L.cpet_epoch) and L.type != "ramp_test":
            k = (w.t >= L.cpet_epoch - days * 86400) & (w.t <= L.cpet_epoch + days * 86400)
            if k.sum() * 10 / 3600 >= min_h:
                w, used = w[k], f"+-{days:g} d"
            else:                                   # not enough data near the test: take the closest min_h hours
                o = np.argsort(np.abs(w.t.to_numpy() - L.cpet_epoch))[: int(min_h * 360)]
                w, used = w.iloc[np.sort(o)], f"closest {min_h:g} h"
        f = feats(w)
        bmi = L.weight_kg / (L.height_cm / 100) ** 2
        rows.append(dict(athlete=L.athlete, type=L.type, label=L.label, vo2max=L.vo2max, bmi=bmi, age=L.age,
                         sex_f=float(L.sex == "F"), weight_kg=L.weight_kg, height_cm=L.height_cm, ramp=float(L.type == "ramp_test"),
                         data_used=used, **f))
    return pd.DataFrame(rows)


