"""Per-athlete calibration learned from the athlete's own wearable history.

rms_ref      : 95th percentile of the athlete's non-zero RMS  -> makes RMS comparable between athletes/sensors
hr_max_obs   : 99th percentile of the athlete's valid HR      -> observed HRmax (more honest than 220-age)
hr_rest_proxy: 5th percentile of the athlete's HR             -> rough resting level
"""
import numpy as np
import pandas as pd

import config


def compute_calibration(sessions):
    d = pd.concat(sessions, ignore_index=True)
    hr = d["hr"][(d["hr"] > config.HR_MIN) & (d["hr"] < config.HR_MAX)]
    rms = d["rms"].dropna()
    rms = rms[rms > 0]
    return {"rms_ref": float(rms.quantile(0.95)) if len(rms) > 100 else np.nan,
            "hr_max_obs": float(hr.quantile(0.99)) if len(hr) > 100 else np.nan,
            "hr_rest_proxy": float(hr.quantile(0.05)) if len(hr) > 100 else np.nan,
            "n_samples": int(len(d))}


def save_calibration(rows, path=None):
    pd.DataFrame(rows).round(3).to_csv(path or config.CALIBRATION_CSV, index=False)


def load_calibration(path=None):
    p = path or config.CALIBRATION_CSV
    try:
        df = pd.read_csv(p)
    except FileNotFoundError:
        return {}
    return {str(r["athlete_id"]): {k: (None if pd.isna(r[k]) else float(r[k])) for k in ("rms_ref", "hr_max_obs", "hr_rest_proxy")}
            for _, r in df.iterrows()}
