"""Athlete-level features from 60-s (HR, RMS) windows. HR and RMS come from the wearable only."""
from __future__ import annotations
import numpy as np
import pandas as pd

HR_ONLY = ["hr_max", "hr_rest", "uth", "slope", "pulse", "rms_hrr", "hrr_p90"]


def athlete_features(w: pd.DataFrame, cfg: dict) -> dict:
    p = cfg["features"]
    H, R = w["hr"].to_numpy(float), w["rms"].to_numpy(float)
    hr_max = float(np.percentile(H, p["hr_max_percentile"]))
    hr_rest = float(np.percentile(H, p["hr_rest_percentile"]))
    hrr = (H - hr_rest) / max(hr_max - hr_rest, 1e-6)
    lo, hi = p["hrr_band"]
    band = (hrr >= lo) & (hrr < hi) & (R > 20)
    m = (R > p["slope_rms_lo"]) & (R < p["slope_rms_hi"])
    slope = float(np.polyfit(R[m], H[m], 1)[0]) if m.sum() > 20 else float("nan")   # bpm of HR per unit RMS
    return dict(
        hr_max=hr_max, hr_rest=hr_rest, uth=15.3 * hr_max / hr_rest,              # Uth et al. HRmax/HRrest index
        slope=slope,                                                              # HR cost of movement (lower = fitter)
        pulse=float(np.median(R[band] / H[band])) if band.sum() > 10 else float("nan"),   # RMS per heartbeat in the submax band
        rms_hrr=float(np.median(R[band] / hrr[band])) if band.sum() > 10 else float("nan"),  # RMS per unit %HRR (Astrand/Firstbeat-style)
        hrr_p90=float(np.percentile(hrr, 90)), n_windows=int(len(w)))
