"""Athlete-level features from 60-s (HR, RMS) windows. All features come from the wearable only."""
from __future__ import annotations

import numpy as np
import pandas as pd

HR_FEATS = ["hr_max", "hr_rest", "hr_top", "hrr_top"]
PULSE_FEATS = ["pulse_top", "pulse_p99", "rms_p99"]
ANTHRO = ["age", "weight_kg", "height_cm"]
ALL_FEATS = HR_FEATS + PULSE_FEATS + ["ramp_min"]


def athlete_features(w: pd.DataFrame, cfg: dict) -> dict:
    p, step = cfg["features"], cfg["windowing"]["step_s"]
    H, R = w["hr"].to_numpy(float), w["rms"].to_numpy(float)
    hr_max = float(np.percentile(H, p["hr_max_percentile"]))
    hr_rest = float(np.percentile(H, p["hr_rest_percentile"]))
    top = R >= np.percentile(R, p["effort_percentile"])
    hr_top = float(H[top].mean())
    pulse = R / H
    return dict(
        hr_max=hr_max, hr_rest=hr_rest, hr_top=hr_top,
        hrr_top=(hr_top - hr_rest) / max(hr_max - hr_rest, 1e-6),
        pulse_top=float(pulse[top].mean()), pulse_p99=float(np.percentile(pulse, 99)),
        rms_p99=float(np.percentile(R, 99)),
        ramp_min=float((R >= p["ramp_rms_threshold"]).sum() * step / 60.0),
        n_windows=int(len(w)),
    )
