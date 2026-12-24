"""Causal (real-time capable) feature extraction, 1 Hz.

Mirrors the inputs of the Firstbeat model (white paper, Fig. 1):
  HR  -> %HRmax
  R-R -> respiration rate (RespR)
  HR  -> on/off-kinetics information (gradient-type measure)
Every feature at time t uses only samples <= t, so the same code runs offline and live.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

FEATURES = ["hr_pct", "resp", "onoff_30", "onoff_90", "hr_drop", "hr_drift", "hr_mean300", "hr_max300"]


def _lag(x: pd.Series, n: int) -> pd.Series:
    return x.shift(n).fillna(x.iloc[0])        # history before start = first sample


def build_features(hr: np.ndarray, hrmax: float, resp_bpm: np.ndarray | None = None) -> pd.DataFrame:
    """hr: bpm at 1 Hz (no NaN). resp_bpm: breaths/min at 1 Hz or None."""
    s = pd.Series(np.asarray(hr, float))
    hr_s = s.ewm(span=5, adjust=False).mean()                 # artefact-tolerant smoothing
    p = hr_s / hrmax                                          # %HRmax (0..~1.05)
    f = pd.DataFrame({"hr_pct": p})
    # on/off-kinetics: rate of change of %HRmax per minute over 30 s and 90 s (positive = on-response,
    # negative = off-response/recovery, ~0 = steady state)
    f["onoff_30"] = (p - _lag(p, 30)) / 0.5
    f["onoff_90"] = (p - _lag(p, 90)) / 1.5
    # HR still elevated after exercise: distance below the 5-min running maximum
    f["hr_drop"] = p.rolling(300, min_periods=1).max() - p
    # slow HR drift (hard constant-load exercise): level relative to the 4-min running mean
    f["hr_drift"] = p - p.rolling(240, min_periods=1).mean()
    f["hr_mean300"] = p.rolling(300, min_periods=1).mean()
    f["hr_max300"] = p.rolling(300, min_periods=1).max()
    if resp_bpm is not None:
        r = pd.Series(np.asarray(resp_bpm, float)).ffill().bfill()
        f["resp"] = r.ewm(span=15, adjust=False).mean() / 60.0   # breaths/s
    else:
        f["resp"] = np.nan
    return f[FEATURES]
