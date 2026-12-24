"""Signal -> feature conversion shared by the lab (training) and wearable (prediction) pipelines.
Lab and wearable are both put on the SAME 3-second grid, so a model trained on lab data can run on wearable data."""
import numpy as np
import pandas as pd

import config

PROFILE_COLS = ["age", "sex", "weight", "height"]
HR_FEATURES = ["hr", "hr_s15", "hr_s30", "hr_ewm60", "hr_slope", "hr_slope30",
               "hr_ewm_slow", "hr_peak60", "hr_min60"]
FEATURES = HR_FEATURES + ["hr_frac"] + PROFILE_COLS
# Breathing-rate (Rf, breaths/min) features - used ONLY by the optional HR+breathing-rate model (see base_model._train_rf).
# rf_rel / rf_delta express breathing rate relative to the athlete's own resting level (median of the first 60 s of the
# session, so the session must start at rest) - this removes the large person-to-person differences in breathing pattern.
RF_FEATURES = ["rf_s15", "rf_rel", "rf_delta"]


def tanaka_hrmax(age):
    return 208.0 - 0.7 * float(age)


def to_grid(t_seconds, values: dict, step=config.GRID_S, max_gap=config.MAX_GAP_S) -> pd.DataFrame:
    """Irregular samples -> regular grid. Points further than max_gap/2 from a real sample stay NaN."""
    t = np.asarray(t_seconds, float)
    order = np.argsort(t)
    t = t[order]
    grid = np.arange(np.ceil(t[0] / step) * step, t[-1] + 1e-9, step)
    out = pd.DataFrame({"t": grid})
    idx = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    gap = np.minimum(np.abs(grid - t[idx - 1]), np.abs(t[idx] - grid))
    for k, v in values.items():
        v = np.asarray(v, float)[order]
        out[k] = np.interp(grid, t, v)
        out.loc[gap > max_gap / 2, k] = np.nan
    return out


def session_features(hr: pd.Series, profile: dict) -> pd.DataFrame:
    """Features for ONE continuous 3-second HR trace + athlete profile (age, sex, weight, height)."""
    s = pd.Series(np.asarray(hr, float)).interpolate(limit=5)
    n15, n30, n60 = 5, 10, 20                       # samples of 3 s -> 15 s, 30 s, 60 s
    f = pd.DataFrame({"hr": s})
    f["hr_s15"] = s.rolling(n15, min_periods=1).mean()
    f["hr_s30"] = s.rolling(n30, min_periods=1).mean()
    f["hr_ewm60"] = s.ewm(span=n60, min_periods=1).mean()
    f["hr_ewm_slow"] = s.ewm(span=60, min_periods=1).mean()      # ~3 min memory (HR drift)
    f["hr_slope"] = (f["hr_s15"] - f["hr_s15"].shift(n15)).fillna(0) / (n15 * config.GRID_S)   # bpm per s
    f["hr_slope30"] = (f["hr_s30"] - f["hr_s30"].shift(n30)).fillna(0) / (n30 * config.GRID_S)
    f["hr_peak60"] = s.rolling(n60, min_periods=1).max()
    f["hr_min60"] = s.rolling(n60, min_periods=1).min()
    for c in PROFILE_COLS:
        f[c] = float(profile[c])
    f["hr_frac"] = f["hr_s15"] / tanaka_hrmax(profile["age"])    # intensity relative to age-predicted max
    return f[FEATURES]


def rf_features(rf) -> pd.DataFrame:
    """Breathing-rate features for ONE continuous 3-second trace (same grid / length as session_features)."""
    s = pd.Series(np.asarray(rf, float)).interpolate(limit=5)
    f = pd.DataFrame({"rf_s15": s.rolling(5, min_periods=1).mean()})
    rest = f["rf_s15"].iloc[:20].median()                       # first 60 s = resting baseline
    f["rf_rel"] = f["rf_s15"] / rest if rest and np.isfinite(rest) else np.nan
    f["rf_delta"] = f["rf_s15"] - rest
    return f[RF_FEATURES]
