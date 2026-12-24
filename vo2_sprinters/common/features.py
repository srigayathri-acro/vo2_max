"""Feature engineering - CAUSAL (past-only) so the exact same code works offline and in real time.

Inputs per sample : t (seconds), hr (bpm), rms (optional)
Inputs per athlete: age, sex ('M'/'F'), height_cm, weight_kg
No speed, no grade, no elapsed-time feature.
"""
import numpy as np
import pandas as pd

import config

PROFILE_FEATS = ["age", "sex", "height", "weight", "bmi", "hrmax_pred"]
HR_FEATS = ["hr", "hr_pct", "hr_m15", "hr_m30", "hr_m60", "hr_d30", "hr_d60"]
RMS_FEATS = ["rms", "rms_m15", "rms_m30", "rms_m60"]

FEATURE_MODES = {
    "hr": PROFILE_FEATS + HR_FEATS,                        # works today (lab data has no RMS column)
    "hr_rms": PROFILE_FEATS + HR_FEATS + RMS_FEATS,        # needs CPET-aligned RMS data (see README)
}


def sex_to_num(sex):
    return 1.0 if str(sex).strip().upper().startswith("M") else 0.0


def _causal_fill(values, t, max_gap_s):
    """Carry the last valid value forward for at most max_gap_s seconds (never looks into the future)."""
    s = pd.Series(values, dtype=float)
    last_t = pd.Series(np.where(s.notna(), t, np.nan)).ffill().to_numpy(dtype=float, copy=True)
    filled = s.ffill().to_numpy(dtype=float, copy=True)
    gap = t - last_t
    filled[~np.isfinite(gap) | (gap > max_gap_s)] = np.nan
    return filled


def _trailing_mean(values, t, window_s):
    s = pd.Series(values, index=pd.to_timedelta(t, unit="s"))
    return s.rolling(f"{window_s}s", min_periods=1).mean().to_numpy(dtype=float, copy=True)


def build_features(df, profile, mode="hr"):
    """df: columns t, hr[, rms]. profile: dict(age, sex, height_cm, weight_kg).
    Returns a DataFrame with one row per input row: ['t'] + FEATURE_MODES[mode]."""
    if mode not in FEATURE_MODES:
        raise ValueError(f"mode must be one of {list(FEATURE_MODES)}")
    d = df.sort_values("t").reset_index(drop=True)
    t = d["t"].astype(float).values
    out = pd.DataFrame({"t": t})

    age, h, w = float(profile["age"]), float(profile["height_cm"]), float(profile["weight_kg"])
    out["age"], out["sex"], out["height"], out["weight"] = age, sex_to_num(profile["sex"]), h, w
    out["bmi"] = w / (h / 100.0) ** 2
    out["hrmax_pred"] = 220.0 - age

    hr = d["hr"].astype(float).values.copy()
    hr[(hr < config.HR_MIN) | (hr > config.HR_MAX)] = np.nan
    hr = _causal_fill(hr, t, config.MAX_FILL_GAP_S)
    out["hr"] = hr
    out["hr_pct"] = hr / out["hrmax_pred"].values
    for win in config.HR_WINDOWS_S:
        out[f"hr_m{win}"] = _trailing_mean(hr, t, win)
    out["hr_d30"] = out["hr"] - out["hr_m30"]
    out["hr_d60"] = out["hr"] - out["hr_m60"]

    if mode == "hr_rms":
        if "rms" not in d.columns:
            raise ValueError("mode 'hr_rms' needs an 'rms' column")
        rms = d["rms"].astype(float).values.copy()
        rms[rms < 0] = np.nan
        rms = _causal_fill(rms, t, config.MAX_FILL_GAP_S)
        out["rms"] = rms
        for win in config.RMS_WINDOWS_S:
            out[f"rms_m{win}"] = _trailing_mean(rms, t, win)
    return out


def make_target(t, vo2_abs, weight_kg):
    """Training target only (not causal, it is never used as a model input).
    Spike-robust centred median of breath-by-breath VO2. Returns (vo2_abs_smooth mL/min, vo2_rel mL/kg/min)."""
    s = pd.Series(np.asarray(vo2_abs, dtype=float), index=pd.to_timedelta(np.asarray(t, dtype=float), unit="s"))
    sm = s.rolling(f"{config.TARGET_SMOOTH_S}s", center=True, min_periods=1).median().values
    return sm, sm / weight_kg


def vo2max_from_curve(t, vo2_series, window_s=None, min_periods=3):
    """VO2max = highest trailing moving-average over window_s seconds (default 30 s) of a VO2 curve.
    NaN samples (e.g. non-reliable ones) are ignored; a window needs at least min_periods valid samples."""
    window_s = window_s or config.VO2MAX_WINDOW_S
    s = pd.Series(np.asarray(vo2_series, dtype=float), index=pd.to_timedelta(np.asarray(t, dtype=float), unit="s"))
    s = s.sort_index()
    if s.notna().sum() < min_periods:
        return float("nan")
    return float(s.rolling(f"{window_s}s", min_periods=min_periods).mean().max())


# ---------------------------------------------------------------- RMS -> HR model features
RMS2HR_FEATS = (["rms_n", "rms_n_m15", "rms_n_m30", "rms_n_m60", "rms_n_m120", "rms_n_m180"]
                + ["age", "sex", "height", "weight", "bmi"])


def clean_rms(rms, t):
    r = np.asarray(rms, dtype=float).copy()
    r[r < 0] = np.nan
    return _causal_fill(r, np.asarray(t, dtype=float), config.MAX_FILL_GAP_S)


def build_rms_hr_features(df, profile, rms_ref):
    """df: t, rms.  rms_ref: the athlete's own reference RMS (their 95th percentile), makes RMS comparable
    between athletes/sensors.  Past-only windows. Returns DataFrame ['t'] + RMS2HR_FEATS."""
    d = df.sort_values("t").reset_index(drop=True)
    t = d["t"].astype(float).values
    r = clean_rms(d["rms"].values, t) / float(rms_ref)
    out = pd.DataFrame({"t": t})
    out["rms_n"] = r
    for win in config.RMS2HR_WINDOWS_S:
        out[f"rms_n_m{win}"] = _trailing_mean(r, t, win)
    h, w = float(profile["height_cm"]), float(profile["weight_kg"])
    out["age"], out["sex"], out["height"], out["weight"] = float(profile["age"]), sex_to_num(profile["sex"]), h, w
    out["bmi"] = w / (h / 100.0) ** 2
    return out
