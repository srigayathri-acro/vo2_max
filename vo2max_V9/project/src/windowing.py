"""Sliding-window features for wearable (HR + RMS) and lab (breath-by-breath) data."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _csum(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ok = ~np.isnan(x)
    return np.concatenate([[0.0], np.cumsum(np.where(ok, x, 0.0))]), np.concatenate([[0.0], np.cumsum(ok.astype(float))])


def window_means(grids: dict[str, np.ndarray], win_s: int, step_s: int) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Window start indices, per-signal window means (NaN if none) and valid-sample counts.

    All grids are 1-s arrays of equal length. Window k covers [k*step, k*step + win) seconds.
    """
    n = len(next(iter(grids.values())))
    if n < win_s:
        return np.array([], int), {k: np.array([]) for k in grids}, {k: np.array([]) for k in grids}
    starts = np.arange(0, n - win_s + 1, step_s)
    means, counts = {}, {}
    for k, g in grids.items():
        cs, cc = _csum(g)
        s = cs[starts + win_s] - cs[starts]
        c = cc[starts + win_s] - cc[starts]
        with np.errstate(invalid="ignore", divide="ignore"):
            means[k] = np.where(c > 0, s / c, np.nan)
        counts[k] = c
    return starts, means, counts


def wearable_windows(t0: float, hr_grid: np.ndarray, rms_grid: np.ndarray, cfg: dict) -> pd.DataFrame:
    """60-s windows (step from config) with mean HR, mean RMS, valid fraction and pulse = RMS / HR."""
    w = cfg["windowing"]
    starts, m, c = window_means({"hr": hr_grid, "rms": rms_grid}, int(w["window_s"]), int(w["step_s"]))
    if len(starts) == 0:
        return pd.DataFrame(columns=["t_start", "hr", "rms", "valid_frac", "pulse"])
    expected = w["window_s"] / w["nominal_period_s"]
    frac = np.minimum(1.0, np.minimum(c["hr"], c["rms"]) / expected)
    df = pd.DataFrame({"t_start": t0 + starts, "hr": m["hr"], "rms": m["rms"], "valid_frac": frac})
    df = df[(df["valid_frac"] >= w["min_valid_fraction"]) & df["hr"].notna() & df["rms"].notna() & (df["hr"] > 0)]
    df["pulse"] = df["rms"] / df["hr"]
    return df.reset_index(drop=True)


def lab_windows(g: pd.DataFrame, weight_kg: float | None, cfg: dict, t_limit: float | None = None) -> pd.DataFrame:
    """Windows of a lab test given its 1-s grid (columns t_s, vo2, vo2_kg_use, hr).

    Returns mean HR, VO2 (mL/min), VO2 (mL/kg/min), METs = VO2_kg/3.5, O2-pulse (mL/beat) and
    O2-pulse per kg (mL/kg/beat). If t_limit is given, windows must END before t_limit.
    """
    w = cfg["windowing"]
    starts, m, c = window_means({"hr": g["hr"].to_numpy(), "vo2": g["vo2"].to_numpy(), "vo2_kg": g["vo2_kg_use"].to_numpy()},
                                int(w["window_s"]), int(w["step_s"]))
    if len(starts) == 0:
        return pd.DataFrame()
    t_s = g["t_s"].to_numpy()[starts]
    df = pd.DataFrame({"t_start": t_s, "hr": m["hr"], "vo2": m["vo2"], "vo2_kg": m["vo2_kg"],
                       "n_hr": c["hr"], "n_vo2": c["vo2"]})
    df = df[(df["n_hr"] >= 0.7 * w["window_s"]) & (df["n_vo2"] >= 0.7 * w["window_s"])]
    if t_limit is not None:
        df = df[df["t_start"] + w["window_s"] <= t_limit]
    df = df.dropna(subset=["hr", "vo2", "vo2_kg"])
    df = df[df["hr"] > 0].copy()
    df["mets"] = df["vo2_kg"] / 3.5
    df["o2pulse_abs"] = df["vo2"] / df["hr"]
    df["o2pulse_kg"] = df["vo2_kg"] / df["hr"]
    return df.reset_index(drop=True)
