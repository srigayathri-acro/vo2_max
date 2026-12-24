"""Artifact removal for HR and accelerometer-RMS streams, and alignment on a common 1-s grid."""
from __future__ import annotations

import logging
from collections import Counter

import numpy as np

log = logging.getLogger(__name__)


def clean_hr(t: np.ndarray, v: np.ndarray, cfg: dict) -> tuple[np.ndarray, Counter]:
    """Remove physiologically impossible HR and jumps > hr_jump_fraction vs the last KEPT value.

    The jump rule only applies if the last kept value is at most `hr_jump_max_gap_s` seconds old, so a
    legitimate change after a long gap is never cascaded away. `t` must be sorted.
    """
    c = cfg["cleaning"]
    out = np.asarray(v, dtype=float).copy()
    st: Counter = Counter()
    st["hr_nan_raw"] = int(np.isnan(out).sum())
    bad = ~np.isnan(out) & ((out < c["hr_min"]) | (out > c["hr_max"]))
    st["hr_out_of_range"] = int(bad.sum())
    out[bad] = np.nan
    frac, gap = float(c["hr_jump_fraction"]), float(c["hr_jump_max_gap_s"])
    last_v, last_t = np.nan, -np.inf
    jumps = 0
    for i in range(len(out)):
        x = out[i]
        if np.isnan(x):
            continue
        if not np.isnan(last_v) and (t[i] - last_t) <= gap and abs(x - last_v) / last_v > frac:
            out[i] = np.nan
            jumps += 1
            continue
        last_v, last_t = x, t[i]
    st["hr_jump"] = jumps
    return out, st


def clean_rms(t: np.ndarray, v: np.ndarray, t_hr: np.ndarray, hr_clean: np.ndarray, cfg: dict) -> tuple[np.ndarray, Counter]:
    """Invalidate negative / absurd RMS and non-wear runs (flat or zero RMS while HR is missing/implausible)."""
    c = cfg["cleaning"]
    out = np.asarray(v, dtype=float).copy()
    st: Counter = Counter()
    neg = ~np.isnan(out) & (out < 0)
    cap = ~np.isnan(out) & (out > c["rms_max"])
    st["rms_negative"], st["rms_above_cap"] = int(neg.sum()), int(cap.sum())
    out[neg | cap] = np.nan
    n = len(out)
    if n == 0:
        return out, st
    # flat runs: |diff| <= eps
    flat = np.zeros(n, dtype=bool)
    flat[1:] = np.abs(np.diff(out)) <= c["nonwear_eps"]
    period = float(np.median(np.diff(t))) if n > 1 else 3.0
    min_len = max(2, int(round(c["nonwear_flat_min_s"] / max(period, 1e-3))))
    i = 0
    nonwear = 0
    while i < n:
        if flat[i]:
            j = i
            while j < n and flat[j]:
                j += 1
            if (j - i) >= min_len:
                sl = slice(max(i - 1, 0), j)
                # HR at those times: nearest valid HR within 5 s?
                if len(t_hr):
                    k = np.clip(np.searchsorted(t_hr, t[sl]), 1, len(t_hr) - 1) if len(t_hr) > 1 else np.zeros(j - max(i - 1, 0), int)
                    near = np.minimum(np.abs(t_hr[k] - t[sl]), np.abs(t_hr[k - 1] - t[sl])) if len(t_hr) > 1 else np.full(j - max(i - 1, 0), np.inf)
                    hv = np.where(np.abs(t_hr[k] - t[sl]) <= np.abs(t_hr[k - 1] - t[sl]), hr_clean[k], hr_clean[k - 1]) if len(t_hr) > 1 else np.full(j - max(i - 1, 0), np.nan)
                    implausible = np.isnan(hv) | (near > 5.0)
                else:
                    implausible = np.ones(j - max(i - 1, 0), dtype=bool)
                if implausible.mean() > 0.5:
                    out[sl] = np.nan
                    nonwear += j - max(i - 1, 0)
            i = j
        else:
            i += 1
    st["rms_nonwear"] = nonwear
    return out, st


def to_grid(t: np.ndarray, v: np.ndarray, t0: float, n: int) -> np.ndarray:
    """Place samples on a 1-s grid (mean if several fall in one second); NaN where no sample."""
    g_sum = np.zeros(n)
    g_cnt = np.zeros(n)
    ok = ~np.isnan(v)
    idx = np.floor(t[ok] - t0).astype(int)
    keep = (idx >= 0) & (idx < n)
    np.add.at(g_sum, idx[keep], v[ok][keep])
    np.add.at(g_cnt, idx[keep], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(g_cnt > 0, g_sum / g_cnt, np.nan)
