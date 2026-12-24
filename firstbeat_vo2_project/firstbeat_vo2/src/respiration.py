"""Respiration rate from R-R intervals (respiratory sinus arrhythmia).

The white paper derives RespR from the R-R series (Saalasti 2003). That algorithm is proprietary, so this is a
standard spectral substitute: R-R tachogram -> 4 Hz resample -> detrend -> Welch PSD in 0.15-0.7 Hz ->
dominant peak. Needs beat-by-beat R-R data (NOT available in the 3-second HR exports).
"""
from __future__ import annotations
import numpy as np
from scipy.signal import welch, detrend


def resp_from_rr(rr_ms: np.ndarray, t_s: np.ndarray | None = None, win_s: float = 60.0,
                 step_s: float = 1.0, band=(0.15, 0.70)) -> tuple[np.ndarray, np.ndarray]:
    """Returns (time_s, breaths_per_min) on a step_s grid. rr_ms: artefact-corrected R-R (ms)."""
    rr = np.asarray(rr_ms, float)
    t = np.cumsum(rr) / 1000.0 if t_s is None else np.asarray(t_s, float)
    fs = 4.0
    grid = np.arange(t[0], t[-1], 1 / fs)
    tach = np.interp(grid, t, rr)
    out_t, out_r = [], []
    n = int(win_s * fs)
    last = np.nan
    for end in range(n, len(grid), int(step_s * fs)):
        seg = detrend(tach[end - n:end], type="linear")
        f, pxx = welch(seg, fs=fs, nperseg=min(len(seg), 128), noverlap=96)
        m = (f >= band[0]) & (f <= band[1])
        if m.any() and pxx[m].max() > 0:
            last = 60.0 * f[m][np.argmax(pxx[m])]
        out_t.append(grid[end]); out_r.append(last)
    return np.array(out_t), np.array(out_r)
