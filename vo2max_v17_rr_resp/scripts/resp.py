"""Respiratory rate from RR intervals via respiratory sinus arrhythmia (RSA).

Per 64 s window (step 8 s):
  1. RR tachogram (beat time, RR ms) -> evenly resampled at 4 Hz (cubic), linear detrend.
  2. Band-pass 0.10 Hz .. f_hi, f_hi = min(1.0 Hz, 0.45 x beat rate)  (RSA is sampled by beats: Nyquist = HR/2).
  3. Estimator A: Welch PSD peak frequency.  Estimator B: count of band-passed zero-crossing cycles.
  4. Quality: peak power concentration (power within +-0.04 Hz of peak / band power) and |A-B|.
Window accepted if concentration >= 0.35, |A-B| <= 4 br/min, <= 5 % beats missing.
Output rf in breaths/min (A when accepted, else NaN).
"""
import numpy as np, pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt, welch, detrend

FS, WIN, STEP = 4.0, 64.0, 8.0


def windows_rf(beats: pd.DataFrame, grid: pd.DataFrame | None = None) -> pd.DataFrame:
    t, rr = beats.t.to_numpy(), beats.rr.to_numpy()
    out = []
    for s in np.arange(t[0], t[-1] - WIN, STEP):
        m = (t >= s) & (t < s + WIN)
        tt, r = t[m], rr[m]
        rec = dict(t=s + WIN / 2, rf=np.nan, rf_a=np.nan, rf_b=np.nan, conc=np.nan, hr=np.nan, ok=False)
        if len(tt) < 40:
            out.append(rec); continue
        cover = r.sum() / 1000 / WIN
        hr = 60000 / np.median(r); rec["hr"] = hr
        if cover < 0.95 or np.any(np.diff(tt) > 2.5):
            out.append(rec); continue
        ts = np.arange(tt[0], tt[-1], 1 / FS)
        x = detrend(CubicSpline(tt, r)(ts))
        fhi = min(1.0, 0.45 * hr / 60)
        sos = butter(3, [0.10, fhi], btype="band", fs=FS, output="sos")
        y = sosfiltfilt(sos, x)
        f, p = welch(y, fs=FS, nperseg=min(len(y), 256), nfft=1024)
        b = (f >= 0.10) & (f <= fhi)
        if not b.any() or p[b].sum() <= 0:
            out.append(rec); continue
        fp = f[b][np.argmax(p[b])]
        conc = p[(f >= fp - .04) & (f <= fp + .04)].sum() / p[b].sum()
        zc = np.sum((y[:-1] < 0) & (y[1:] >= 0)) / (len(y) / FS) * 60
        rec.update(rf_a=fp * 60, rf_b=zc, conc=conc)
        rec["ok"] = bool(conc >= 0.35 and abs(fp * 60 - zc) <= 4)
        if rec["ok"]:
            rec["rf"] = fp * 60
        out.append(rec)
    W = pd.DataFrame(out)
    if grid is not None and len(W):
        g = grid.rms.rolling(int(WIN), min_periods=10, center=True).median()
        W["rms"] = np.interp(W.t, g.index.to_numpy(dtype=float), g.ffill().bfill().to_numpy())
    return W
