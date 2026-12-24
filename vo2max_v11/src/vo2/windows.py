"""Cleaning + 60-s sliding windows (HR, RMS) on a 1-s grid."""
from __future__ import annotations

import numpy as np
import pandas as pd


def clean_hr(t: np.ndarray, v: np.ndarray, c: dict) -> np.ndarray:
    out = np.asarray(v, float).copy()
    out[(out < c["hr_min"]) | (out > c["hr_max"])] = np.nan
    last_v, last_t = np.nan, -np.inf
    for i in range(len(out)):
        x = out[i]
        if np.isnan(x):
            continue
        if not np.isnan(last_v) and (t[i] - last_t) <= c["hr_jump_max_gap_s"] and abs(x - last_v) / last_v > c["hr_jump_fraction"]:
            out[i] = np.nan
            continue
        last_v, last_t = x, t[i]
    return out


def _grid(t, v, t0, n):
    s, c = np.zeros(n), np.zeros(n)
    ok = ~np.isnan(v)
    i = np.floor(t[ok] - t0).astype(int)
    vv = v[ok]
    k = (i >= 0) & (i < n)
    np.add.at(s, i[k], vv[k])
    np.add.at(c, i[k], 1)
    return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def _roll_mean(x: np.ndarray, w: int, step: int):
    ok = ~np.isnan(x)
    cs = np.concatenate([[0.0], np.cumsum(np.where(ok, x, 0.0))])
    cc = np.concatenate([[0.0], np.cumsum(ok.astype(float))])
    st = np.arange(0, len(x) - w + 1, step)
    c = cc[st + w] - cc[st]
    with np.errstate(invalid="ignore", divide="ignore"):
        return st, np.where(c > 0, (cs[st + w] - cs[st]) / c, np.nan), c / w


def build_windows(hr: pd.DataFrame, rms: pd.DataFrame, cfg: dict, t_lo: float | None = None,
                  t_hi: float | None = None) -> pd.DataFrame:
    """Windows with mean HR and mean RMS. Optionally restricted to [t_lo, t_hi] (epoch s)."""
    cl, wd = cfg["cleaning"], cfg["windowing"]
    W, S = int(wd["window_s"]), int(wd["step_s"])
    out = []
    for sid, g in hr.groupby("session_id"):
        a = rms[rms["session_id"] == sid]
        if len(g) < 20 or len(a) < 20:
            continue
        gt, gv = g["t"].to_numpy(), clean_hr(g["t"].to_numpy(), g["value"].to_numpy(), cl)
        av = a["value"].to_numpy(float).copy()
        av[(av < 0) | (av > cl["rms_max"])] = np.nan
        t0 = min(gt.min(), a["t"].min())
        n = int(max(gt.max(), a["t"].max()) - t0) + 1
        h = pd.Series(_grid(gt, gv, t0, n)).interpolate(limit=int(wd["max_interp_gap_s"]), limit_area="inside").to_numpy()
        r = pd.Series(_grid(a["t"].to_numpy(), av, t0, n)).interpolate(limit=int(wd["max_interp_gap_s"]), limit_area="inside").to_numpy()
        tt = t0 + np.arange(n)
        if t_lo is not None:
            m = (tt >= t_lo) & (tt <= t_hi)
            h, r, tt = h[m], r[m], tt[m]
        if len(h) < W:
            continue
        st, hm, hf = _roll_mean(h, W, S)
        _, rm, rf = _roll_mean(r, W, S)
        keep = (hf >= wd["min_valid_fraction"]) & (rf >= wd["min_valid_fraction"]) & np.isfinite(hm) & np.isfinite(rm)
        out.append(pd.DataFrame({"session_id": sid, "t": tt[st][keep], "hr": hm[keep], "rms": rm[keep]}))
    if not out:
        return pd.DataFrame(columns=["session_id", "t", "hr", "rms"])
    return pd.concat(out, ignore_index=True)
