"""Agreement / accuracy metrics and bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y: np.ndarray, yhat: np.ndarray) -> dict:
    """bias (pred-target), MAE, MAE %, RMSE, RMSE %, Pearson r, R2 (1-SSE/SST), Bland-Altman limits of agreement."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ok = np.isfinite(y) & np.isfinite(yhat)
    y, yhat = y[ok], yhat[ok]
    n = len(y)
    if n == 0:
        return {k: np.nan for k in ("n", "bias", "mae", "mae_pct", "rmse", "rmse_pct", "pearson_r", "r2", "loa_low", "loa_high", "ba_sd")}
    e = yhat - y
    sst = float(np.sum((y - y.mean()) ** 2))
    r = float(np.corrcoef(y, yhat)[0, 1]) if n > 2 and np.std(y) > 0 and np.std(yhat) > 0 else np.nan
    sd = float(np.std(e, ddof=1)) if n > 1 else np.nan
    return dict(n=n, bias=float(e.mean()), mae=float(np.abs(e).mean()), mae_pct=float(100 * np.mean(np.abs(e) / y)),
                rmse=float(np.sqrt(np.mean(e ** 2))), rmse_pct=float(100 * np.sqrt(np.mean(e ** 2)) / y.mean()),
                pearson_r=r, r2=float(1 - np.sum(e ** 2) / sst) if sst > 0 else np.nan,
                loa_low=float(e.mean() - 1.96 * sd) if n > 1 else np.nan, loa_high=float(e.mean() + 1.96 * sd) if n > 1 else np.nan, ba_sd=sd)


def bootstrap_ci(y: np.ndarray, yhat: np.ndarray, reps: int = 2000, seed: int = 42, alpha: float = 0.05,
                 keys: tuple[str, ...] = ("bias", "mae", "rmse", "pearson_r", "r2")) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap over subjects (resample athletes with replacement)."""
    rng = np.random.default_rng(seed)
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ok = np.isfinite(y) & np.isfinite(yhat)
    y, yhat = y[ok], yhat[ok]
    n = len(y)
    out = {k: [] for k in keys}
    for _ in range(reps):
        i = rng.integers(0, n, n)
        m = regression_metrics(y[i], yhat[i])
        for k in keys:
            out[k].append(m[k])
    return {k: (float(np.nanpercentile(v, 100 * alpha / 2)), float(np.nanpercentile(v, 100 * (1 - alpha / 2)))) if np.isfinite(v).any() else (np.nan, np.nan)
            for k, v in out.items()}


def paired_rmse_diff_ci(y: np.ndarray, yhat_a: np.ndarray, yhat_b: np.ndarray, reps: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    """RMSE(a) - RMSE(b) with percentile bootstrap CI (negative => a better than b)."""
    rng = np.random.default_rng(seed)
    y, a, b = (np.asarray(v, float) for v in (y, yhat_a, yhat_b))
    ok = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    y, a, b = y[ok], a[ok], b[ok]
    n = len(y)
    rm = lambda yy, pp: np.sqrt(np.mean((pp - yy) ** 2))  # noqa: E731
    d0 = float(rm(y, a) - rm(y, b))
    ds = []
    for _ in range(reps):
        i = rng.integers(0, n, n)
        ds.append(rm(y[i], a[i]) - rm(y[i], b[i]))
    return d0, float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


def metrics_table(df: pd.DataFrame, target: str, preds: dict[str, str], reps: int = 2000, seed: int = 42) -> pd.DataFrame:
    """One row per method with metrics + bootstrap CIs (formatted as 'lo..hi')."""
    rows = []
    for name, col in preds.items():
        m = regression_metrics(df[target], df[col])
        ci = bootstrap_ci(df[target], df[col], reps=reps, seed=seed)
        row = dict(method=name, **m)
        for k, (lo, hi) in ci.items():
            row[f"{k}_ci95"] = f"{lo:.2f}..{hi:.2f}"
        rows.append(row)
    return pd.DataFrame(rows)
