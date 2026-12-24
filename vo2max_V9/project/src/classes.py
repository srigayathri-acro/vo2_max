"""Intensity classes: lab METs classes, %HR-reserve proxy classes, learned RMS thresholds."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def assign_by_bounds(x: np.ndarray, bounds: tuple[float, ...] | list[float]) -> np.ndarray:
    """Class index 0..len(bounds): x < b0 -> 0, b0 <= x < b1 -> 1, x >= b_last -> len(bounds)."""
    return np.digitize(np.asarray(x, float), np.asarray(bounds, float), right=False).astype(int)


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Mean per-class recall over the classes that occur in y_true."""
    rec = []
    for k in range(n_classes):
        m = y_true == k
        if m.any():
            rec.append(float(np.mean(y_pred[m] == k)))
    return float(np.mean(rec)) if rec else np.nan


def learn_hrr_bounds(lab: pd.DataFrame, mets_bounds: list[float], step: float = 0.025) -> tuple[tuple[float, ...], float]:
    """Choose %HR-reserve bounds that best reproduce the lab METs classes (balanced accuracy over lab windows).

    This is the bridge METs-class <-> HR; lab windows have both (VO2 and HR).
    """
    d = lab.dropna(subset=["hrr_frac", "mets"])
    y = assign_by_bounds(d["mets"].to_numpy(), mets_bounds)
    h = d["hrr_frac"].to_numpy()
    nc = len(mets_bounds) + 1
    grid = np.arange(0.05, 0.96, step)
    best, best_s = None, -1.0
    if nc == 3:
        for i, b1 in enumerate(grid):
            for b2 in grid[i + 1:]:
                s = balanced_accuracy(y, assign_by_bounds(h, (b1, b2)), nc)
                if s > best_s:
                    best, best_s = (float(b1), float(b2)), s
    else:
        for b1 in grid:
            s = balanced_accuracy(y, assign_by_bounds(h, (b1,)), nc)
            if s > best_s:
                best, best_s = (float(b1),), s
    return best, best_s


def percentile_thresholds(rms: np.ndarray, pcts: list[float]) -> tuple[float, ...]:
    return tuple(float(np.percentile(rms, p)) for p in pcts)


def learn_rms_thresholds(rms: np.ndarray, proxy: np.ndarray, n_classes: int, grid_percentiles: list[float],
                         max_windows: int, rng: np.random.Generator, min_class_share: float = 0.01) -> tuple[tuple[float, ...], float]:
    """Grid search over RMS cut-points (candidate values = percentiles of the TRAINING RMS) maximising balanced accuracy
    against `proxy` classes. Returns (thresholds, score)."""
    rms, proxy = np.asarray(rms, float), np.asarray(proxy, int)
    if len(rms) > max_windows:
        i = rng.choice(len(rms), max_windows, replace=False)
        rms, proxy = rms[i], proxy[i]
    cand = np.unique(np.percentile(rms, grid_percentiles))
    best, best_s = None, -1.0
    if n_classes == 3:
        for i, t1 in enumerate(cand):
            for t2 in cand[i + 1:]:
                pred = assign_by_bounds(rms, (t1, t2))
                if min(np.mean(pred == k) for k in range(3)) < min_class_share:
                    continue
                s = balanced_accuracy(proxy, pred, 3)
                if s > best_s:
                    best, best_s = (float(t1), float(t2)), s
    else:
        for t1 in cand:
            pred = assign_by_bounds(rms, (t1,))
            s = balanced_accuracy(proxy, pred, 2)
            if s > best_s:
                best, best_s = (float(t1),), s
    return best, best_s


def derive_rms_thresholds(train_windows: pd.DataFrame, hrr_bounds: tuple[float, ...], cfg: dict, rng: np.random.Generator) -> tuple[tuple[float, ...], dict]:
    """Learn RMS thresholds on TRAINING windows only; fall back to percentiles if the proxy is degenerate.

    train_windows needs columns rms, hrr_frac. Returns (thresholds, info).
    """
    c = cfg["classes"]
    nc = len(c["names"])
    info = {"method": c["rms_method"], "score": np.nan}
    if c["rms_method"] == "fixed":
        return tuple(c["rms_fixed"][: nc - 1]), info
    if c["rms_method"] == "proxy_grid":
        proxy = assign_by_bounds(train_windows["hrr_frac"].to_numpy(), hrr_bounds)
        if len(np.unique(proxy)) == nc:
            thr, sc = learn_rms_thresholds(train_windows["rms"].to_numpy(), proxy, nc, c["grid_percentiles"], c["grid_max_windows"], rng)
            if thr is not None:
                info["score"] = sc
                return thr, info
        log.warning("proxy_grid degenerate -> falling back to percentile thresholds")
        info["method"] = "percentile_fallback"
    else:
        info["method"] = "percentile"
    return percentile_thresholds(train_windows["rms"].to_numpy(), c["rms_percentile_fallback"][: nc - 1]), info
