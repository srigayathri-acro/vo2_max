"""Small, regularised models (numpy only). With ~11 athletes only very simple models are defensible."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import ALL_FEATS, ANTHRO, HR_FEATS, PULSE_FEATS


@dataclass(frozen=True)
class Candidate:
    name: str
    kind: str                       # mean_all | mean_type | ridge | linear
    features: tuple = ()
    scope: str = "pooled"           # pooled = train on all athletes | within = only same session type
    only_types: tuple = ()          # empty = any session type
    needs_anthro: bool = False
    note: str = ""


def default_candidates() -> list[Candidate]:
    hr, hrp = tuple(HR_FEATS), tuple(HR_FEATS + PULSE_FEATS)
    c = [Candidate("mean_all", "mean_all", note="average VO2max of the training athletes"),
         Candidate("mean_same_type", "mean_type", note="average of training athletes with the same session type")]
    for nm, f in (("ridge_hr", hr), ("ridge_pulse", tuple(PULSE_FEATS)), ("ridge_hr_rms", hrp)):
        c.append(Candidate(f"{nm}_pooled", "ridge", f, "pooled"))
        c.append(Candidate(f"{nm}_within", "ridge", f, "within"))
    anth = tuple(ANTHRO)
    c.append(Candidate("ridge_hr_rms_anthro_pooled", "ridge", hrp + anth, "pooled", needs_anthro=True))
    c.append(Candidate("ridge_hr_rms_anthro_within", "ridge", hrp + anth, "within", needs_anthro=True))
    c.append(Candidate("ramp_duration_linear", "linear", ("ramp_min",), "within", ("ramp_test",),
                       note="minutes with 60-s RMS above threshold (treadmill ramp tests only)"))
    return c


# ----------------------------------------------------------------------------------------- ridge
def _ridge(Xs: np.ndarray, yc: np.ndarray, a: float) -> np.ndarray:
    return np.linalg.solve(Xs.T @ Xs + a * np.eye(Xs.shape[1]), Xs.T @ yc)


def fit_ridge(X: np.ndarray, y: np.ndarray, alphas: list[float]) -> dict:
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    n = len(y)
    best = (np.inf, alphas[-1])
    if n >= 4:                                            # inner leave-one-out picks the shrinkage
        for a in alphas:
            err = []
            for k in range(n):
                m = np.arange(n) != k
                mu2, sd2 = X[m].mean(0), X[m].std(0)
                sd2 = np.where(sd2 < 1e-9, 1.0, sd2)
                yb = y[m].mean()
                w = _ridge((X[m] - mu2) / sd2, y[m] - yb, a)
                err.append(abs(yb + ((X[k] - mu2) / sd2) @ w - y[k]))
            if np.mean(err) < best[0]:
                best = (float(np.mean(err)), a)
    a = best[1]
    yb = float(y.mean())
    w = _ridge((X - mu) / sd, y - yb, a)
    return dict(mean=mu.tolist(), scale=sd.tolist(), coef=w.tolist(), intercept=yb, alpha=float(a))


def fit_linear(x: np.ndarray, y: np.ndarray) -> dict:
    b, a = np.polyfit(x[:, 0], y, 1)
    return dict(slope=float(b), intercept=float(a))


def fit(cand: Candidate, train: pd.DataFrame, session_type: str, alphas: list[float]) -> dict | None:
    """Fit one candidate on `train` (already filtered by scope). Returns JSON-serialisable parameters or None."""
    y = train["vo2max"].to_numpy(float)
    if cand.kind == "mean_all":
        return dict(kind="mean", value=float(y.mean()), n=len(y))
    if cand.kind == "mean_type":
        sub = train[train["session_type"] == session_type]
        v = sub["vo2max"].mean() if len(sub) else y.mean()
        return dict(kind="mean", value=float(v), n=int(len(sub) if len(sub) else len(y)))
    X = train[list(cand.features)].to_numpy(float)
    if cand.kind == "ridge":
        if len(y) < 4:
            return None
        p = fit_ridge(X, y, alphas)
        p.update(kind="ridge", features=list(cand.features), n=len(y))
        return p
    if cand.kind == "linear":
        if len(y) < 3:
            return None
        p = fit_linear(X, y)
        p.update(kind="linear", features=list(cand.features), n=len(y))
        return p
    raise ValueError(cand.kind)


def predict(params: dict, row: dict | pd.Series) -> float:
    if params["kind"] == "mean":
        return params["value"]
    x = np.array([row[f] for f in params["features"]], float)
    if params["kind"] == "ridge":
        z = (x - np.array(params["mean"])) / np.array(params["scale"])
        return float(params["intercept"] + z @ np.array(params["coef"]))
    return float(params["intercept"] + params["slope"] * x[0])


def training_set(cand: Candidate, df: pd.DataFrame, session_type: str) -> pd.DataFrame:
    if cand.scope == "within":
        return df[df["session_type"] == session_type]
    return df
