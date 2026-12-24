"""Simple, low-parameter models: one-predictor linear regression per class, anthropometric ridge, mean baseline."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ClassFit:
    a: float
    b: float
    n: int
    r: float
    rmse_fit: float
    ok: bool


def fit_line(x: np.ndarray, y: np.ndarray, method: str = "ols", alpha: float = 1.0, min_points: int = 4) -> ClassFit:
    """y = a + b x. 'ols' or 'ridge' (L2 on the slope, x is centred; alpha is added to Sxx)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < min_points or np.std(x) == 0:
        return ClassFit(a=float(np.mean(y)) if n else np.nan, b=0.0, n=n, r=np.nan, rmse_fit=np.nan, ok=False)
    xm, ym = x.mean(), y.mean()
    sxx = float(np.sum((x - xm) ** 2))
    b = float(np.sum((x - xm) * (y - ym)) / (sxx + (alpha if method == "ridge" else 0.0)))
    a = float(ym - b * xm)
    res = y - (a + b * x)
    r = float(np.corrcoef(x, y)[0, 1]) if np.std(y) > 0 else np.nan
    return ClassFit(a=a, b=b, n=n, r=r, rmse_fit=float(np.sqrt(np.mean(res ** 2))), ok=True)


class PerClassLinear:
    """One simple linear regression per class: target = a_k + b_k * pulse_index."""

    def __init__(self, method: str = "ols", alpha: float = 1.0, min_points: int = 4):
        self.method, self.alpha, self.min_points = method, alpha, min_points
        self.fits: dict[int, ClassFit] = {}

    def fit(self, points: pd.DataFrame, cls_col: str, x_col: str, y_col: str) -> "PerClassLinear":
        self.fits = {}
        for k, g in points.groupby(cls_col):
            self.fits[int(k)] = fit_line(g[x_col].to_numpy(), g[y_col].to_numpy(), self.method, self.alpha, self.min_points)
        return self

    def usable(self, k: int) -> bool:
        return k in self.fits and self.fits[k].ok

    def predict(self, x: np.ndarray, k: int) -> np.ndarray:
        f = self.fits.get(k)
        if f is None or not f.ok:
            return np.full(np.shape(x), np.nan)
        return f.a + f.b * np.asarray(x, float)

    def table(self, names: list[str]) -> pd.DataFrame:
        return pd.DataFrame([dict(cls=names[k] if k < len(names) else k, a=f.a, b=f.b, n=f.n, r=f.r, rmse_fit=f.rmse_fit, usable=f.ok)
                             for k, f in sorted(self.fits.items())])

    def to_dict(self) -> dict:
        return {str(k): vars(f) for k, f in self.fits.items()}

    @classmethod
    def from_dict(cls, d: dict, method: str = "ols") -> "PerClassLinear":
        m = cls(method=method)
        m.fits = {int(k): ClassFit(**v) for k, v in d.items()}
        return m


class AnthroModel:
    """Ridge regression on standardised anthropometrics (age, sex, weight, height). Strongly regularised: n is ~9."""

    def __init__(self, features: list[str], alpha: float = 3.0):
        self.features, self.alpha = features, alpha
        self.mu = self.sd = self.coef = None
        self.intercept = np.nan

    def fit(self, df: pd.DataFrame, y_col: str) -> "AnthroModel":
        X = df[self.features].to_numpy(float)
        y = df[y_col].to_numpy(float)
        self.mu = np.nanmean(X, axis=0)
        self.sd = np.nanstd(X, axis=0)
        self.sd[self.sd == 0] = 1.0
        Z = np.nan_to_num((X - self.mu) / self.sd)
        ym = y.mean()
        p = Z.shape[1]
        self.coef = np.linalg.solve(Z.T @ Z + self.alpha * np.eye(p), Z.T @ (y - ym))
        self.intercept = float(ym)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        Z = np.nan_to_num((df[self.features].to_numpy(float) - self.mu) / self.sd)
        return self.intercept + Z @ self.coef


class MeanModel:
    """Predict the training mean."""

    def fit(self, y: np.ndarray) -> "MeanModel":
        self.m = float(np.nanmean(y))
        return self

    def predict(self, n: int) -> np.ndarray:
        return np.full(n, self.m)
