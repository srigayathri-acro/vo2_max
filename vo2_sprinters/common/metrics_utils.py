"""Regression metrics used everywhere."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    n = len(y_true)
    if n < 2:
        return {"n": int(n)}
    err = y_pred - y_true
    rel = np.abs(err) / np.maximum(np.abs(y_true), 1e-9)
    return {
        "n": int(n),
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MAPE_%": float(np.mean(rel) * 100),
        "Bias": float(err.mean()),
        "Within_10%": float(np.mean(rel <= 0.10) * 100),
    }
