import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    err = p - y
    return {
        "n": int(len(y)),
        "R2": round(float(r2_score(y, p)), 3),
        "RMSE": round(float(mean_squared_error(y, p) ** 0.5), 2),
        "MAE": round(float(mean_absolute_error(y, p)), 2),
        "MAPE_%": round(float(np.mean(np.abs(err) / np.maximum(np.abs(y), 1e-6)) * 100), 1),
        "bias": round(float(err.mean()), 2),
        "LoA_95": [round(float(err.mean() - 1.96 * err.std()), 2), round(float(err.mean() + 1.96 * err.std()), 2)],
        "pearson_r": round(float(np.corrcoef(y, p)[0, 1]), 3) if len(y) > 2 else None,
    }
