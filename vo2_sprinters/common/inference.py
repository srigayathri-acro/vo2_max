"""Load a saved model and turn an HR(+RMS) time series into a VO2 curve + VO2max."""
import joblib
import numpy as np
import pandas as pd

from . import features


def load_artifact(path):
    return joblib.load(path)


def _predict_rel(art, X):
    """Base model prediction (+ optional per-sport residual correction)."""
    if art.get("type") == "sport":
        base = art["base"]
        return base["model"].predict(X[base["features"]]) + art["residual_model"].predict(X[art["features"]])
    return art["model"].predict(X[art["features"]])


def predict_curve(art, df, profile):
    """df: columns t, hr[, rms]. Returns DataFrame t, hr, [rms], vo2_rel (mL/kg/min), vo2_abs (mL/min)."""
    mode = art["mode"]
    f = features.build_features(df, profile, mode)
    out = pd.DataFrame({"t": f["t"], "hr": f["hr"]})
    if mode == "hr_rms":
        out["rms"] = f["rms"]
    ok = f[art["features"]].notna().all(axis=1).values
    rel = np.full(len(f), np.nan)
    if ok.any():
        rel[ok] = _predict_rel(art, f.loc[ok])
    lo, hi = art["vo2_rel_range"]
    rel = np.clip(rel, 0.8 * lo, 1.15 * hi)            # keep predictions inside a physiologically sane band
    out["vo2_rel"] = rel
    out["vo2_abs"] = rel * float(profile["weight_kg"])
    return out


def summarize(curve, profile):
    """VO2max estimate = peak 30 s moving average of the predicted curve."""
    w = float(profile["weight_kg"])
    abs_max = features.vo2max_from_curve(curve["t"], curve["vo2_abs"])
    return {"vo2max_ml_kg_min": abs_max / w, "vo2max_ml_min": abs_max,
            "hr_peak_observed": float(np.nanmax(curve["hr"])) if len(curve) else float("nan")}


def vo2max_at_hrmax(art, profile, hrmax):
    """Second VO2max method: the HR->VO2 relationship evaluated at the athlete's maximum HR
    (HR held constant for 2 min so all window features equal HRmax). Returns mL/kg/min."""
    t = np.arange(0, 121, 3.0)
    f = features.build_features(pd.DataFrame({"t": t, "hr": float(hrmax)}), profile, "hr")
    rel = float(_predict_rel(art, f.iloc[[-1]])[0])
    lo, hi = art["vo2_rel_range"]
    return float(np.clip(rel, 0.8 * lo, 1.15 * hi))
