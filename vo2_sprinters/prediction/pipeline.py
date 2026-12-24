"""Whole pipeline for one athlete's session(s):  HR+RMS -> reliable segments -> VO2 (HR->VO2 model) -> VO2max.

process_session(...) returns per-sample table + summary. Shared by predict_batch.py and validate_on_wearable.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config
from common import features, inference
from segmentation import segmenter


def process_session(base_art, df, profile, rms_ref=None, hr_max_obs=None, rms_hr_art=None):
    """df: t, hr, rms (rms may be missing -> nothing can be 'reliable', but VO2 from HR is still produced).
    Output columns: t, hr, rms, hr_hat, hr_steady, rms_steady, coherent, reliable, segment_id,
                    vo2_rel, vo2_abs (HR->VO2 at every sample), vo2_from_rms (RMS->HR->VO2, if models allow)"""
    d = df.sort_values("t").reset_index(drop=True)
    if "rms" not in d.columns:
        d["rms"] = np.nan
    g = segmenter.segment_session(d[["t", "hr", "rms"]], profile, rms_ref, rms_hr_art)
    curve = inference.predict_curve(base_art, d[["t", "hr"]], profile)
    out = g.copy()
    out["vo2_rel"], out["vo2_abs"] = curve["vo2_rel"].values, curve["vo2_abs"].values

    out["vo2_from_rms"] = np.nan                    # chain RMS -> expected HR -> VO2 (works without an HR sensor)
    if rms_hr_art is not None and rms_ref:
        X = features.build_rms_hr_features(d[["t", "rms"]], profile, rms_ref)
        ok = X[rms_hr_art["features"]].notna().all(axis=1).values
        hh = np.full(len(d), np.nan)
        if ok.any():
            hh[ok] = rms_hr_art["model"].predict(X.loc[ok, rms_hr_art["features"]])
        chain = inference.predict_curve(base_art, pd.DataFrame({"t": d["t"], "hr": hh}), profile)
        out["vo2_from_rms"] = chain["vo2_rel"].values
    return out


def summarize(out, base_art, profile, hr_max_obs=None):
    w = float(profile["weight_kg"])
    rel = out["reliable"].values
    v_rel = np.where(rel, out["vo2_abs"].values, np.nan)
    peak_rel = features.vo2max_from_curve(out["t"], v_rel, min_periods=5) / w
    hrmax = hr_max_obs if hr_max_obs else float(np.nanpercentile(out["hr"], 99))
    at_hrmax = inference.vo2max_at_hrmax(base_art, profile, hrmax)
    dt = out["t"].diff().clip(upper=config.MAX_FILL_GAP_S).fillna(0)
    return {"reliable_share_%": float(100 * dt[rel].sum() / max(dt.sum(), 1)),
            "n_segments": int(out.loc[rel, "segment_id"].nunique()),
            "vo2_mean_reliable_ml_kg_min": float(np.nanmean(out.loc[rel, "vo2_rel"])) if rel.any() else float("nan"),
            "vo2max_peak_reliable_ml_kg_min": peak_rel,
            "vo2max_at_hrmax_ml_kg_min": at_hrmax,
            "hrmax_used_bpm": hrmax}
