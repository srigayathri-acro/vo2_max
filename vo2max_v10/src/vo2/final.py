"""Fit the selected model per session type on ALL athletes and save/load it as JSON."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import models as M


def fit_final(df: pd.DataFrame, cands: list[M.Candidate], selection: dict, long: pd.DataFrame, cfg: dict) -> dict:
    byname = {c.name: c for c in cands}
    out = {"version": 2, "label": "VO2max (mL/kg/min), source=" + cfg["cpet"]["vo2max_source"],
           "n_athletes": int(len(df)), "use_anthropometrics": bool(cfg["use_anthropometrics"]), "session_types": {}}
    for st, s in selection.items():
        c = byname[s["candidate"]]
        tr = M.training_set(c, df, st)
        params = M.fit(c, tr, st, cfg["model"]["ridge_alphas"])
        res = long[(long["session_type"] == st) & (long["candidate"] == s["candidate"])]["err"].to_numpy(float)
        feats = params.get("features", [])
        rng = {f: [float(tr[f].min()), float(tr[f].max())] for f in feats}
        out["session_types"][st] = dict(candidate=c.name, params=params, loao_mae=s["loao_mae"],
                                        baseline_mean_loao_mae=s["baseline_mae"], loao_errors=res.tolist(),
                                        train_feature_range=rng, train_vo2max_range=[float(tr["vo2max"].min()), float(tr["vo2max"].max())],
                                        n_train=int(len(tr)))
    return out


def save_model(model: dict, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(model, indent=2), encoding="utf-8")


def load_model(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def predict_with(model: dict, session_type: str, feats: dict) -> dict:
    if session_type not in model["session_types"]:
        raise KeyError(f"No model for session_type '{session_type}'. Available: {list(model['session_types'])}")
    m = model["session_types"][session_type]
    pred = M.predict(m["params"], feats)
    warn = []
    for f, (lo, hi) in m["train_feature_range"].items():
        v = feats[f]
        span = hi - lo
        if v < lo - 0.25 * span or v > hi + 0.25 * span:
            warn.append(f"{f}={v:.2f} is outside the training range [{lo:.2f}, {hi:.2f}] -> extrapolation")
    err = np.array(m["loao_errors"])
    return dict(candidate=m["candidate"], prediction=pred, loao_mae=m["loao_mae"],
                interval_80=[pred - float(np.quantile(np.abs(err), 0.8)), pred + float(np.quantile(np.abs(err), 0.8))],
                is_group_average=m["params"]["kind"] == "mean", warnings=warn)
