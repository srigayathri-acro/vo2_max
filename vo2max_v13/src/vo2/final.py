from __future__ import annotations
import json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from .evaluate import loao, summarise
from .models import AutoEqModel, EqModel, candidates
from .features import HR_ONLY


def run_benchmark(table: pd.DataFrame, cfg: dict, nested: bool = True, use_anthro: bool = True):
    cands = candidates(cfg, use_anthro)
    if nested:
        pool = HR_ONLY + (["bmi", "age", "sex_f", "weight_kg", "height_cm", "ramp"] if use_anthro else ["ramp"])
        cands["eq_auto_nested"] = AutoEqModel(pool, cfg["model"]["ridge_alpha"])
    preds, rows = {}, []
    for name, m in cands.items():
        r = loao(m, table); preds[name] = r
        rows.append(dict(model=name, **summarise(r, cfg["model"]["within_ci"])))
    return pd.DataFrame(rows).sort_values("mae").reset_index(drop=True), preds, cands


def pick_final(summary: pd.DataFrame, cands: dict, tol: float = 0.15) -> str:
    """Lowest LOAO MAE; among models within `tol` of the best, prefer the simplest (fewest inputs). Nested auto-search is a
    benchmark only (its equation changes per fold) and is never shipped."""
    s = summary[summary["model"] != "eq_auto_nested"]
    best = s["mae"].min()
    near = s[s["mae"] <= best + tol]["model"].tolist()
    return sorted(near, key=lambda n: (len(getattr(cands[n], "feats", [])) + (5 if n.startswith("et_") else 0), n))[0]


def save_model(model, table: pd.DataFrame, loao_res: pd.DataFrame, cfg: dict, path: Path):
    model.fit(table)
    q = float(np.quantile(loao_res["err"].abs(), cfg["model"]["interval_quantile"]))
    meta = dict(name=model.name, feats=getattr(model, "feats", []), equation=model.equation(), interval_halfwidth=q,
                loao_mae=float(loao_res["err"].abs().mean()), trained_on=table["athlete"].tolist())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(dict(model=model, meta=meta), f)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_model(path: Path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["model"], d["meta"]
