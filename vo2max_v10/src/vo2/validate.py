"""Leave-one-athlete-out (LOAO) validation: the ONLY accuracy number that means anything with this few athletes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import models as M


def loao(df: pd.DataFrame, cands: list[M.Candidate], cfg: dict) -> pd.DataFrame:
    """Predict every athlete from a model that never saw that athlete (features, label, alpha - everything refit)."""
    rows = []
    alphas = cfg["model"]["ridge_alphas"]
    for i in range(len(df)):
        held = df.iloc[i]
        train = df.drop(df.index[i])
        for c in cands:
            if c.only_types and held["session_type"] not in c.only_types:
                continue
            tr = M.training_set(c, train, held["session_type"])
            p = M.fit(c, tr, held["session_type"], alphas)
            if p is None:
                continue
            pred = M.predict(p, held)
            rows.append(dict(athlete=held["athlete"], session_type=held["session_type"], candidate=c.name,
                             y=float(held["vo2max"]), pred=pred, err=pred - float(held["vo2max"])))
    return pd.DataFrame(rows)


def metrics(g: pd.DataFrame, within=(2, 3, 5)) -> dict:
    e = g["err"].to_numpy(float)
    out = dict(n=len(e), mae=float(np.mean(np.abs(e))), rmse=float(np.sqrt(np.mean(e ** 2))), bias=float(np.mean(e)),
               max_abs_err=float(np.max(np.abs(e))))
    out["pearson_r"] = float(np.corrcoef(g["pred"], g["y"])[0, 1]) if len(g) >= 3 and g["pred"].std() > 1e-9 else float("nan")
    for k in within:
        out[f"within_{k}"] = float(np.mean(np.abs(e) <= k))
    return out


def summary(long: pd.DataFrame, cfg: dict, by_type: bool = True) -> pd.DataFrame:
    w = cfg["model"]["within_ci"]
    rows = []
    for cand, g in long.groupby("candidate"):
        rows.append(dict(candidate=cand, group="all athletes", **metrics(g, w)))
        if by_type:
            for st, gg in g.groupby("session_type"):
                rows.append(dict(candidate=cand, group=st, **metrics(gg, w)))
    return pd.DataFrame(rows)


def select_best(long: pd.DataFrame, df: pd.DataFrame, cands: list[M.Candidate], allow_anthro: bool) -> dict:
    """Per session type: the eligible candidate with the lowest LOAO MAE among those evaluated on every athlete of that type."""
    order = {c.name: k for k, c in enumerate(cands)}
    elig = {c.name for c in cands if allow_anthro or not c.needs_anthro}
    sel = {}
    for st, d in df.groupby("session_type"):
        best = None
        for cand, g in long[long["session_type"] == st].groupby("candidate"):
            if cand not in elig or len(g) != len(d):
                continue
            mae = g["err"].abs().mean()
            key = (round(mae, 6), order[cand])
            if best is None or key < best[0]:
                best = (key, cand, float(mae))
        base = long[(long["session_type"] == st) & (long["candidate"] == "mean_same_type")]
        sel[st] = dict(candidate=best[1], loao_mae=best[2], n=len(d),
                       baseline_mae=float(base["err"].abs().mean()) if len(base) else float("nan"))
    return sel


def ramp_threshold_sensitivity(wins: dict, df: pd.DataFrame, cfg: dict, thresholds=(100, 150, 250, 300, 400, 450, 500)) -> pd.DataFrame:
    """The ramp threshold was chosen after looking at 4 athletes -> show how much the result depends on it."""
    d = df[df["session_type"] == "ramp_test"].reset_index(drop=True)
    step = cfg["windowing"]["step_s"]
    rows = []
    for thr in thresholds:
        x = np.array([(wins[a]["rms"].to_numpy() >= thr).sum() * step / 60 for a in d["athlete"]])
        y = d["vo2max"].to_numpy()
        err = []
        for i in range(len(d)):
            m = np.arange(len(d)) != i
            b, a = np.polyfit(x[m], y[m], 1)
            err.append(a + b * x[i] - y[i])
        rows.append(dict(rms_threshold=thr, loao_mae=float(np.mean(np.abs(err))), loao_max_abs_err=float(np.max(np.abs(err))),
                         pearson_r_with_vo2max=float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 else float("nan")))
    return pd.DataFrame(rows)
