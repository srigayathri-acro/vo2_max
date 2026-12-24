"""Athlete-level models. Every model: fit(table) -> self, predict(table) -> ndarray. Tables hold one row per athlete."""
from __future__ import annotations
import itertools
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor


class MeanModel:
    def __init__(self, by_cohort=False):
        self.by_cohort, self.name = by_cohort, ("mean_same_session_type" if by_cohort else "mean_all")
        self.feats = ["ramp"] if by_cohort else []

    def fit(self, d):
        self.m = d["vo2max"].mean()
        self.mc = {k: g["vo2max"].mean() for k, g in d.groupby("ramp")} if self.by_cohort else {}
        return self

    def predict(self, d):
        if not self.by_cohort:
            return np.full(len(d), self.m)
        return np.array([self.mc.get(r, self.m) for r in d["ramp"]])

    def equation(self):
        return "VO2max = group mean"


class EqModel:
    """VO2max = intercept + sum(coef_i * feature_i), fitted by (near-)least-squares on standardised inputs."""

    def __init__(self, feats, alpha=1e-6, name=None):
        self.feats, self.alpha = list(feats), alpha
        self.name = name or "eq_" + "_".join(self.feats)

    def fit(self, d):
        X = d[self.feats].to_numpy(float)
        self.mu, self.sd = X.mean(0), np.where(X.std(0) == 0, 1, X.std(0))
        Z, y = (X - self.mu) / self.sd, d["vo2max"].to_numpy(float)
        ym = y.mean()
        self.w = np.linalg.solve(Z.T @ Z + self.alpha * len(y) * np.eye(Z.shape[1]), Z.T @ (y - ym))
        self.coef = self.w / self.sd
        self.icpt = float(ym - self.coef @ self.mu)
        return self

    def predict(self, d):
        return self.icpt + d[self.feats].to_numpy(float) @ self.coef

    def equation(self):
        t = " ".join(f"{c:+.4f} x {f}" for c, f in zip(self.coef, self.feats))
        return f"VO2max = {self.icpt:.3f} {t}"


class ETModel:
    def __init__(self, feats, trees=400, leaf=2, seed=42, name="et_athlete"):
        self.feats, self.trees, self.leaf, self.seed, self.name = list(feats), trees, leaf, seed, name

    def fit(self, d):
        self.m = ExtraTreesRegressor(self.trees, min_samples_leaf=self.leaf, max_features=1.0, random_state=self.seed)
        self.m.fit(d[self.feats].to_numpy(float), d["vo2max"].to_numpy(float))
        return self

    def predict(self, d):
        return self.m.predict(d[self.feats].to_numpy(float))

    def equation(self):
        return f"ExtraTrees({self.trees} trees) on {self.feats}"


def candidates(cfg: dict, use_anthro: bool = True) -> dict:
    a, m = cfg["model"]["ridge_alpha"], cfg["model"]
    c = {"mean_all": MeanModel(False), "mean_same_session_type": MeanModel(True),
         "eq_slope": EqModel(["slope"], a), "eq_pulse": EqModel(["pulse"], a),
         "eq_rms_hrr": EqModel(["rms_hrr"], a), "eq_uth": EqModel(["uth"], a),
         "eq_slope_pulse": EqModel(["slope", "pulse"], a),
         "et_hr_rms_only": ETModel(["slope", "hr_rest", "hr_max", "pulse", "rms_hrr"], m["et_trees"], m["et_min_leaf"], m["seed"], "et_hr_rms_only")}
    if use_anthro:
        c.update({"eq_bmi": EqModel(["bmi"], a), "eq_bmi_slope": EqModel(["bmi", "slope"], a),
                  "eq_bmi_pulse": EqModel(["bmi", "pulse"], a),
                  "et_hr_rms_anthro": ETModel(["slope", "hr_rest", "hr_max", "pulse", "rms_hrr", "bmi"], m["et_trees"], m["et_min_leaf"], m["seed"], "et_hr_rms_anthro")})
    return c


def _loo_mae(Z, y, alpha):
    n = len(y); e = np.empty(n)
    for i in range(n):
        k = np.arange(n) != i
        mu, sd = Z[k].mean(0), np.where(Z[k].std(0) == 0, 1, Z[k].std(0))
        A = (Z[k] - mu) / sd; ym = y[k].mean()
        w = np.linalg.solve(A.T @ A + alpha * k.sum() * np.eye(A.shape[1]), A.T @ (y[k] - ym))
        e[i] = ym + ((Z[i] - mu) / sd) @ w - y[i]
    return np.abs(e).mean()


class AutoEqModel:
    """Searches every 1- and 2-feature equation by inner leave-one-out and keeps the best. Evaluate ONLY inside an outer LOAO."""

    def __init__(self, pool, alpha=1e-6, kmax=2, name="eq_auto_nested"):
        self.pool, self.alpha, self.kmax, self.name = list(pool), alpha, kmax, name

    def fit(self, d):
        X, y = d[self.pool].to_numpy(float), d["vo2max"].to_numpy(float)
        best = (1e9, None)
        for k in range(1, self.kmax + 1):
            for idx in itertools.combinations(range(len(self.pool)), k):
                m = _loo_mae(X[:, idx], y, self.alpha)
                if m < best[0]:
                    best = (m, idx)
        self.feats = [self.pool[i] for i in best[1]]
        self.inner = best[0]
        self.eq = EqModel(self.feats, self.alpha).fit(d)
        return self

    def predict(self, d):
        return self.eq.predict(d)

    def equation(self):
        return self.eq.equation()
