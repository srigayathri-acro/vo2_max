"""Neural-network %VO2max model (white paper Fig. 1): features -> %VO2max ; VO2 = %VO2max x VO2max."""
from __future__ import annotations
import joblib
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from . import config as C
from .features import build_features


class PctVO2Net:
    def __init__(self, cols, n_ens=C.N_ENSEMBLE, seed=C.RANDOM_STATE):
        self.cols, self.n_ens, self.seed = list(cols), n_ens, seed

    def fit(self, X, y):
        self.scaler = StandardScaler().fit(X[self.cols])
        Z = self.scaler.transform(X[self.cols])
        self.nets = []
        for k in range(self.n_ens):
            net = MLPRegressor(random_state=self.seed + k, **C.NN)
            self.nets.append(net.fit(Z, y))
        return self

    def predict_pct(self, X):
        Z = self.scaler.transform(X[self.cols])
        return np.clip(np.mean([n.predict(Z) for n in self.nets], axis=0), 0.0, 1.2)


class Vo2Estimator:
    """Bundle of the four paper variants + metadata; used for offline and real-time inference."""
    def __init__(self, nets: dict):
        self.nets = nets

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)

    def estimate(self, hr, hrmax, vo2max, variant=C.DEFAULT_VARIANT, resp_bpm=None):
        F = build_features(hr, hrmax, resp_bpm)
        return self.nets[variant].predict_pct(F) * vo2max


from sklearn.ensemble import HistGradientBoostingRegressor


class HGBL1Pct:
    """Gradient boosting trained with an L1 (absolute error) loss, weighted by VO2max so the loss is MAE in ml/kg/min."""
    def __init__(self, cols, seed=C.RANDOM_STATE):
        self.cols, self.seed = list(cols), seed

    def fit(self, X, y_pct, w=None):
        self.m = HistGradientBoostingRegressor(loss="absolute_error", max_depth=4, learning_rate=0.05, max_iter=300,
                                               l2_regularization=1.0, min_samples_leaf=60, random_state=self.seed)
        self.m.fit(X[self.cols], y_pct, sample_weight=w)
        return self

    def predict_pct(self, X):
        return np.clip(self.m.predict(X[self.cols]), 0.0, 1.2)


class AvgPct:
    def __init__(self, members): self.members = members
    def predict_pct(self, X): return np.mean([m.predict_pct(X) for m in self.members], axis=0)
