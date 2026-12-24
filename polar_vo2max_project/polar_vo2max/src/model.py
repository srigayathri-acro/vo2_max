"""Polar-style non-exercise VO2max network.

Inputs : sex, age, height, activity level, resting HR, (HRV) -- weight is NOT an input
Target : ABSOLUTE VO2max (L/min); relative VO2max (ml/kg/min) = L/min * 1000 / weight
(white paper: 'body weight was used for the calculation of relative VO2max').
"""
import joblib, numpy as np, pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from . import config as C


def design(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame({"sex": (df["sex"].astype(str).str.upper().str[0] == "M").astype(float),
                      "age": df["age"], "height_cm": df["height_cm"], "activity_level": df.get("activity_level"),
                      "rest_hr": df["rest_hr"], "hrv_log_rmssd": df.get("hrv_log_rmssd")})
    return X[C.FEATURES_ALL]


def usable_features(X: pd.DataFrame, min_valid=0.8):
    """Drop inputs that are missing/constant in the training data (e.g. activity level not filled in yet)."""
    return [c for c in X.columns if X[c].notna().mean() >= min_valid and X[c].nunique() > 1]


class PolarNet:
    def __init__(self, cols, n_ens=C.N_ENSEMBLE, hidden=(8,), alpha=1e-2, seed=C.RANDOM_STATE):
        self.cols, self.n_ens, self.hidden, self.alpha, self.seed = list(cols), n_ens, hidden, alpha, seed

    def fit(self, X, y_Lmin):
        self.fill = X[self.cols].median()
        Z = X[self.cols].fillna(self.fill)
        self.sx = StandardScaler().fit(Z); self.ym, self.ys = float(np.mean(y_Lmin)), float(np.std(y_Lmin))
        Zs, ys = self.sx.transform(Z), (np.asarray(y_Lmin) - self.ym) / self.ys
        self.nets = [MLPRegressor(hidden_layer_sizes=self.hidden, activation="tanh", alpha=self.alpha, max_iter=3000,
                                  random_state=self.seed + k).fit(Zs, ys) for k in range(self.n_ens)]
        return self

    def predict_Lmin(self, X):
        Zs = self.sx.transform(X[self.cols].fillna(self.fill))
        return np.mean([n.predict(Zs) for n in self.nets], axis=0) * self.ys + self.ym

    def predict_relative(self, X, weight_kg):
        return self.predict_Lmin(X) * 1000.0 / np.asarray(weight_kg)

    def save(self, p): joblib.dump(self, p)

    @staticmethod
    def load(p): return joblib.load(p)
