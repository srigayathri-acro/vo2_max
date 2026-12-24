"""VO2max from age, sex, height, weight (+ optional data-derived HRmax). Chosen by leave-one-out CV in train_v3.py."""
import joblib, numpy as np, pandas as pd


class Vo2maxModel:
    def __init__(self, model, cols, name, loo_mae, loo_rmse, loo_r):
        self.model, self.cols, self.name, self.loo_mae, self.loo_rmse, self.loo_r = model, list(cols), name, loo_mae, loo_rmse, loo_r

    @staticmethod
    def row(sex, age, height_cm, weight_kg, hrmax=np.nan):
        return pd.DataFrame([dict(sex=float(str(sex).upper().startswith("M")), age=age, height=height_cm, weight=weight_kg,
                                  bmi=weight_kg / (height_cm / 100) ** 2, hrmax=hrmax)])

    def predict(self, sex, age, height_cm, weight_kg, hrmax=np.nan) -> float:
        return float(self.model.predict(self.row(sex, age, height_cm, weight_kg, hrmax)[self.cols])[0])

    def save(self, p): joblib.dump(self, p)

    @staticmethod
    def load(p): return joblib.load(p)


class AvgReg:
    """Average of two fitted regressors (module-level so it can be pickled)."""
    def __init__(self, a, b): self.a, self.b = a, b
    def predict(self, X): return (self.a.predict(X) + self.b.predict(X)) / 2
