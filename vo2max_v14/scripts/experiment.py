"""v14 step 2: honest search for the most accurate setup. Every score is leave-one-athlete-out (LOAO); where a model or
equation is CHOSEN, the choice is made inside each fold (nested), so the score is what a new athlete would see."""
from __future__ import annotations
import itertools, json, logging, pickle, sys, time, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from vo2.config import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / f"experiment_{time.strftime('%Y%m%d_%H%M%S')}.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger()
cfg = load_config()
labels = pd.read_csv(ROOT / "output" / "labels.csv")


# ---------------- features ----------------
def feats(w: pd.DataFrame) -> dict:
    H, R = w.hr.to_numpy(float), w.rms.to_numpy(float)
    m = (R > 50) & (R < 700)
    d = dict(hours=len(w) * 10 / 3600, n_fit=int(m.sum()))
    if m.sum() < 30:
        return d
    s, a = np.polyfit(R[m], H[m], 1)
    hub = HuberRegressor().fit(R[m, None] / 100, H[m])
    bins = np.arange(50, 701, 50); mid, med = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        k = (R >= lo) & (R < hi)
        if k.sum() >= 10: mid.append((lo + hi) / 2); med.append(np.median(H[k]))
    sb = np.polyfit(mid, med, 1)[0] if len(mid) >= 3 else np.nan
    hr_rest, hr_max = np.percentile(H, 2), np.percentile(H, 99.5)
    hrr = (H - hr_rest) / max(hr_max - hr_rest, 1)
    band = (hrr >= .5) & (hrr < .8) & (R > 20)
    d.update(slope=s, a=a, slope_huber=hub.coef_[0] / 100, slope_binned=sb,
             hr_at_100=a + 100 * s, hr_at_300=a + 300 * s,
             hr_rest=hr_rest, hr_p10=np.percentile(H, 10), hr_p50=np.percentile(H, 50), hr_max=hr_max,
             hr_reserve=hr_max - hr_rest, uth=15.3 * hr_max / hr_rest,
             pulse=np.median(R[band] / H[band]) if band.sum() > 10 else np.nan,
             rms_p50=np.median(R[m]), rms_p90=np.percentile(R[m], 90),
             frac_hr_gt_160=float(np.mean(H > 160)), corr_hr_rms=float(np.corrcoef(R[m], H[m])[0, 1]))
    return d


def table(days: float | None, min_h: float = 15.0) -> pd.DataFrame:
    rows = []
    for _, L in labels.iterrows():
        w = pickle.loads((cfg["_cache_dir"] / f"{L.athlete.replace(' ', '_')}.pkl").read_bytes())
        used = "all"
        if days is not None and np.isfinite(L.cpet_epoch) and L.type != "ramp_test":
            k = (w.t >= L.cpet_epoch - days * 86400) & (w.t <= L.cpet_epoch + days * 86400)
            if k.sum() * 10 / 3600 >= min_h:
                w, used = w[k], f"+-{days:g} d"
            else:                                   # not enough data near the test: take the closest min_h hours
                o = np.argsort(np.abs(w.t.to_numpy() - L.cpet_epoch))[: int(min_h * 360)]
                w, used = w.iloc[np.sort(o)], f"closest {min_h:g} h"
        f = feats(w)
        bmi = L.weight_kg / (L.height_cm / 100) ** 2
        rows.append(dict(athlete=L.athlete, type=L.type, label=L.label, vo2max=L.vo2max, bmi=bmi, age=L.age,
                         sex_f=float(L.sex == "F"), weight_kg=L.weight_kg, height_cm=L.height_cm, ramp=float(L.type == "ramp_test"),
                         data_used=used, **f))
    return pd.DataFrame(rows)


# ---------------- models ----------------
class Lin:
    def __init__(self, f, alpha=0.0): self.f, self.alpha = list(f), alpha
    def fit(self, d):
        X = d[self.f].to_numpy(float); y = d.vo2max.to_numpy(float)
        self.mu, self.sd = X.mean(0), np.where(X.std(0) == 0, 1, X.std(0)); Z = (X - self.mu) / self.sd
        self.w = np.linalg.solve(Z.T @ Z + (self.alpha * len(y) + 1e-9) * np.eye(Z.shape[1]), Z.T @ (y - y.mean())); self.b = y.mean(); return self
    def predict(self, d): return self.b + ((d[self.f].to_numpy(float) - self.mu) / self.sd) @ self.w
    def desc(self):
        c = self.w / self.sd; return f"VO2max = {self.b - c @ self.mu:.3f} " + " ".join(f"{x:+.4f} x {n}" for x, n in zip(c, self.f))


class Mean:
    f = []
    def fit(self, d): self.m = d.vo2max.mean(); return self
    def predict(self, d): return np.full(len(d), self.m)
    def desc(self): return f"VO2max = {self.m:.2f} (group mean)"


class Sk:
    def __init__(self, f, make, tag): self.f, self.make, self.tag = list(f), make, tag
    def fit(self, d):
        self.med = d[self.f].median(); self.m = self.make().fit(d[self.f].fillna(self.med).to_numpy(float), d.vo2max.to_numpy(float)); return self
    def predict(self, d): return self.m.predict(d[self.f].fillna(self.med).to_numpy(float))
    def desc(self): return f"{self.tag} on {self.f}"
    def __getstate__(self): s = dict(self.__dict__); s.pop("make", None); return s


def loo_mae(make, d):
    e = [make().fit(d.drop(d.index[i])).predict(d.iloc[[i]])[0] - d.vo2max.iloc[i] for i in range(len(d))]
    return float(np.mean(np.abs(e)))


class AutoEq:
    """Nested: picks the best 1- or 2-feature linear equation (from `pool`) by inner LOO on its own training data."""
    def __init__(self, pool, kmax=2, alpha=0.0): self.pool, self.kmax, self.alpha = list(pool), kmax, alpha
    def fit(self, d):
        best = (np.inf, None)
        for k in range(1, self.kmax + 1):
            for c in itertools.combinations(self.pool, k):
                if d[list(c)].isna().any().any(): continue
                s = loo_mae(lambda: Lin(c, self.alpha), d)
                if s < best[0]: best = (s, c)
        self.f = list(best[1]); self.m = Lin(self.f, self.alpha).fit(d); return self
    def predict(self, d): return self.m.predict(d)
    def desc(self): return self.m.desc()


HR = ["slope", "slope_huber", "slope_binned", "hr_at_100", "hr_at_300", "hr_rest", "hr_p10", "hr_p50", "hr_max",
      "hr_reserve", "uth", "pulse", "rms_p50", "frac_hr_gt_160", "corr_hr_rms"]
AN = ["bmi", "age", "sex_f", "weight_kg", "height_cm"]


def candidates():
    gpr = lambda f: Sk(f, lambda: make_pipeline(StandardScaler(), GaussianProcessRegressor(ConstantKernel() * RBF(np.ones(len(f))) + WhiteKernel(), normalize_y=True, random_state=0)), "gpr")
    return {
        "mean (baseline)": lambda: Mean(),
        "v13 eq: slope": lambda: Lin(["slope"]),
        "v12 eq: bmi+slope": lambda: Lin(["bmi", "slope"]),
        "eq: slope_huber": lambda: Lin(["slope_huber"]),
        "eq: slope_binned": lambda: Lin(["slope_binned"]),
        "eq: slope+hr_rest": lambda: Lin(["slope", "hr_rest"]),
        "eq: hr_at_300": lambda: Lin(["hr_at_300"]),
        "nested auto-eq (HR only, 1-2 feats)": lambda: AutoEq(HR),
        "nested auto-eq (HR+body, 1-2 feats)": lambda: AutoEq(HR + AN),
        "nested auto-eq ridge (HR+body)": lambda: AutoEq(HR + AN, alpha=0.3),
        "ridgeCV all HR+body": lambda: Sk(HR + AN, lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 30))), "ridgeCV"),
        "extratrees HR+body": lambda: Sk(HR + AN, lambda: ExtraTreesRegressor(300, min_samples_leaf=2, random_state=0), "extratrees"),
        "gpr slope+bmi+hr_rest": lambda: gpr(["slope", "bmi", "hr_rest"]),
    }


def loao(make, d):
    rows = []
    for i in range(len(d)):
        m = make().fit(d.drop(d.index[i]))
        rows.append(float(m.predict(d.iloc[[i]])[0]))
    r = d[["athlete", "type", "label", "vo2max", "data_used"]].copy(); r["pred"] = rows; r["diff"] = r.pred - r.vo2max
    return r


def score(r):
    e = r["diff"]
    return dict(n=len(r), MAE=e.abs().mean(), RMSE=float(np.sqrt((e ** 2).mean())), bias=e.mean(), max_abs=e.abs().max(),
                within_2=(e.abs() <= 2).mean(), within_3=(e.abs() <= 3).mean(), within_5=(e.abs() <= 5).mean(),
                r=float(np.corrcoef(r.vo2max, r.pred)[0, 1]) if r.pred.std() > 0 else np.nan,
                MAE_cpet_only=r[r.label == "cpet"]["diff"].abs().mean())


t0 = time.time(); results, allpreds = [], []
tables = {}
for days in (30, 60, 120, None):
    T = table(days); tables[str(days)] = T
    T.to_csv(ROOT / "output" / f"features_days_{days}.csv", index=False)
    for setname, D in (("free_training", T[T.type == "free_training"]), ("all incl. ramp", T)):
        D = D.dropna(subset=["slope"]).reset_index(drop=True)
        for mname, make in candidates().items():
            r = loao(make, D)
            s = score(r); s.update(data_window="all data" if days is None else f"+-{days} d of CPET", train_set=setname, model=mname)
            results.append(s); allpreds.append(r.assign(data_window=s["data_window"], train_set=setname, model=mname))
            log.info("%-18s %-15s %-38s MAE %.2f  within5 %.0f%%  (cpet-only MAE %.2f)", s["data_window"], setname, mname, s["MAE"], 100 * s["within_5"], s["MAE_cpet_only"])
S = pd.DataFrame(results)
S = S[["data_window", "train_set", "model", "n", "MAE", "RMSE", "bias", "max_abs", "within_2", "within_3", "within_5", "r", "MAE_cpet_only"]]
S.sort_values("MAE").to_csv(ROOT / "output" / "experiment_summary.csv", index=False)
pd.concat(allpreds).round(3).to_csv(ROOT / "output" / "experiment_predictions.csv", index=False)
pd.set_option("display.width", 250)
log.info("TOP 25:\n%s", S.sort_values("MAE").head(25).round(3).to_string(index=False))
log.info("done in %.0f s", time.time() - t0)
