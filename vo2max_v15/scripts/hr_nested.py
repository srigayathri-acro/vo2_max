"""v15-HR step 2: fully nested LOAO (Huber, trained on CPET labels; setup picked inside each fold) for HR-input models."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
F = pd.read_csv("output/features_hr.csv").set_index("athlete")
for c in ("hrr60", "onset_rate"): F[c + "_f"] = F[c].fillna(F[c].median())
N = list(F.index); CP = set(F[F.label == "cpet"].index); y = F.vo2max
S = {"bmi+slope (current v15)": ["bmi", "slope"], "bmi+slope_norm": ["bmi", "slope_norm"],
     "bmi+slope+rest HR": ["bmi", "slope", "hr_rest_in"], "bmi+slope+max HR": ["bmi", "slope", "hr_max_in"],
     "bmi+slope+max HR+rest HR": ["bmi", "slope", "hr_max_in", "hr_rest_in"], "bmi+slope+Uth(max/rest)": ["bmi", "slope", "uth_in"],
     "bmi+rel_hr_300": ["bmi", "rel_hr_300"], "bmi+slope+rel_hr_300": ["bmi", "slope", "rel_hr_300"],
     "bmi+slope_norm+rest HR": ["bmi", "slope_norm", "hr_rest_in"], "bmi+slope+HR recovery": ["bmi", "slope", "hrr60_f"],
     "bmi+slope+HR onset": ["bmi", "slope", "onset_rate_f"]}
def fit(f, tr): return make_pipeline(StandardScaler(), HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=2000)).fit(F.loc[tr, f], y[tr])
def loo(f, names):
    p = {}
    for i in names:
        p[i] = float(fit(f, [a for a in names if a != i and a in CP]).predict(F.loc[[i], f])[0])
    return p
def mae(p, names): return np.mean([abs(p[a] - y[a]) for a in names])
fixed = {k: loo(f, N) for k, f in S.items()}
for k in sorted(fixed, key=lambda k: mae(fixed[k], N)):
    print(f"fixed {k:28s} MAE all {mae(fixed[k], N):.2f}  cpet {mae(fixed[k], sorted(CP)):.2f}", flush=True)
pred, ch = {}, {}
for i in N:
    rest = [a for a in N if a != i]
    b = min(S, key=lambda k: mae(loo(S[k], rest), rest))
    pred[i] = float(fit(S[b], [a for a in rest if a in CP]).predict(F.loc[[i], S[b]])[0]); ch[i] = b
    print("nested", i, round(pred[i], 1), b, flush=True)
r = pd.DataFrame(dict(athlete=N, vo2max=y[N].values, pred=[pred[a] for a in N], choice=[ch[a] for a in N], label=F.loc[N, "label"].values, type=F.loc[N, "type"].values))
r["diff"] = r.pred - r.vo2max; r.to_csv("output/hr_nested_predictions.csv", index=False)
for g, x in (("ALL", r), ("CPET", r[r.label == "cpet"])):
    e = x["diff"]; print(g, "MAE %.2f RMSD %.2f within5 %.0f%%" % (e.abs().mean(), np.sqrt((e ** 2).mean()), 100 * (e.abs() <= 5).mean()))
