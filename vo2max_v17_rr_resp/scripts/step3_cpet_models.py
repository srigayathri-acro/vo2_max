"""Step 3: on 75 lab CPET tests, does breathing rate (Rf) add to HR for (a) real-time VO2 and (b) VO2max?
Grouped 10-fold CV by subject (a person never in train and test). Also fits Rf <- HR model used when no breathing signal exists."""
import pickle, json, re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vo2_framework_with_breath_rate"))

P = Path(__file__).resolve().parents[1]
tests = pickle.load(open(P / "cache" / "_cpet.pkl", "rb"))
rows, per = [], []
for c in tests:
    subj = re.sub(r"^[\d,mH ]+m?\s|\s\d{8}.*$", "", Path(c.file).stem).strip().lower()
    d = c.df.copy(); d = d[(d.hr > 40) & (d.hr < 230) & (d.vo2_kg > 2)]
    d["rf"] = d.rf.where((d.rf > 4) & (d.rf < 80))
    d = d.set_index(pd.to_timedelta(d.t, unit="s")).sort_index()[~d.set_index(pd.to_timedelta(d.t, unit="s")).index.duplicated()]
    g = d[["hr", "rf", "vo2_kg"]].resample("5s").mean().interpolate(limit=6).rolling(6, min_periods=3).median().dropna()
    if len(g) < 60 or not np.isfinite(c.vo2max_label) or not np.isfinite(c.age): continue
    hrmax_age = 208 - 0.7 * c.age
    hr_rest = g.hr.rolling(6).mean().min(); rf_rest = g.rf.iloc[:12].median()
    g = g.assign(subj=subj, test=c.file, age=c.age, sex=c.sex, weight=c.weight, height=c.height, bmi=c.weight / (c.height / 100) ** 2,
                 hr_rest=hr_rest, hrmax_age=hrmax_age, hr_pct=g.hr / hrmax_age, hrr=(g.hr - hr_rest) / (hrmax_age - hr_rest),
                 rf_rest=rf_rest, rf_rel=g.rf / rf_rest, vo2max=c.vo2max_label)
    rows.append(g)
D = pd.concat(rows).reset_index(drop=True)
print("tests", D.test.nunique(), "subjects", D.subj.nunique(), "rows", len(D), "VO2max range", D.groupby("test").vo2max.first().describe().round(1).to_dict())
BASE = ["hr", "hr_pct", "hrr", "hr_rest", "age", "sex", "weight", "height"]
SETS = {"HR-only": BASE, "HR+Rf": BASE + ["rf", "rf_rest", "rf_rel"]}
gkf = GroupKFold(10)
hgb = lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0)

# (a) real-time VO2(t)
res, oof = {}, {}
for k, f in SETS.items():
    p = np.zeros(len(D))
    for tr, te in gkf.split(D, groups=D.subj): p[te] = hgb().fit(D.loc[tr, f], D.vo2_kg[tr]).predict(D.loc[te, f])
    oof[k] = p; e = p - D.vo2_kg
    res[k] = dict(RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(abs(e))), R2=float(1 - np.sum(e ** 2) / np.sum((D.vo2_kg - D.vo2_kg.mean()) ** 2)))
print("real-time VO2(t), grouped CV:", json.dumps({k: {m: round(v, 2) for m, v in r.items()} for k, r in res.items()}))

# (b) VO2max per test: submax points only (HRR <= 0.80, what a field session gives), extrapolate predicted VO2 vs HR to age-predicted HRmax
def vo2max_from(sub, pcol):
    s = sub[sub.hrr.between(0.2, 0.8)]
    if len(s) < 10: return np.nan
    b, a = np.polyfit(s.hr, s[pcol], 1); return a + b * sub.hrmax_age.iloc[0]
T = D.groupby("test").first()[["subj", "vo2max", "age", "sex", "bmi", "weight", "height", "hr_rest", "rf_rest", "hrmax_age"]]
for k in SETS:
    D["_p"] = oof[k]; T[f"extrap_{k}"] = D.groupby("test").apply(lambda s: vo2max_from(s, "_p"))
# direct per-test regression on submax features (Huber), HR-only vs +Rf
def subfeat(s):
    s = s[s.hrr.between(0.2, 0.8)]
    out = dict(hr_slope_rf=np.nan, rf_at_hrr60=np.nan)
    if s.rf.notna().sum() > 10:
        b, a = np.polyfit(s.hrr, s.rf.fillna(s.rf.median()), 1); out.update(hr_slope_rf=b, rf_at_hrr60=a + b * 0.6)
    return pd.Series(out)
T = T.join(D.groupby("test").apply(subfeat))
FT = {"HR-only": ["age", "sex", "bmi", "hr_rest"], "HR+Rf": ["age", "sex", "bmi", "hr_rest", "rf_rest", "rf_at_hrr60", "hr_slope_rf"]}
T = T.dropna(subset=FT["HR+Rf"])
for k, f in FT.items():
    p = np.zeros(len(T))
    for tr, te in GroupKFold(10).split(T, groups=T.subj):
        p[te] = make_pipeline(StandardScaler(), HuberRegressor(max_iter=3000)).fit(T.iloc[tr][f], T.vo2max.iloc[tr]).predict(T.iloc[te][f])
    T[f"direct_{k}"] = p
T["mean_baseline"] = T.vo2max.mean()
M = []
for col in [c for c in T.columns if c.startswith(("extrap_", "direct_", "mean_"))]:
    e = (T[col] - T.vo2max).dropna()
    M.append(dict(method=col, n=len(e), MAE=round(e.abs().mean(), 2), RMSE=round(np.sqrt((e ** 2).mean()), 2), bias=round(e.mean(), 2),
                  r=round(np.corrcoef(T.loc[e.index, col], T.vo2max[e.index])[0, 1], 2) if T[col].nunique() > 1 else np.nan))
M = pd.DataFrame(M); print(M.to_string(index=False))
M.to_csv(P / "output" / "cpet_vo2max_cv.csv", index=False); T.round(2).to_csv(P / "output" / "cpet_per_test.csv")
pd.DataFrame(res).T.round(3).to_csv(P / "output" / "cpet_realtime_vo2_cv.csv")

# final models (all data) for deployment
final = {k: hgb().fit(D[f], D.vo2_kg) for k, f in SETS.items()}
rf_model = hgb().fit(D.dropna(subset=["rf"])[["hrr", "hr_pct", "age", "sex", "rf_rest"]], D.dropna(subset=["rf"]).rf)  # Rf imputer
joblib.dump(dict(vo2_models=final, features=SETS, rf_imputer=rf_model, rf_imputer_features=["hrr", "hr_pct", "age", "sex", "rf_rest"],
                 vo2max_direct={k: make_pipeline(StandardScaler(), HuberRegressor(max_iter=3000)).fit(T[f], T.vo2max) for k, f in FT.items()},
                 vo2max_direct_features=FT), P / "cache" / "_models.joblib")
D.to_pickle(P / "cache" / "_cpet_grid.pkl")
