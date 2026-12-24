"""Train the final models.

 1) VO2(t) network  : HR-only inputs, trained on lab HR + logger-like copies of it + REAL logger/lab pairs,
                      candidates NN (MSE) / gradient boosting (MAE) / average -> best by athlete-grouped CV MAE.
 2) VO2max model    : sex, age, height, weight (+ data HRmax) -> best of several regressors by leave-one-out CV.
Reports MAE *and* RMSE everywhere. Nothing is tuned on the hold-out set.
"""
import sys, re, warnings, time
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold, LeaveOneOut, cross_val_predict
from sklearn.linear_model import RidgeCV, HuberRegressor
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src import config as C
from src.cpet_loader import find_cpet_files, load_test
from src.features import build_features
from src.degrade import logger_like
from src.model import PctVO2Net, HGBL1Pct, AvgPct, Vo2Estimator
from src.vo2max_model import Vo2maxModel, AvgReg

SIGMA = 2.0                       # bpm; logger-vs-lab HR noise measured on the paired session (MAE 2.25, SD 3.45)
mae = lambda a, b: float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))
rmse = lambda a, b: float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def rows_from(df, info, hr, src, step=2):
    F = build_features(hr, info["hrmax"])[C.HR_FEATURES + ["resp"]].copy()
    F["y"] = df["vo2"].values; F["vo2max"] = info["vo2max"]; F["pct"] = F["y"] / info["vo2max"]
    F["subject"] = info["subject"]; F["src"] = src
    return F.dropna(subset=["y"]).iloc[::step]


def build(files, rng, group, augment=True):
    out, infos = [], []
    for f in files:
        r = load_test(f); d, i = r["df"], r["info"]; infos.append(i)
        out.append(rows_from(d, i, d["hr"].values, "lab"))
        if augment:
            out.append(rows_from(d, i, logger_like(d["hr"].values, rng, SIGMA), "logger_like"))
    T = pd.concat(out, ignore_index=True); T["group"] = group
    return T, pd.DataFrame(infos)


def paired_rows(lab_files):
    out = []
    for p in sorted(C.PAIRED_DIR.glob("*.csv")):
        key = p.stem.split("__", 1)[1]
        f = next((x for x in lab_files if x.stem[:30] == key), None)
        if f is None: continue
        d = pd.read_csv(p); i = load_test(f)["info"]
        d = d.rename(columns={"vo2": "vo2"}).dropna(subset=["vo2", "logger_hr"]).reset_index(drop=True)
        out.append(rows_from(d, i, d["logger_hr"].values, "paired", step=1))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def fit_candidate(kind, T):
    w = T["vo2max"].values
    if kind == "NN":
        T = T.iloc[::2]                                   # single-CPU friendly; consecutive seconds are near-duplicates
        return PctVO2Net(C.HR_FEATURES, n_ens=2).fit(T, T["pct"].values)
    if kind == "HGB-L1": return HGBL1Pct(C.HR_FEATURES).fit(T, T["pct"].values, w)
    return AvgPct([fit_candidate("NN", T), fit_candidate("HGB-L1", T)])


def fit_all(T):
    nn, gb = fit_candidate("NN", T), fit_candidate("HGB-L1", T)
    return {"NN": nn, "HGB-L1": gb, "AVG": AvgPct([nn, gb])}


def evaluate(model, T):
    p = model.predict_pct(T) * T["vo2max"].values
    return dict(MAE=mae(p, T["y"]), RMSE=rmse(p, T["y"]), n=len(T))


def main():
    t0 = time.time(); rng = np.random.default_rng(C.RANDOM_STATE); C.OUT_DIR.mkdir(exist_ok=True); C.MODEL_DIR.mkdir(exist_ok=True)
    tr_files, ho_files = find_cpet_files(C.TRAIN_DIRS), find_cpet_files(C.HOLDOUT_DIR)
    tr, tr_info = build(tr_files, rng, "train"); ho, ho_info = build(ho_files, rng, "holdout")
    pr = paired_rows(tr_files + ho_files)
    print(f"lab tests: {len(tr_files)} train + {len(ho_files)} holdout | real logger/lab pairs: {pr['subject'].nunique() if len(pr) else 0} ({time.time()-t0:.0f}s)")
    trp = pd.concat([tr, pr], ignore_index=True) if len(pr) else tr

    # ---------- 1) VO2(t): athlete-grouped CV, candidates
    kinds = ["NN", "HGB-L1", "AVG"]; folds = list(GroupKFold(5).split(trp, groups=trp["subject"]))
    oof = {k: np.zeros(len(trp)) for k in kinds}
    for k in ("NN", "HGB-L1"):
        ms = Parallel(n_jobs=-1)(delayed(fit_candidate)(k, trp.iloc[a]) for a, _ in folds)
        for m, (_, b) in zip(ms, folds): oof[k][b] = m.predict_pct(trp.iloc[b]) * trp["vo2max"].values[b]
        print(f"CV {k} done ({time.time()-t0:.0f}s)", flush=True)
    oof["AVG"] = (oof["NN"] + oof["HGB-L1"]) / 2
    res = []
    for k in kinds:
        for s in ("lab", "logger_like"):
            m = (trp["src"] == s).values; res.append(dict(model=k, hr_signal=s, CV_MAE=mae(oof[k][m], trp.y[m]), CV_RMSE=rmse(oof[k][m], trp.y[m])))
    R = pd.DataFrame(res); print("\nVO2(t) athlete-grouped CV, true VO2max given:\n", R.round(2).to_string(index=False)); R.to_csv(C.OUT_DIR / "cv_vo2t.csv", index=False)
    best = R[R.hr_signal == "logger_like"].sort_values("CV_MAE").iloc[0]["model"]; print("selected:", best)

    # ---------- independent hold-out (trained without them)
    models = fit_all(trp); m_best = models[best]; H = []
    for s in ("lab", "logger_like"):
        e = evaluate(m_best, ho[ho.src == s]); H.append(dict(model=best, hr_signal=s, **e))
    H = pd.DataFrame(H); print("\nHold-out (8 unseen athletes):\n", H.round(2).to_string(index=False)); H.to_csv(C.OUT_DIR / "holdout_vo2t.csv", index=False)
    # real logger pair: leave that athlete out, test on his REAL logger HR
    if len(pr):
        for s in pr["subject"].unique():
            m = fit_candidate(best, trp[trp.subject != s]); e = evaluate(m, pr[pr.subject == s])
            print(f"real logger-HR session of {s[:28]} (athlete left out): MAE={e['MAE']:.2f} RMSE={e['RMSE']:.2f} (n={e['n']} s)")
    # ---------- final model on EVERYTHING (train + holdout + pairs) -> shipped
    allT = pd.concat([trp, ho], ignore_index=True); final = fit_all(allT)[best]
    Vo2Estimator({C.DEFAULT_VARIANT: final}).save(C.MODEL_DIR / "vo2_models.joblib")

    # ---------- 2) VO2max model, leave-one-out over all 75 lab tests
    I = pd.concat([tr_info, ho_info], ignore_index=True)
    D = pd.DataFrame(dict(y=I.vo2max, sex=(I.sex == "M").astype(float), age=I.age, height=I.height_cm, weight=I.weight_kg,
                          bmi=I.weight_kg / (I.height_cm / 100) ** 2, hrmax=I.hrmax)); D = D.fillna(D.median())
    base = ["sex", "age", "height", "weight", "bmi"]
    ridge = lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 2, 30)))
    cands = {"Ridge": (ridge, base), "Huber": (lambda: make_pipeline(StandardScaler(), HuberRegressor(alpha=1e-2, max_iter=500)), base),
             "SVR": (lambda: make_pipeline(StandardScaler(), SVR(C=20, epsilon=1.0)), base),
             "GBM-L1": (lambda: GradientBoostingRegressor(loss="absolute_error", n_estimators=120, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0), base),
             "Ridge+HRmax": (ridge, base + ["hrmax"]), "SVR+HRmax": (lambda: make_pipeline(StandardScaler(), SVR(C=20, epsilon=1.0)), base + ["hrmax"])}
    out = []; P = {}
    for n, (mk, cols) in cands.items():
        p = cross_val_predict(mk(), D[cols], D.y, cv=LeaveOneOut()); P[n] = p
        out.append(dict(model=n, LOO_MAE=mae(p, D.y), LOO_RMSE=rmse(p, D.y), r=float(np.corrcoef(p, D.y)[0, 1])))
    p = (P["Ridge"] + P["SVR"]) / 2; out.append(dict(model="Ridge+SVR avg", LOO_MAE=mae(p, D.y), LOO_RMSE=rmse(p, D.y), r=float(np.corrcoef(p, D.y)[0, 1])))
    V = pd.DataFrame(out).sort_values("LOO_MAE"); print("\nVO2max (ml/kg/min) leave-one-out, n=75 (SD %.1f):\n" % D.y.std(), V.round(2).to_string(index=False)); V.to_csv(C.OUT_DIR / "loo_vo2max.csv", index=False)
    bn = V.iloc[0]["model"]
    if bn == "Ridge+SVR avg":
        mdl = AvgReg(ridge().fit(D[base], D.y), cands["SVR"][0]().fit(D[base], D.y)); cols = base
    else:
        mk, cols = cands[bn]; mdl = mk().fit(D[cols], D.y)
    row = V.iloc[0]; Vo2maxModel(mdl, cols, bn, row.LOO_MAE, row.LOO_RMSE, row.r).save(C.MODEL_DIR / "vo2max_model.joblib")
    print(f"\nselected VO2max model: {bn} | models saved | total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
