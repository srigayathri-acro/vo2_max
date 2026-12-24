"""Train + validate the Polar-style VO2max network (run build_dataset.py first).
Validation mirrors the white paper: held-out subjects, correlation r, mean % error, share of errors < 0.5 L/min,
95th-percentile error.  Here: leave-one-out CV on the training tests + an independent hold-out (holdout_400m)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import RidgeCV
from joblib import Parallel, delayed
from src import config as C
from src.model import PolarNet, design, usable_features
from src.fitness_class import fitness_class


def paper_metrics(y_true_rel, y_pred_rel, y_true_L, y_pred_L):
    e = y_pred_rel - y_true_rel
    return dict(n=len(e), r=float(np.corrcoef(y_true_rel, y_pred_rel)[0, 1]),
                mean_abs_pct_error=float(100 * np.mean(np.abs(e) / y_true_rel)), MAE_ml_kg_min=float(np.abs(e).mean()),
                bias_ml_kg_min=float(e.mean()), RMSE=float(np.sqrt((e ** 2).mean())),
                pct_within_0p5_Lmin=float(100 * np.mean(np.abs(y_pred_L - y_true_L) < 0.5)),
                p95_abs_error=float(np.percentile(np.abs(e), 95)))


def loo(X, y, w, cols, kind):
    def one(i):
        tr = np.arange(len(X)) != i
        if kind == "nn":
            return PolarNet(cols, n_ens=5).fit(X[tr], y[tr]).predict_Lmin(X.iloc[[i]])[0]
        Z = X[cols].fillna(X[cols][tr].median()); m, s = Z[tr].mean(), Z[tr].std().replace(0, 1)
        return RidgeCV(alphas=np.logspace(-2, 2, 20)).fit(((Z - m) / s)[tr], y[tr]).predict(((Z - m) / s).iloc[[i]])[0]
    return np.array(Parallel(n_jobs=-1)(delayed(one)(i) for i in range(len(X))))


def main():
    T = pd.read_csv(C.OUT_DIR / "subjects_table.csv")
    tr, ho = T[T.group == "train"].reset_index(drop=True), T[T.group == "holdout"].reset_index(drop=True)
    Xtr, Xho = design(tr), design(ho)
    cols = usable_features(Xtr)
    print("inputs used:", cols, "| dropped:", [c for c in C.FEATURES_ALL if c not in cols])
    ytr, wtr = tr["vo2max_Lmin"].values, tr["weight_kg"].values
    res, preds = {}, {}
    sets = {"A. sex+age+height only": [c for c in ["sex", "age", "height_cm"] if c in cols],
            "B. + resting HR (Polar-like)": cols}
    for name, cc in sets.items():
        for kind in ("nn", "ridge"):
            p = loo(Xtr, ytr, wtr, cc, kind); preds[(name, kind)] = p
            res[f"LOO | {name} | {kind}"] = paper_metrics(tr["vo2max_kgmin"].values, p * 1000 / wtr, ytr, p)
    # final network on all training tests -> independent hold-out
    net = PolarNet(cols).fit(Xtr, ytr); net.save(C.MODEL_DIR / "polar_net.joblib")
    PolarNet([c for c in cols if c != "rest_hr"]).fit(Xtr, ytr).save(C.MODEL_DIR / "polar_net_nohr.joblib")
    ph = net.predict_Lmin(Xho)
    res["HOLDOUT | final NN"] = paper_metrics(ho["vo2max_kgmin"].values, ph * 1000 / ho["weight_kg"].values, ho["vo2max_Lmin"].values, ph)
    # naive baseline: always predict the training mean (ml/kg/min)
    base = np.full(len(ho), tr["vo2max_kgmin"].mean())
    res["HOLDOUT | baseline (training mean)"] = paper_metrics(ho["vo2max_kgmin"].values, base, ho["vo2max_Lmin"].values, base * ho["weight_kg"].values / 1000)
    R = pd.DataFrame(res).T; print(R.round(3).to_string())
    R.to_csv(C.OUT_DIR / "validation_metrics.csv")
    # per-test hold-out table incl. fitness class
    out = ho[["subject", "sex", "age", "weight_kg", "rest_hr", "vo2max_kgmin"]].copy()
    out["pred_kgmin"] = ph * 1000 / ho["weight_kg"].values
    out["class_true"] = [fitness_class(v, a, s) for v, a, s in zip(out.vo2max_kgmin, out.age, out.sex)]
    out["class_pred"] = [fitness_class(v, a, s) for v, a, s in zip(out.pred_kgmin, out.age, out.sex)]
    out.round(2).to_csv(C.OUT_DIR / "holdout_predictions.csv", index=False)
    print("fitness-class exact match:", (out.class_true == out.class_pred).mean().round(2), "| within +-1:", ((out.class_true - out.class_pred).abs() <= 1).mean().round(2))
    k = ("B. + resting HR (Polar-like)", "nn"); p = preds[k] * 1000 / wtr
    plt.figure(figsize=(4.8, 4.5)); plt.scatter(tr["vo2max_kgmin"], p, s=14); lim = [20, 72]; plt.plot(lim, lim, "k--")
    plt.xlabel("lab VO2max (ml/kg/min)"); plt.ylabel("predicted (LOO)"); plt.tight_layout(); plt.savefig(C.OUT_DIR / "loo_scatter.png", dpi=130)


if __name__ == "__main__":
    main()
