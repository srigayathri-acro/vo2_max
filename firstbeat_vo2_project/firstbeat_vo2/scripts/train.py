"""Train + cross-validate + test the four Firstbeat-style VO2 models.

  python scripts/train.py            # full run
  python scripts/train.py --quick    # fewer networks / folds (smoke test)
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold
from src import config as C
from src.cpet_loader import find_cpet_files
from src.dataset import build_table
from src.model import PctVO2Net, Vo2Estimator
from src.metrics import scores, by_intensity


def londeree(hr_pct):                      # linear steady-state baseline shown in the paper (Fig. 3)
    return np.clip((1.408 * hr_pct * 100 - 45.1) / 100, 0, 1.2)


def fit_fold(cols, Xtr, ytr, n_ens):
    return PctVO2Net(cols, n_ens=n_ens).fit(Xtr, ytr)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    n_ens, folds = (2, 3) if a.quick else (C.N_ENSEMBLE, C.CV_FOLDS)
    C.OUT_DIR.mkdir(exist_ok=True); C.MODEL_DIR.mkdir(exist_ok=True)
    t0 = time.time()
    tr_files, ho_files = find_cpet_files(C.TRAIN_DIRS), find_cpet_files(C.HOLDOUT_DIR)
    print(f"train tests: {len(tr_files)} | holdout tests: {len(ho_files)}")
    tr, tr_info = build_table(tr_files, step=2)
    ho, ho_info = build_table(ho_files, step=1)
    tr_info.to_csv(C.OUT_DIR / "train_subjects.csv", index=False)
    print(f"rows train={len(tr)} holdout={len(ho)}  ({time.time()-t0:.0f}s)")

    # ---------- 1) subject-grouped cross-validation (no athlete is in train and test together)
    gkf = GroupKFold(n_splits=folds)
    splits = list(gkf.split(tr, groups=tr["subject"]))
    oof = {v: np.zeros(len(tr)) for v in C.VARIANTS}
    for v, cols in C.VARIANTS.items():
        nets = Parallel(n_jobs=-1)(delayed(fit_fold)(cols, tr.iloc[a_][cols], tr["pct"].values[a_], n_ens)
                                   for a_, _ in splits)
        for net, (_, b_) in zip(nets, splits):
            oof[v][b_] = net.predict_pct(tr.iloc[b_])
        print(f"CV done {v} ({time.time()-t0:.0f}s)")
    oof["Linear HR (Londeree)"] = londeree(tr["hr_pct"].values)

    def report(df, preds, title):
        rows = {}
        for v, p in preds.items():
            rows[v] = scores(df["vo2"].values, p * df["vo2max"].values)
        t = pd.DataFrame(rows).T
        base = t.loc["VO2_HR", "MAE"]
        t["accuracy_gain_vs_HR_only_%"] = 100 * (base - t["MAE"]) / base
        print(f"\n=== {title} ===\n{t.round(3).to_string()}")
        return t

    cv_tab = report(tr, oof, "Subject-grouped CV (Table 2 analogue)")
    cv_tab.to_csv(C.OUT_DIR / "cv_metrics.csv")

    # ---------- 2) final fit on ALL training tests
    final = {}
    for v, cols in C.VARIANTS.items():
        final[v] = PctVO2Net(cols, n_ens=n_ens).fit(tr[cols], tr["pct"].values)
    est = Vo2Estimator(final); est.save(C.MODEL_DIR / "vo2_models.joblib")

    # ---------- 3) independent labelled test (holdout_400m lab CPETs)
    hp = {v: final[v].predict_pct(ho) for v in C.VARIANTS}
    hp["Linear HR (Londeree)"] = londeree(ho["hr_pct"].values)
    ho_tab = report(ho, hp, "Hold-out test (unseen athletes, 400 m)")
    ho_tab.to_csv(C.OUT_DIR / "holdout_metrics.csv")

    # per-intensity error (paper Fig. 5) + per-subject table
    best = C.DEFAULT_VARIANT
    bi = {v: by_intensity(ho["vo2"].values, hp[v] * ho["vo2max"].values, ho["pct"].values) for v in C.VARIANTS}
    json.dump(bi, open(C.OUT_DIR / "holdout_by_intensity.json", "w"), indent=1)
    ps = []
    for s, g in ho.groupby("subject"):
        m = scores(g["vo2"], hp[best][g.index] * g["vo2max"])
        ps.append(dict(subject=s, vo2max=g["vo2max"].iloc[0], **m))
    pd.DataFrame(ps).to_csv(C.OUT_DIR / "holdout_per_subject.csv", index=False)

    # ---------- plots
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for v in C.VARIANTS:
        r = pd.DataFrame(bi[v]); ax[0].plot(r["bin"], r["MAE"], marker="o", label=v); ax[1].plot(r["bin"], r["pct_error"], marker="o", label=v)
    ax[0].set_ylabel("MAE (ml/kg/min)"); ax[1].set_ylabel("%-error"); [a_.set_xlabel("%VO2max") for a_ in ax]; ax[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(C.OUT_DIR / "error_by_intensity.png", dpi=130); plt.close()
    s0 = ho["subject"].unique()[0]; g = ho[ho["subject"] == s0]
    plt.figure(figsize=(10, 4)); plt.plot(g["t"], g["vo2"], "k", label="measured (cart)")
    for v in ("VO2_HR", best):
        plt.plot(g["t"], hp[v][g.index] * g["vo2max"], label=v)
    plt.legend(); plt.xlabel("s"); plt.ylabel("VO2 ml/kg/min"); plt.title(s0[:50]); plt.tight_layout()
    plt.savefig(C.OUT_DIR / "holdout_example.png", dpi=130); plt.close()
    print(f"\nmodels -> {C.MODEL_DIR/'vo2_models.joblib'} | total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
