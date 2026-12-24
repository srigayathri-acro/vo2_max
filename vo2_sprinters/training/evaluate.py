"""Evaluate a saved model on ANY folder of CPET Excel files (never trains).

    python training/evaluate.py --data-dir data/holdout_400m --model models/base_sprint_hr_vo2.joblib
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from common import dataset, features, inference
from common.metrics_utils import regression_metrics


def evaluate_table(art, D, tag):
    """D: table from dataset.table_from_items (has features, vo2_rel, athlete_id, file...)."""
    f = D[art["features"]]
    if art.get("type") == "sport":
        pred = inference._predict_rel(art, D)
    else:
        pred = art["model"].predict(f)
    D = D.assign(pred_rel=pred, pred_abs=pred * D["weight"].values)
    curve = {
        "VO2_rel_mL_kg_min": regression_metrics(D["vo2_rel"], D["pred_rel"]),
        "VO2_abs_mL_min": regression_metrics(D["vo2_abs"], D["pred_abs"]),
    }
    rows = []
    for fname, g in D.groupby("file", sort=False):
        w = g["weight"].iloc[0]
        meas_peak = features.vo2max_from_curve(g["t"], g["vo2_abs_raw"]) / w
        pred_peak = features.vo2max_from_curve(g["t"], g["pred_abs"]) / w
        prof = {"age": g["age"].iloc[0], "sex": "M" if g["sex"].iloc[0] > 0.5 else "F",
                "height_cm": g["height"].iloc[0], "weight_kg": w}
        at_hrmax = (float("nan") if art.get("skip_hrmax") else
                    inference.vo2max_at_hrmax(art, prof, float(np.nanpercentile(g["hr"], 99))))
        gm = regression_metrics(g["vo2_rel"], g["pred_rel"])
        rows.append({"file": fname, "athlete": g["athlete_id"].iloc[0], "lab_vo2max": g["lab_vo2max_rel"].iloc[0],
                     "measured_peak30": meas_peak, "predicted_vo2max": pred_peak, "vo2max_at_hrmax": at_hrmax,
                     "curve_R2": gm.get("R2", np.nan), "curve_RMSE": gm.get("RMSE", np.nan), "curve_MAE": gm.get("MAE", np.nan)})
    T = pd.DataFrame(rows)
    ref = "lab_vo2max" if T["lab_vo2max"].notna().all() else "measured_peak30"
    T["vo2max_abs_err"] = (T["predicted_vo2max"] - T[ref]).abs()
    T["vo2max_pct_err"] = T["vo2max_abs_err"] / T[ref] * 100
    T["at_hrmax_abs_err"] = (T["vo2max_at_hrmax"] - T[ref]).abs()
    out = {"set": tag, "n_tests": int(len(T)), "curve": curve,
           "VO2max_vs_" + ref + "_method_peak_of_curve": regression_metrics(T[ref], T["predicted_vo2max"]),
           "VO2max_vs_" + ref + "_method_curve_at_HRmax": (regression_metrics(T[ref], T["vo2max_at_hrmax"])
                                                           if T["vo2max_at_hrmax"].notna().all() else None),
           "VO2max_baseline_predict_mean": regression_metrics(T[ref], np.full(len(T), T[ref].mean()))}
    return out, T, D


def plot_set(D, T, path, title):
    files = list(D["file"].unique())
    n = len(files)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.2 * rows), squeeze=False)
    for ax, fname in zip(axes.ravel(), files):
        g = D[D["file"] == fname]
        ax.plot(g["t"], g["vo2_rel"], lw=1, label="measured (smoothed)")
        ax.plot(g["t"], g["pred_rel"], lw=1, label="predicted (HR+profile)")
        ax.set_title(g["athlete_id"].iloc[0], fontsize=9)
        ax.set_xlabel("s"); ax.set_ylabel("VO2 mL/kg/min")
    axes.ravel()[0].legend(fontsize=7)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default="eval")
    a = ap.parse_args()
    art = inference.load_artifact(a.model)
    D = dataset.load_cpet_table(a.data_dir, art["mode"])
    res, T, D = evaluate_table(art, D, a.data_dir)
    T.round(2).to_csv(config.OUT_DIR / f"{a.name}_per_test.csv", index=False)
    with open(config.OUT_DIR / f"{a.name}_metrics.json", "w") as fh:
        json.dump(res, fh, indent=2, default=float)
    plot_set(D, T, config.OUT_DIR / f"{a.name}_curves.png", a.name)
    print(T.round(2).to_string(index=False))
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
