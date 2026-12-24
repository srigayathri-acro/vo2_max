#!/usr/bin/env python
"""Hold-out (lab stage) on holdout_400m/ + paired accelerometer/CPET diagnostic."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from _common import ConfigError, init
from src.calibration import fit_lab_stage, paired_diagnostic
from src.config import out_dir
from src.metrics import bootstrap_ci, regression_metrics
from src.plots import paired_plot
from src.report import build_results_md
from src.validation import predict_lab_tests


def main() -> None:
    cfg, labels, lab_win, lab_summ, _, _, _ = init("Hold-out evaluation", need_wearable=False)
    out = out_dir(cfg, "holdout")
    hold = lab_summ[lab_summ["set"] == "holdout"]
    if hold.empty:
        raise SystemExit("No hold-out tests found (paths.holdout in config.yaml).")
    stage = fit_lab_stage(lab_win, lab_summ, cfg)
    tr_groups = set(lab_summ[lab_summ["set"].isin(["cpet_train", "balke"])]["group"])
    overlap = hold[hold["group"].isin(tr_groups)]["test_id"].tolist()
    pred = predict_lab_tests(stage, lab_win, lab_summ, list(hold["test_id"]), cfg)
    pred["error_class"] = pred["pred_class"] - pred["measured"]
    pred["error_time"] = pred["pred_time"] - pred["measured"]
    pred.to_csv(out / "holdout_per_test.csv", index=False)
    rows = []
    for nm, d in (("all hold-out tests", pred), ("peak RER >= 1.10 only", pred[~pred["flagged"]])):
        for agg, col in (("class mean", "pred_class"), ("time weighted", "pred_time")):
            m = regression_metrics(d["measured"], d[col])
            ci = bootstrap_ci(d["measured"], d[col], cfg["validation"]["bootstrap_reps"], cfg["validation"]["seed"])
            rows.append(dict(subset=nm, aggregation=agg, **m, rmse_ci95="%.2f..%.2f" % ci["rmse"]))
    hm = pd.DataFrame(rows)
    hm.to_csv(out / "holdout_metrics.csv", index=False)
    # mean baseline for the same tests (mean of lab training VO2max)
    base = lab_summ[lab_summ["set"].isin(["cpet_train", "balke"]) & (lab_summ["exclude_reason"].fillna("") == "")]["vo2max_ml_kg_min"].mean()
    mb = regression_metrics(pred["measured"], np.full(len(pred), base))
    # paired diagnostic
    summ, tabs = paired_diagnostic(cfg, lab_summ)
    pd.DataFrame(summ).to_csv(out / "paired_diagnostic.csv", index=False)
    for t in tabs:
        t.to_csv(out / f"paired_{t['person'].iloc[0].replace(' ', '_')}.csv", index=False)
        paired_plot(t, out / f"paired_{t['person'].iloc[0].replace(' ', '_')}.png",
                    f"Paired test: {t['person'].iloc[0]} (RMS vs VO2 during CPET)")
    (out / "holdout_notes.json").write_text(json.dumps(dict(groups_overlapping_training=overlap, mean_baseline_rmse=mb["rmse"], mean_baseline_value=float(base)), indent=2))
    pd.set_option("display.width", 220)
    print("Hold-out persons also present in lab training (same DOB):", overlap or "none")
    print(pred[["test_id", "measured", "pred_class", "pred_time", "error_class", "rer_peak", "flagged"]].round(2).to_string(index=False))
    print(hm.round(2).drop(columns=["n"]).to_string(index=False))
    print("mean-of-training baseline RMSE on hold-out:", round(mb["rmse"], 2))
    print("\nPAIRED DIAGNOSTIC:\n", pd.DataFrame(summ).round(3).T.to_string() if summ else "none found")
    build_results_md(cfg)


if __name__ == "__main__":
    try:
        main()
    except ConfigError as e:
        raise SystemExit(f"CONFIG ERROR: {e}")
