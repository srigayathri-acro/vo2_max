#!/usr/bin/env python
"""Athlete-level LOSO validation of Design 1, Design 2, anthropometric and mean baselines + sensitivity + plots."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from _common import ConfigError, init
from src.calibration import athlete_class_table, fit_design1
from src.config import out_dir
from src.metrics import metrics_table, paired_rmse_diff_ci, regression_metrics
from src.plots import (bland_altman, class_distribution, example_timeseries, per_class_pulse_vs_vo2, scatter_pred_vs_measured)
from src.report import build_results_md
from src.validation import per_class_loso_metrics, run_loso

METHODS = {"Design 1 (primary: lab eq + calibration)": "pred_d1", "Design 1, scale only (c)": "d1_class_p1",
           "Design 1, scale+offset (c,d)": "d1_class_p2", "Design 1, power (c,p)": "d1_class_ppw",
           "Design 1, time-weighted": "d1_time_ppw", "Design 2 (direct, class mean)": "d2_class",
           "Design 2 (direct, time-weighted)": "d2_time", "Anthropometrics only": "anthro", "Predict the mean": "mean_baseline"}


def main() -> None:
    cfg, labels, lab_win, lab_summ, ath, excl, links = init("LOSO validation")
    names = cfg["classes"]["names"]
    out = out_dir(cfg, "validation")
    plots = out_dir(cfg, "validation", "plots")
    reps, seed = cfg["validation"]["bootstrap_reps"], cfg["validation"]["seed"]
    if len(excl):
        excl.to_csv(out / "athlete_exclusions.csv", index=False)
        print("EXCLUDED ATHLETES:\n", excl.to_string(index=False))
    r = run_loso(ath, lab_win, lab_summ, cfg, links)
    res = r.per_athlete
    for k in ("pred_d1", "pred_d2", "anthro", "mean_baseline"):
        res[f"err_{k}"] = res[k] - res["target"]
    res.to_csv(out / "loso_per_athlete.csv", index=False)
    r.folds.to_csv(out / "loso_folds.csv", index=False)
    mt = metrics_table(res, "target", METHODS, reps, seed)
    mt.to_csv(out / "loso_metrics.csv", index=False)
    per_class_loso_metrics(res, names).to_csv(out / "loso_class_metrics.csv", index=False)

    # paired bootstrap: does Design 1 / 2 beat the baselines?
    cmp = []
    for a_name, a in (("Design 1 (primary)", "pred_d1"), ("Design 2", "pred_d2")):
        for b_name, b in (("Predict the mean", "mean_baseline"), ("Anthropometrics only", "anthro")):
            d, lo, hi = paired_rmse_diff_ci(res["target"], res[a], res[b], reps, seed)
            cmp.append(dict(method=a_name, versus=b_name, rmse_diff=d, ci_low=lo, ci_high=hi, beats=bool(hi < 0)))
    pd.DataFrame(cmp).to_csv(out / "loso_vs_baselines.csv", index=False)

    # sensitivity: remove RMS-scale outlier and/or label-discrepant athlete (reported, not hidden)
    sens = []
    for label_, drop in (("all 10 athletes", []), ("without Mithra M R (RMS scale x11)", ["Mithra M R"]),
                         ("without Manoj Kumar S (label vs CPET -14)", ["Manoj Kumar S"]),
                         ("without both", ["Mithra M R", "Manoj Kumar S"])):
        sub = [a for a in ath if a.person not in drop]
        rr = run_loso(sub, lab_win, lab_summ, cfg, links).per_athlete
        row = dict(scenario=label_, n=len(sub))
        for nm, col in (("D1", "pred_d1"), ("D2", "pred_d2"), ("anthro", "anthro"), ("mean", "mean_baseline")):
            m = regression_metrics(rr["target"], rr[col])
            row[f"{nm}_rmse"], row[f"{nm}_r"] = m["rmse"], m["pearson_r"]
        sens.append(row)
    pd.DataFrame(sens).to_csv(out / "sensitivity.csv", index=False)

    # does the athlete-level pulse carry ANY signal? (descriptive, all athletes, n=10 - no model involved)
    rng = np.random.default_rng(seed)
    d1all = fit_design1(ath, lab_win, lab_summ, cfg, rng)
    rows, pts = [], []
    for a in ath:
        t = athlete_class_table(a.windows, d1all.thr, cfg["classes"]["min_windows_per_class"])
        for q in t.itertuples():
            pts.append(dict(person=a.person, cls=int(q.cls), x=q.x, y=a.label))
        rows.append(dict(person=a.person, overall_pulse=a.windows["pulse"].mean(), mean_hr=a.windows["hr"].mean(), mean_rms=a.windows["rms"].mean(),
                         label=a.label, rest_hr=a.rest_hr, hr_max=a.hr_max))
    pts = pd.DataFrame(pts)
    ad = pd.DataFrame(rows)
    sig = []
    for nm, g in [("overall mean pulse", ad.assign(x=ad.overall_pulse)), ("mean HR", ad.assign(x=ad.mean_hr)), ("resting HR (readiness)", ad.assign(x=ad.rest_hr)),
                  ("observed HRmax", ad.assign(x=ad.hr_max))] + [(f"pulse in {names[k]}", pts[pts.cls == k].rename(columns={"y": "label"})) for k in range(len(names))]:
        g = g.dropna(subset=["x", "label"])
        if len(g) >= 4:
            pr, pp = stats.pearsonr(g["x"], g["label"])
            sr, sp = stats.spearmanr(g["x"], g["label"])
            sig.append(dict(predictor=nm, n=len(g), pearson_r=pr, pearson_p=pp, spearman_rho=sr, spearman_p=sp))
    pd.DataFrame(sig).to_csv(out / "signal_check.csv", index=False)

    # plots
    cols = {"Design 1": "pred_d1", "Design 2": "pred_d2", "Anthropometrics": "anthro", "Mean": "mean_baseline"}
    scatter_pred_vs_measured(res, cols, plots / "scatter_pred_vs_measured.png")
    bland_altman(res, cols, plots / "bland_altman.png")
    from src.calibration import fit_lab_stage
    ls = fit_lab_stage(lab_win, lab_summ, cfg)
    per_class_pulse_vs_vo2(pts, ls.points, names, plots / "per_class_pulse_vs_vo2max.png")
    class_distribution(ath, d1all.thr, names, plots / "class_distribution_per_athlete.png")
    ex = next((a for a in ath if a.person == "Ajay D"), ath[0])
    example_timeseries(ex, d1all.thr, names, plots / "example_athlete_timeseries.png")

    js = dict(methods=mt.set_index("method")[["n", "bias", "mae", "mae_pct", "rmse", "rmse_pct", "pearson_r", "r2", "loa_low", "loa_high"]].to_dict("index"),
              vs_baselines=cmp, sensitivity=sens, signal_check=sig, rms_thresholds_all_data=list(d1all.thr))
    (out / "metrics.json").write_text(json.dumps(js, indent=2, default=float))
    pd.set_option("display.width", 220)
    print(res[["person", "target", "pred_d1", "pred_d2", "anthro", "mean_baseline", "err_pred_d1", "err_pred_d2", "err_anthro"]].round(1).to_string(index=False))
    print(mt[["method", "n", "bias", "mae", "mae_pct", "rmse", "rmse_pct", "pearson_r", "r2", "rmse_ci95", "pearson_r_ci95"]].round(2).to_string(index=False))
    print(pd.DataFrame(cmp).round(2).to_string(index=False))
    print(pd.DataFrame(sens).round(2).to_string(index=False))
    print(pd.DataFrame(sig).round(3).to_string(index=False))
    build_results_md(cfg)


if __name__ == "__main__":
    try:
        main()
    except ConfigError as e:
        raise SystemExit(f"CONFIG ERROR: {e}")
