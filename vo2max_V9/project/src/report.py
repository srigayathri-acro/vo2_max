"""Writes output/results.md from the CSV/JSON files produced by the scripts (numbers are never typed by hand)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import out_dir


def _rd(p: Path) -> pd.DataFrame | None:
    return pd.read_csv(p) if p.exists() else None


def _md(df: pd.DataFrame, nd: int = 2) -> str:
    return df.round(nd).to_markdown(index=False)


def build_results_md(cfg: dict) -> Path:
    v, lab, ho = out_dir(cfg, "validation"), out_dir(cfg, "lab"), out_dir(cfg, "holdout")
    L: list[str] = ["# Results (generated from the output files; do not edit by hand)", ""]
    per = _rd(v / "loso_per_athlete.csv")
    mt = _rd(v / "loso_metrics.csv")
    cmp = _rd(v / "loso_vs_baselines.csv")
    if per is not None and mt is not None:
        m = mt.set_index("method")
        mean_rmse = m.loc["Predict the mean", "rmse"]
        d1, d2, an = m.loc["Design 1 (primary: lab eq + calibration)"], m.loc["Design 2 (direct, class mean)"], m.loc["Anthropometrics only"]
        beats = cmp[cmp["beats"]] if cmp is not None else pd.DataFrame()
        L += ["## Verdict", ""]
        L.append(f"With n = {int(d1['n'])} athletes (leave-one-athlete-out), RMSE in mL/kg/min: predict-the-mean **{mean_rmse:.1f}**, "
                 f"anthropometrics only **{an['rmse']:.1f}**, Design 1 **{d1['rmse']:.1f}** (r = {d1['pearson_r']:.2f}), Design 2 **{d2['rmse']:.1f}** (r = {d2['pearson_r']:.2f}).")
        if len(beats) == 0:
            L.append("**Neither wearable design beats the predict-the-mean baseline or the anthropometric baseline** (bootstrap 95 % CI of the RMSE difference "
                     "includes 0 or is positive in every comparison). On this data the wearable HR + accelerometer-RMS pulse index does not predict VO2max.")
        else:
            L.append("Comparisons where the bootstrap 95 % CI of the RMSE difference is entirely below 0 (method better): "
                     + "; ".join(f"{r.method} vs {r.versus}" for r in beats.itertuples()) + ". Interpret with the limitations below (n = 10).")
        L += ["", "## LOSO per athlete (target = label VO2max, mL/kg/min)", "",
              _md(per[["person", "target", "pred_d1", "err_pred_d1", "pred_d2", "err_pred_d2", "anthro", "err_anthro", "mean_baseline", "err_mean_baseline"]
                      if "err_mean_baseline" in per else ["person", "target", "pred_d1", "err_pred_d1", "pred_d2", "err_pred_d2", "anthro", "err_anthro", "mean_baseline"]], 1), "",
              "## Overall LOSO metrics (bias = predicted - measured; 95 % bootstrap CI over athletes)", "",
              _md(mt[["method", "n", "bias", "mae", "mae_pct", "rmse", "rmse_pct", "pearson_r", "r2", "loa_low", "loa_high", "rmse_ci95", "pearson_r_ci95"]]), "",
              "Design 1 variants: 'scale only' = one parameter c; 'scale+offset' = c and d; 'power' = c * (RMS/HR)^p. The power variant was added AFTER the 1-parameter "
              "variant failed, so it is a post-hoc choice (and its fitted exponent is on the lower grid edge, i.e. it degenerates to ~constant prediction).", ""]
        L += ["**Reading r in LOSO tables:** a (near-)constant prediction built from the other nine labels moves opposite to the held-out label, so "
              "'predict the mean' shows r = -1 and any prediction that collapses to the training mean shows a strongly negative r. Negative r here is "
              "a leave-one-out artefact of a no-information model, not evidence of an inverse physiological relation.", ""]
        if cmp is not None:
            L += ["### Paired bootstrap of RMSE(method) - RMSE(baseline) (negative = method better)", "", _md(cmp), ""]
    for fn, title, nd in (("loso_class_metrics.csv", "Per-class LOSO metrics (each class's own equation, athlete level)", 2),
                          ("sensitivity.csv", "Sensitivity: exclusions of the two suspicious athletes (RMSE and r of LOSO predictions)", 2),
                          ("signal_check.csv", "Is there any raw signal? Correlation of athlete-level predictors with the label (n = 10, descriptive, no model)", 3)):
        d = _rd(v / fn)
        if d is not None:
            L += [f"## {title}", "", _md(d, nd), ""]
    fo = _rd(v / "loso_folds.csv")
    if fo is not None:
        L += ["## Fold parameters (thresholds, %HRR bounds, calibration)", "", _md(fo[["held_out", "hrr_bounds", "rms_thr", "thr_method", "n_lab_tests", "lab_tests_removed_for_leakage",
                                                                                 "c_class_p1", "c_class_p2", "d_class_p2", "c_class_pw", "p_class_pw"]], 3), ""]
    lm = _rd(lab / "lab_loto_metrics.csv")
    if lm is not None:
        L += ["## Lab stage (leave-one-person-out over lab tests)", "", _md(lm.drop(columns=["loa_low", "loa_high", "ba_sd"], errors="ignore")), ""]
        eq = _rd(lab / "lab_equations.csv")
        if eq is not None:
            L += ["Lab equations on all training tests (VO2max mL/kg/min = a + b * O2-pulse in mL/kg/beat):", "", _md(eq, 3), ""]
        ex = _rd(lab / "lab_training_exclusions.csv")
        if ex is not None and len(ex):
            L += [f"{len(ex)} lab tests were excluded from lab training (listed, never silent):", "", _md(ex), ""]
    hm = _rd(ho / "holdout_metrics.csv")
    if hm is not None:
        hp = _rd(ho / "holdout_per_test.csv")
        notes = json.loads((ho / "holdout_notes.json").read_text()) if (ho / "holdout_notes.json").exists() else {}
        L += ["## Hold-out (holdout_400m, lab stage only)", "", _md(hp[["test_id", "measured", "pred_class", "pred_time", "error_class", "rer_peak", "flagged"]], 1), "",
              _md(hm.drop(columns=["loa_low", "loa_high", "ba_sd", "n"], errors="ignore")), "",
              f"Mean-of-training baseline RMSE on the same tests: {notes.get('mean_baseline_rmse', float('nan')):.2f}. "
              f"Hold-out persons that also appear in lab training (same DOB): {notes.get('groups_overlapping_training') or 'none'}.", ""]
    pdx = _rd(ho / "paired_diagnostic.csv")
    if pdx is not None and len(pdx):
        L += ["## Paired accelerometer + CPET diagnostic (n tests shown; NOT used for training)", "", _md(pdx, 3), ""]
    L += ["## Limitations", "",
          "- n = 10 athletes with one label each; the labels span only ~42-62 mL/kg/min (SD ~6.6). Any LOSO metric has very wide uncertainty (see CIs).",
          "- No simultaneous accelerometer + CPET data (one test of one athlete only), so RMS cannot be mapped to VO2 / O2-pulse directly; the link is inferred through HR and labels.",
          "- RMS is an undocumented unit; one athlete (Mithra M R) has ~11x larger RMS (different placement/processing), so pooled thresholds are invalid for her.",
          "- Wearable data are training sessions only (not free-living 24 h): intensity mix differs by athlete's training content, not only fitness.",
          "- HR lags RMS by ~30-60 s; window-wise RMS/HR is not lag-compensated.",
          "- One label (Manoj Kumar S, 45.4) disagrees with his own CPET (~60) by ~14 mL/kg/min; labels equal the device's end-of-test `Results` value, not the 30-s peak.",
          "- Treadmill grade protocols (Astrand/Balke) raise VO2 without raising accelerometer RMS (RMS saturates), which breaks RMS-based intensity.",
          "- Sprint athletes (anaerobic training) vs lab equations from mixed (largely non-athlete) Balke tests: population shift.", ""]
    p = out_dir(cfg) / "results.md"
    p.write_text("\n".join(L), encoding="utf-8")
    return p
