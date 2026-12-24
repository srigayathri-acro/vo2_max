#!/usr/bin/env python
"""Lab stage: per-class VO2max = a + b * O2pulse (METs classes), leave-one-PERSON-out CV, saves models/lab_model.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from _common import ConfigError, init
from src.calibration import fit_lab_stage
from src.config import models_dir, out_dir
from src.metrics import bootstrap_ci, regression_metrics
from src.plots import lab_scatter
from src.validation import lab_loto_cv


def main() -> None:
    cfg, labels, lab_win, lab_summ, _, _, _ = init("Train lab-stage equations", need_wearable=False)
    names = cfg["classes"]["names"]
    out = out_dir(cfg, "lab")
    stage = fit_lab_stage(lab_win, lab_summ, cfg)
    elig = lab_summ[lab_summ["set"].isin(["cpet_train", "balke"])]
    excl = elig[elig["exclude_reason"].fillna("") != ""][["test_id", "exclude_reason"]]
    excl.to_csv(out / "lab_training_exclusions.csv", index=False)
    tab = stage.eq.table(names)
    tab.to_csv(out / "lab_equations.csv", index=False)
    cv = lab_loto_cv(lab_win, lab_summ, cfg)
    cv.to_csv(out / "lab_loto_per_test.csv", index=False)
    rows = []
    for nm, col in [("overall (class mean)", "pred_class"), ("overall (time weighted)", "pred_time")] + [(n, f"pred_{n}") for n in names]:
        m = regression_metrics(cv["measured"], cv[col])
        ci = bootstrap_ci(cv["measured"], cv[col], cfg["validation"]["bootstrap_reps"], cfg["validation"]["seed"])
        rows.append(dict(scope=nm, **m, rmse_ci95="%.2f..%.2f" % ci["rmse"], r_ci95="%.2f..%.2f" % ci["pearson_r"]))
    pd.DataFrame(rows).to_csv(out / "lab_loto_metrics.csv", index=False)
    lab_scatter(cv, out / "lab_loto_scatter.png")
    bundle = dict(equations=stage.eq.to_dict(), hrr_bounds=list(stage.hrr_bounds), hrr_score=stage.hrr_score, norm=stage.norm,
                  mets_bounds=cfg["classes"]["mets_bounds"], class_names=names, n_tests=len(stage.test_ids), test_ids=stage.test_ids,
                  excluded_tests=excl.to_dict("records"))
    (models_dir(cfg) / "lab_model.json").write_text(json.dumps(bundle, indent=2, default=float))
    print(tab.round(3).to_string(index=False))
    print(f"\nLab training tests: {len(stage.test_ids)} used; {len(excl)} excluded: ")
    print(excl.to_string(index=False))
    print("\nLab leave-one-person-out CV:")
    print(pd.DataFrame(rows).round(2).drop(columns=["n"]).to_string(index=False))
    print(f"%HRR bounds that best reproduce METs classes {stage.hrr_bounds} (balanced accuracy {stage.hrr_score:.2f})")


if __name__ == "__main__":
    try:
        main()
    except ConfigError as e:
        raise SystemExit(f"CONFIG ERROR: {e}")
