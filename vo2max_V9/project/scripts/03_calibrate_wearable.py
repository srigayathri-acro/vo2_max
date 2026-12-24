#!/usr/bin/env python
"""Fit Design 1 (lab equations + RMS thresholds + calibration) and Design 2 on ALL labelled athletes; save to models/.

These full-data models are what predict_cli.py uses. Their accuracy is only known through 04_validate_loso.py.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json

import numpy as np
import pandas as pd

from _common import ConfigError, init
from src.calibration import fit_design1, fit_design2
from src.config import data_path, models_dir, out_dir
from src.models import AnthroModel
from src.validation import athletes_frame


def main() -> None:
    cfg, labels, lab_win, lab_summ, ath, excl, links = init("Fit wearable models on all labelled athletes")
    rng = np.random.default_rng(cfg["validation"]["seed"])
    d1 = fit_design1(ath, lab_win, lab_summ, cfg, rng)
    d2 = fit_design2(ath, d1.lab.hrr_bounds, cfg, rng, thr=d1.thr, thr_info=d1.thr_info)
    af = athletes_frame(ath)
    am = AnthroModel(cfg["model"]["anthro_features"], cfg["model"]["anthro_ridge_alpha"]).fit(af, "target")
    sig = json.dumps([sorted(af.person), [(r.person, round(r.n_windows)) for r in af.itertuples()],
                      sorted(lab_summ["test_id"]), labels.to_dict("records")], default=str, sort_keys=True)
    h = hashlib.sha1(sig.encode()).hexdigest()
    meta = dict(version=f"0.1.0+{h[:8]}", trained=dt.datetime.now().isoformat(timespec="seconds"), training_data_hash=h,
                n_athletes=len(ath), athletes=[a.person for a in ath], n_lab_tests=len(d1.lab.test_ids),
                label_unit=cfg["labels"]["vo2max_unit"], excluded_athletes=excl.to_dict("records"),
                config={k: v for k, v in cfg.items() if not k.startswith("_")},
                warning="Validated accuracy of these models is NOT better than predicting the mean - see output/results.md")
    bundle = dict(meta=meta, design1=d1.params(), design2=d2.params(),
                  anthro=dict(features=am.features, alpha=am.alpha, mu=am.mu.tolist(), sd=am.sd.tolist(), coef=am.coef.tolist(), intercept=am.intercept),
                  mean_baseline=float(af["target"].mean()))
    (models_dir(cfg) / "wearable_model.json").write_text(json.dumps(bundle, indent=2, default=float))
    d2.points.to_csv(out_dir(cfg, "validation") / "design2_training_points.csv", index=False)
    print("version:", meta["version"])
    print("RMS thresholds (a.u.):", [round(t, 1) for t in d1.thr], d1.thr_info)
    print("calibration:", {f"{k[0]}|{k[1]}": tuple(round(x, 4) for x in v) for k, v in d1.calib.items()})
    print("Design 2 equations:", {k: (round(f.a, 2), round(f.b, 2), f.n, round(f.r, 2) if np.isfinite(f.r) else None) for k, f in d2.eq.fits.items()})
    print("saved", models_dir(cfg) / "wearable_model.json")


if __name__ == "__main__":
    try:
        main()
    except ConfigError as e:
        raise SystemExit(f"CONFIG ERROR: {e}")
