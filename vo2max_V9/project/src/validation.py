"""Leave-one-subject-out validation (athletes and lab tests), leakage-safe by construction.

Every learned quantity (lab equations, %HRR bounds, RMS thresholds, calibration scale, per-class regressions,
anthropometric ridge, mean baseline) is fitted INSIDE the fold from the training subjects only.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .calibration import (Design1Model, Design2Model, aggregate, fit_design1, fit_design2, fit_lab_stage)
from .classes import assign_by_bounds, derive_rms_thresholds
from .features import AthleteData, class_point_table
from .metrics import regression_metrics
from .models import AnthroModel, MeanModel
from .utils import name_match

log = logging.getLogger(__name__)


def link_lab_tests(persons: list[str], lab_summ: pd.DataFrame, aliases: dict) -> dict[str, set[str]]:
    """Lab tests that may belong to a wearable athlete (name match 'full' OR 'partial' - deliberately conservative)."""
    links: dict[str, set[str]] = {}
    for p in persons:
        names = [p] + list((aliases or {}).get(p, []))
        ids = set()
        for _, r in lab_summ.iterrows():
            stem = str(r["test_id"])
            if any(name_match(n, stem) in ("full", "partial") for n in names):
                ids.add(stem)
        links[p] = ids
    return links


def athletes_frame(ath: list[AthleteData]) -> pd.DataFrame:
    return pd.DataFrame([dict(person=a.person, target=a.label, age=a.age, sex=a.sex_num, weight_kg=a.weight_kg,
                              height_cm=a.height_cm, valid_hours=a.valid_hours, n_windows=len(a.windows),
                              rest_hr=a.rest_hr, hr_max=a.hr_max) for a in ath])


@dataclass
class LosoResult:
    per_athlete: pd.DataFrame
    folds: pd.DataFrame
    class_names: list[str]


def run_loso(ath: list[AthleteData], lab_win: pd.DataFrame, lab_summ: pd.DataFrame, cfg: dict,
             links: dict[str, set[str]] | None = None) -> LosoResult:
    """Athlete-level LOSO for Design 1, Design 2, anthropometric baseline and mean baseline."""
    names = cfg["classes"]["names"]
    seed = cfg["validation"]["seed"]
    links = links or {}
    base = athletes_frame(ath)
    anth_feats = cfg["model"]["anthro_features"]
    rows, folds = [], []
    for i, h in enumerate(ath):
        train = [a for j, a in enumerate(ath) if j != i]
        rng = np.random.default_rng(seed + i)
        # --- Design 1 (lab equations never see lab tests linked to the held-out athlete)
        d1 = fit_design1(train, lab_win, lab_summ, cfg, rng, exclude_tests=links.get(h.person, set()))
        p1 = d1.predict(h.windows, h.weight_kg)
        # --- Design 2 (same classes/thresholds as Design 1 in this fold)
        d2 = fit_design2(train, d1.lab.hrr_bounds, cfg, rng, thr=d1.thr, thr_info=d1.thr_info)
        p2 = d2.predict(h.windows)
        # --- baselines
        tr = base[base["person"].isin([a.person for a in train])]
        am = AnthroModel(anth_feats, cfg["model"]["anthro_ridge_alpha"]).fit(tr, "target")
        pa = float(am.predict(base[base["person"] == h.person])[0])
        pm = float(MeanModel().fit(tr["target"].to_numpy()).predict(1)[0])
        row = dict(person=h.person, target=h.label, valid_hours=h.valid_hours, n_windows=len(h.windows),
                   d1_class_p1=p1["class_mean_p1"], d1_time_p1=p1["time_weighted_p1"],
                   d1_class_p2=p1["class_mean_p2"], d1_time_p2=p1["time_weighted_p2"],
                   d1_class_ppw=p1["class_mean_ppw"], d1_time_ppw=p1["time_weighted_ppw"],
                   d2_class=p2["class_mean"], d2_time=p2["time_weighted"], anthro=pa, mean_baseline=pm)
        for k, nm in enumerate(names):
            row[f"d1_{nm}"] = p1["by_class"].get(k, np.nan)
            row[f"d2_{nm}"] = p2["by_class"].get(k, np.nan)
            row[f"share_{nm}"] = p1["share"].get(k, np.nan)
            row[f"n_{nm}"] = p1["n_by_class"].get(k, 0)
        rows.append(row)
        fi = dict(held_out=h.person, hrr_bounds=d1.lab.hrr_bounds, hrr_score=d1.lab.hrr_score, rms_thr=d1.thr,
                  thr_method=d1.thr_info.get("method"), thr_score=d1.thr_info.get("score"),
                  n_lab_tests=len(d1.lab.test_ids), lab_tests_removed_for_leakage=len(links.get(h.person, set())),
                  c_class_p1=d1.calib[("class_mean", 1)][0], c_time_p1=d1.calib[("time_weighted", 1)][0],
                  c_class_p2=d1.calib[("class_mean", 2)][0], d_class_p2=d1.calib[("class_mean", 2)][1],
                  c_class_pw=d1.calib[("class_mean", "pw")][0], p_class_pw=d1.calib[("class_mean", "pw")][2])
        for k, nm in enumerate(names):
            f = d2.eq.fits.get(k)
            fi[f"d2_{nm}_a"], fi[f"d2_{nm}_b"] = (f.a, f.b) if f else (np.nan, np.nan)
        folds.append(fi)
    res = pd.DataFrame(rows)
    ck = (cfg["model"]["aggregation"] == "class_mean")
    npar = cfg["model"]["calibration_params"]
    res["pred_d1"] = res[f"d1_{'class' if ck else 'time'}_p{npar}"]
    res["pred_d2"] = res["d2_class" if ck else "d2_time"]
    return LosoResult(per_athlete=res, folds=pd.DataFrame(folds), class_names=names)


def per_class_loso_metrics(res: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """LOSO metrics of each class's own equation (athlete-level) for Design 1 and 2."""
    rows = []
    for design, pref in (("Design 1", "d1_"), ("Design 2", "d2_")):
        for nm in names:
            m = regression_metrics(res["target"], res[f"{pref}{nm}"])
            m.update(design=design, cls=nm)
            rows.append(m)
    return pd.DataFrame(rows)[["design", "cls", "n", "bias", "mae", "rmse", "pearson_r", "r2"]]


# ============================================================================ lab stage
def predict_lab_tests(stage, lab_win: pd.DataFrame, lab_summ: pd.DataFrame, test_ids: list[str], cfg: dict) -> pd.DataFrame:
    """Predict VO2max (mL/kg/min) of lab tests with the per-class lab equations (METs classes)."""
    c, lc = cfg["classes"], cfg["lab"]
    absolute = stage.norm == "absolute"
    x_col = stage.x_col
    names = c["names"]
    out = []
    for tid in test_ids:
        s = lab_summ[lab_summ["test_id"] == tid].iloc[0]
        d = lab_win[lab_win["test_id"] == tid].copy()
        d["cls"] = assign_by_bounds(d["mets"].to_numpy(), c["mets_bounds"])
        g = d.groupby("cls")[x_col].agg(["mean", "size"])
        by, n = {}, {}
        for k, r in g.iterrows():
            if r["size"] >= lc["min_windows_per_class"] and stage.eq.usable(int(k)):
                v = float(stage.eq.predict(np.array([r["mean"]]), int(k))[0])
                by[int(k)] = v / s["weight_kg"] if absolute else v
                n[int(k)] = int(r["size"])
        cm, tw = aggregate(by, n)
        row = dict(test_id=tid, set=s["set"], group=s["group"], measured=s["vo2max_ml_kg_min"], pred_class=cm, pred_time=tw,
                   rer_peak=s["rer_peak_30s"], flagged=bool(s["exclude_reason"]))
        for k, nm in enumerate(names):
            row[f"pred_{nm}"] = by.get(k, np.nan)
        out.append(row)
    return pd.DataFrame(out)


def lab_loto_cv(lab_win: pd.DataFrame, lab_summ: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Leave-one-PERSON-out over lab training tests (repeat tests of one person stay together: same DOB+sex)."""
    s = lab_summ[lab_summ["set"].isin(["cpet_train", "balke"]) & (lab_summ["exclude_reason"].fillna("") == "")]
    parts = []
    for g, tg in s.groupby("group"):
        stage = fit_lab_stage(lab_win, lab_summ, cfg, exclude_tests=set(tg["test_id"]))
        parts.append(predict_lab_tests(stage, lab_win, lab_summ, list(tg["test_id"]), cfg))
    return pd.concat(parts, ignore_index=True)
