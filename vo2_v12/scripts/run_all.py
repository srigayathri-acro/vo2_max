"""v12: build the 4-athlete training set -> LOAO benchmark of every model -> train + save the selected one
-> EXTERNAL TEST on the 11 other v11 athletes (never trained on).      python scripts/run_all.py [--no-nested]"""
from __future__ import annotations
import argparse, datetime as dt, json, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from vo2.config import load_config
from vo2.dataset import build_dataset
from vo2.evaluate import summarise
from vo2.final import pick_final, run_benchmark, save_model

log = logging.getLogger("v12")


def setup_logging(logs_dir: Path) -> Path:
    logs_dir.mkdir(parents=True, exist_ok=True)
    f = logs_dir / f"run_{dt.datetime.now():%Y%m%d_%H%M%S}.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    root = logging.getLogger(); root.setLevel(logging.INFO)
    for h in (logging.FileHandler(f, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt); root.addHandler(h)
    return f


def external_test(cands: dict, train: pd.DataFrame, test: pd.DataFrame, ci) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit every candidate on ALL training athletes, predict each test athlete (none of them seen in training)."""
    rows, preds = [], []
    for name, m0 in cands.items():
        m = type(m0).__new__(type(m0)); m.__dict__.update(m0.__dict__)
        m.fit(train)
        p = m.predict(test)
        r = pd.DataFrame(dict(model=name, athlete=test["athlete"], session_type=test["session_type"],
                              actual=test["vo2max"], pred=np.asarray(p, float)))
        r["err"] = r["pred"] - r["actual"]
        preds.append(r)
        rows.append(dict(model=name, equation=m.equation(), **summarise(r, ci)))
    return pd.DataFrame(rows).sort_values("mae").reset_index(drop=True), pd.concat(preds, ignore_index=True)


def scatter(r: pd.DataFrame, title: str, path: Path):
    fig, ax = plt.subplots(figsize=(6, 6))
    for g, c in (("free_training", "tab:blue"), ("ramp_test", "tab:red")):
        x = r[r.session_type == g]
        if len(x): ax.scatter(x.actual, x.pred, c=c, label=g)
    for _, x in r.iterrows(): ax.annotate(x.athlete.split()[0], (x.actual, x.pred), fontsize=7)
    lo = min(r.actual.min(), r.pred.min()) - 3; hi = max(r.actual.max(), r.pred.max()) + 3
    ax.plot([lo, hi], [lo, hi], "k-"); ax.fill_between([lo, hi], [lo - 2, hi - 2], [lo + 2, hi + 2], alpha=.15, color="green", label="+-2")
    ax.set_xlabel("CPET VO2max (mL/kg/min)"); ax.set_ylabel("Predicted VO2max"); ax.set_title(title); ax.legend()
    fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config"); ap.add_argument("--no-nested", action="store_true")
    ap.add_argument("--hr-rms-only", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    logfile = setup_logging(cfg["_logs_dir"])
    t0 = time.time()
    out, mdl = cfg["_output_dir"], cfg["_models_dir"]; out.mkdir(exist_ok=True, parents=True)
    pd.set_option("display.width", 220)
    log.info("CPET (train) dir: %s", cfg["_cpet_dir"]); log.info("Wearable dir (read-only): %s", cfg["_wearable_dir"])

    train, wins, aud = build_dataset(cfg, "athletes")
    test, twins, taud = build_dataset(cfg, "test_athletes")
    train.to_csv(out / "athlete_table.csv", index=False); aud.to_csv(out / "data_audit.csv", index=False)
    test.to_csv(out / "test_athlete_table.csv", index=False); taud.to_csv(out / "test_data_audit.csv", index=False)
    log.info("Training athletes: %d | external test athletes: %d", len(train), len(test))
    log.info("\n%s", aud[["athlete", "session_type", "hours_used", "vo2max_results_sheet", "rer_peak", "flags"]].to_string(index=False))

    # 1) internal validation: leave-one-athlete-out on the 4 training athletes
    summ, preds, cands = run_benchmark(train, cfg, nested=not a.no_nested, use_anthro=not a.hr_rms_only)
    summ.to_csv(out / "loao_summary.csv", index=False)
    pd.concat([r.assign(model=k) for k, r in preds.items()]).to_csv(out / "loao_predictions.csv", index=False)
    final = pick_final(summ, cands)
    meta = save_model(cands[final], train, preds[final], cfg, mdl / "vo2max_model.pkl")
    log.info("LOAO results on the training athletes (each = unseen athlete):\n%s", summ.round(3).to_string(index=False))
    log.info("Selected: %s | %s | LOAO MAE %.2f", final, meta["equation"], meta["loao_mae"])
    r = preds[final]
    r.assign(abs_err=r.err.abs()).round(2).to_csv(out / "loao_selected_per_athlete.csv", index=False)
    scatter(r, f"LOAO (training athletes) - {final}", out / "loao_pred_vs_actual.png")
    log.info("\n%s", r.round(1).to_string(index=False))

    # 2) training (in-sample) fit of the selected model - reported for completeness only, NOT an accuracy estimate
    fit_r = pd.DataFrame(dict(athlete=train.athlete, session_type=train.session_type, actual=train.vo2max,
                              pred=cands[final].predict(train)))
    fit_r["err"] = fit_r.pred - fit_r.actual
    fit_r.round(2).to_csv(out / "train_fit_selected.csv", index=False)

    # 3) external test on the other v11 athletes
    tcands = {k: v for k, v in cands.items() if k != "eq_auto_nested"}
    from vo2.models import AutoEqModel
    from vo2.features import HR_ONLY
    if not a.no_nested:
        pool = HR_ONLY + (["bmi", "age", "sex_f", "weight_kg", "height_cm"] if not a.hr_rms_only else [])
        tcands["eq_auto_full"] = AutoEqModel(pool, cfg["model"]["ridge_alpha"], name="eq_auto_full")
    tsum, tpred = external_test(tcands, train, test, cfg["model"]["within_ci"])
    tsum.to_csv(out / "external_test_summary.csv", index=False)
    tpred.round(3).to_csv(out / "external_test_predictions_all_models.csv", index=False)
    sel = tpred[tpred.model == final].drop(columns="model").reset_index(drop=True)
    hw = meta["interval_halfwidth"]
    sel = sel.assign(abs_err=sel.err.abs(), range_lo=sel.pred - hw, range_hi=sel.pred + hw,
                     within_2=sel.err.abs() <= 2, within_3=sel.err.abs() <= 3, within_5=sel.err.abs() <= 5)
    sel.round(2).to_csv(out / "external_test_selected_per_athlete.csv", index=False)
    scatter(sel, f"External test (11 v11 athletes) - {final}", out / "external_test_pred_vs_actual.png")
    log.info("External test (model fitted on the 4 v12 athletes, applied to 11 unseen v11 athletes):\n%s",
             tsum.drop(columns="equation").round(3).to_string(index=False))
    log.info("Selected model on external test:\n%s", sel.round(1).to_string(index=False))

    # warn when test features fall outside the training range (extrapolation)
    ext = []
    for k in meta["feats"]:
        lo, hi = train[k].min(), train[k].max()
        for _, x in test.iterrows():
            if not lo <= x[k] <= hi:
                ext.append(dict(athlete=x.athlete, feature=k, value=round(float(x[k]), 4), train_min=round(lo, 4), train_max=round(hi, 4)))
    pd.DataFrame(ext).to_csv(out / "external_test_extrapolation.csv", index=False)
    if ext: log.warning("%d test feature values outside the training range (extrapolation).", len(ext))

    s_loao = summ[summ.model == final].iloc[0].to_dict(); s_ext = tsum[tsum.model == final].iloc[0].to_dict()
    metrics = dict(run_at=dt.datetime.now().isoformat(timespec="seconds"), runtime_s=round(time.time() - t0, 1),
                   log_file=str(logfile), selected_model=final, equation=meta["equation"], features=meta["feats"],
                   trained_on=meta["trained_on"], interval_halfwidth_80pct=hw,
                   loao_training_athletes={k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in s_loao.items()},
                   external_test={k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in s_ext.items()},
                   train_fit_mae=float(fit_r.err.abs().mean()), n_extrapolated_feature_values=len(ext))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    log.info("Done in %.1f s. Log: %s", time.time() - t0, logfile)


if __name__ == "__main__":
    main()
