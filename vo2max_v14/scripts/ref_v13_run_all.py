"""v13: pool of labelled athletes -> BALANCED training set across VO2max ranges -> SAME model/pipeline as v12
(LOAO benchmark of the v12 candidate models, pick_final, save_model) -> test on every athlete not selected -> Excel + metrics.
    python scripts/run_all.py"""
from __future__ import annotations
import datetime as dt, itertools, json, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from vo2.config import load_config
from vo2.dataset import build_dataset
from vo2.evaluate import summarise
from vo2.final import pick_final, run_benchmark, save_model

cfg = load_config()
out, mdl, logs = cfg["_output_dir"], cfg["_models_dir"], cfg["_logs_dir"]
for p in (out, mdl, logs): p.mkdir(parents=True, exist_ok=True)
logfile = logs / f"run_{dt.datetime.now():%Y%m%d_%H%M%S}.log"
fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
root = logging.getLogger(); root.setLevel(logging.INFO)
for h in (logging.FileHandler(logfile, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
    h.setFormatter(fmt); root.addHandler(h)
log = logging.getLogger("v13"); pd.set_option("display.width", 250)
t0 = time.time()

# ---------------- 1. data ----------------
pool, aud = build_dataset(cfg)
pool.to_csv(out / "pool_athlete_table.csv", index=False); aud.to_csv(out / "pool_data_audit.csv", index=False)
log.info("Pool: %d athletes  %s", len(pool), pool.groupby("vo2_range").size().to_dict())

# ---------------- 2. balanced selection ----------------
sel = cfg["selection"]; K = sel["per_range"]
q = aud.set_index("athlete")
quality = {a: 3 * (q.loc[a, "label_source"] != "cpet") + q.loc[a, "n_flags"] for a in pool.athlete}
chosen, why = [], {}
for a in sel["forced"]:
    chosen.append(a); why[a] = "v12 training athlete (required)"
for rng in cfg["ranges"]:
    have = [a for a in chosen if pool.set_index("athlete").loc[a, "vo2_range"] == rng]
    cand = pool[(pool.vo2_range == rng) & ~pool.athlete.isin(chosen)]
    need = max(0, K - len(have))
    if need == 0 or cand.empty:
        continue
    if len(cand) <= need:
        for a in cand.athlete: chosen.append(a); why[a] = f"{rng}: only athlete(s) available in this range"
        continue
    best, bscore = None, None
    for combo in itertools.combinations(cand.index, need):
        c = cand.loc[list(combo)]
        v = np.sort(c.vo2max.to_numpy())
        score = (sum(quality[a] for a in c.athlete),                       # 1) best data quality
                 -(v[-1] - v[0]) - np.min(np.diff(v)) if len(v) > 1 else 0,  # 2) widest, evenly spread VO2max values
                 -c.hours_used.sum())                                      # 3) most wearable data
        if bscore is None or score < bscore: best, bscore = c, score
    for a in best.athlete:
        chosen.append(a); why[a] = f"{rng}: best data quality (flags={quality[a]}), spreads range, {pool.set_index('athlete').loc[a, 'hours_used']:.0f} h wearable"
pool["selected_for_training"] = pool.athlete.isin(chosen)
pool["selection_reason"] = pool.athlete.map(why).fillna("not selected -> external test")
train = pool[pool.selected_for_training].reset_index(drop=True)
test = pool[~pool.selected_for_training].reset_index(drop=True)
sel_tab = pool[["athlete", "vo2_range", "vo2max", "label_source", "session_type", "hours_used", "selected_for_training", "selection_reason"]].merge(
    aud[["athlete", "flags"]], on="athlete")
sel_tab.sort_values(["vo2_range", "selected_for_training", "vo2max"], ascending=[True, False, True]).to_csv(out / "training_selection.csv", index=False)
log.info("Training set (%d): %s", len(train), train.groupby("vo2_range").athlete.apply(list).to_dict())
log.info("External test set (%d): %s", len(test), test.athlete.tolist())
if (train.vo2_range == "high").sum() < K:
    log.warning("Only %d athlete(s) with VO2max >= 60 exist in the data - the high range cannot be fully balanced.", (train.vo2_range == "high").sum())

# ---------------- 3. same model as v12 ----------------
summ, preds, cands = run_benchmark(train, cfg, nested=True, use_anthro=True)
summ.to_csv(out / "loao_summary_training.csv", index=False)
pd.concat([r.assign(model=k) for k, r in preds.items()]).to_csv(out / "loao_predictions_training.csv", index=False)
final = pick_final(summ, cands)
meta = save_model(cands[final], train, preds[final], cfg, mdl / "vo2max_model.pkl")
model = cands[final]
log.info("LOAO on training athletes:\n%s", summ.round(3).to_string(index=False))
log.info("Selected (v12 rule): %s  |  %s", final, meta["equation"])

# ---------------- 4. predictions for every athlete ----------------
loao_sel = preds[final].set_index("athlete")["pred"]
res = pool[["athlete", "vo2_range", "session_type", "label_source", "selected_for_training", "vo2max", "bmi", "slope"]].copy()
res["pred_model"] = model.predict(pool)
res["pred_honest"] = [loao_sel[a] if s else p for a, s, p in zip(res.athlete, res.selected_for_training, res.pred_model)]
res["diff"] = res.pred_honest - res.vo2max
res["abs_diff"] = res["diff"].abs(); res["pct_diff"] = 100 * res["diff"] / res.vo2max
res["evaluation"] = np.where(res.selected_for_training, "training athlete - leave-one-out prediction", "external test - never trained on")
res.round(3).to_csv(out / "predictions_all_athletes.csv", index=False)


def metrics(r: pd.DataFrame) -> dict:
    e, a, p = r["diff"].to_numpy(), r.vo2max.to_numpy(), r.pred_honest.to_numpy()
    n = len(r)
    m = dict(n=n, MAE=np.mean(np.abs(e)), RMSE=float(np.sqrt(np.mean(e ** 2))), bias_mean_diff=np.mean(e),
             median_abs_error=np.median(np.abs(e)), max_abs_error=np.max(np.abs(e)), MAPE_pct=np.mean(np.abs(e) / a) * 100,
             SD_of_diff=np.std(e, ddof=1) if n > 1 else np.nan)
    m["LoA_low_95"] = m["bias_mean_diff"] - 1.96 * m["SD_of_diff"]; m["LoA_high_95"] = m["bias_mean_diff"] + 1.96 * m["SD_of_diff"]
    if n > 2 and np.std(p) > 0:
        m["pearson_r"] = float(np.corrcoef(a, p)[0, 1]); m["R2"] = 1 - np.sum(e ** 2) / np.sum((a - a.mean()) ** 2)
        m["spearman_rho"] = float(stats.spearmanr(a, p)[0])
        sa, sp = a.std(), p.std(); m["CCC_lin"] = 2 * np.cov(a, p, bias=True)[0, 1] / (sa ** 2 + sp ** 2 + (a.mean() - p.mean()) ** 2)
    for c in cfg["model"]["within_ci"]:
        m[f"within_{c}_pct"] = 100 * np.mean(np.abs(e) <= c)
    return {k: float(v) for k, v in m.items()}


groups = {"External test (not trained on)": res[~res.selected_for_training],
          "Training athletes (leave-one-out)": res[res.selected_for_training],
          "All athletes": res,
          "External test - CPET-labelled only": res[~res.selected_for_training & (res.label_source == "cpet")]}
for rg in cfg["ranges"]:
    groups[f"External test - {rg} range"] = res[~res.selected_for_training & (res.vo2_range == rg)]
    groups[f"Training LOAO - {rg} range"] = res[res.selected_for_training & (res.vo2_range == rg)]
M = pd.DataFrame([dict(group=g, **metrics(r)) for g, r in groups.items() if len(r)])
M.to_csv(out / "accuracy_metrics.csv", index=False)
log.info("Accuracy metrics:\n%s", M.round(2).to_string(index=False))

# ---------------- 5. plots ----------------
fig, axs = plt.subplots(1, 2, figsize=(13, 6))
cols = {"low": "tab:red", "mid": "tab:blue", "high": "tab:green"}
ax = axs[0]
for (g, tr), mk in zip(res.groupby("selected_for_training"), ("o", "s")):
    for rg, c in cols.items():
        x = tr[tr.vo2_range == rg]
        if len(x): ax.scatter(x.vo2max, x.pred_honest, c=c, marker=mk, s=45, label=f"{rg} - {'train (LOAO)' if g else 'test'}")
for _, x in res.iterrows(): ax.annotate(x.athlete.split()[0], (x.vo2max, x.pred_honest), fontsize=7)
lo, hi = min(res.vo2max.min(), res.pred_honest.min()) - 3, max(res.vo2max.max(), res.pred_honest.max()) + 3
ax.plot([lo, hi], [lo, hi], "k-"); ax.fill_between([lo, hi], [lo - 2, hi - 2], [lo + 2, hi + 2], alpha=.15, color="green")
ax.set_xlabel("Actual VO2max (CPET)"); ax.set_ylabel("Predicted VO2max"); ax.set_title(f"v13 {final}: actual vs predicted"); ax.legend(fontsize=7)
ax = axs[1]; mean = (res.vo2max + res.pred_honest) / 2
ax.scatter(mean, res["diff"], c=[cols[r] for r in res.vo2_range])
b, s = res["diff"].mean(), res["diff"].std()
for y, ls in ((b, "-"), (b + 1.96 * s, "--"), (b - 1.96 * s, "--")): ax.axhline(y, color="k", ls=ls)
ax.set_xlabel("Mean of actual and predicted"); ax.set_ylabel("Predicted - actual"); ax.set_title("Bland-Altman (all athletes)")
fig.savefig(out / "pred_vs_actual_and_bland_altman.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# ---------------- 6. Excel ----------------
wb = Workbook(); ws = wb.active; ws.title = "Predictions"
hdr = ["Athlete", "VO2max range", "Used for training?", "How predicted", "Actual VO2max", "Predicted VO2max",
       "Difference (Pred - Actual)", "Absolute difference", "% difference", "Label source", "Session type", "BMI", "Slope (HR per RMS)"]
ws.append(hdr)
for _, r in res.sort_values(["selected_for_training", "vo2_range", "vo2max"], ascending=[False, True, True]).iterrows():
    ws.append([r.athlete, r.vo2_range, "Yes" if r.selected_for_training else "No", r.evaluation, round(r.vo2max, 1), round(r.pred_honest, 1),
               round(r["diff"], 1), round(r.abs_diff, 1), round(r.pct_diff, 1) / 100, "CPET workbook" if r.label_source == "cpet" else "labels.csv",
               r.session_type, round(r.bmi, 2), round(r.slope, 4)])
n = ws.max_row
HDR = PatternFill("solid", fgColor="1F4E78")
def head(row):
    for c in row: c.font = Font(bold=True, color="FFFFFF"); c.fill = HDR; c.alignment = Alignment(wrap_text=True, vertical="center")
head(ws[1])
for col, w in zip("ABCDEFGHIJKLM", [18, 10, 10, 38, 11, 11, 13, 11, 10, 14, 13, 8, 11]): ws.column_dimensions[col].width = w
for row in ws.iter_rows(min_row=2, min_col=9, max_col=9):
    for c in row: c.number_format = "0.0%"
G, A, R = (PatternFill("solid", fgColor=x) for x in ("C6EFCE", "FFEB9C", "FFC7CE"))
ws.conditional_formatting.add(f"H2:H{n}", CellIsRule(operator="lessThanOrEqual", formula=["2"], fill=G))
ws.conditional_formatting.add(f"H2:H{n}", CellIsRule(operator="between", formula=["2.0001", "5"], fill=A))
ws.conditional_formatting.add(f"H2:H{n}", CellIsRule(operator="greaterThan", formula=["5"], fill=R))
ws.freeze_panes = "B2"; ws.auto_filter.ref = f"A1:M{n}"

ws2 = wb.create_sheet("Accuracy metrics")
nice = {"n": "N", "MAE": "MAE", "RMSE": "RMSE", "bias_mean_diff": "Bias (mean diff)", "median_abs_error": "Median abs error",
        "max_abs_error": "Max abs error", "MAPE_pct": "MAPE %", "SD_of_diff": "SD of diff", "LoA_low_95": "95% LoA low",
        "LoA_high_95": "95% LoA high", "pearson_r": "Pearson r", "R2": "R²", "spearman_rho": "Spearman ρ", "CCC_lin": "Lin's CCC",
        "within_2_pct": "Within ±2 %", "within_3_pct": "Within ±3 %", "within_5_pct": "Within ±5 %"}
ws2.append(["Group"] + [nice[c] for c in M.columns if c != "group"]); head(ws2[1])
for _, r in M.iterrows():
    ws2.append([r.group] + [None if pd.isna(r[c]) else round(r[c], 3) for c in M.columns if c != "group"])
ws2.column_dimensions["A"].width = 38
ws2.append([]); ws2.append(["MAE/RMSE/bias/LoA in mL/kg/min. Training athletes are scored by leave-one-athlete-out (each predicted by a model that never saw them)."])
ws2.append(["LoA = Bland-Altman 95% limits of agreement; CCC = Lin's concordance correlation; R² = 1 - SSE/SST (can be negative)."])

ws3 = wb.create_sheet("Model comparison (LOAO)")
ws3.append(list(summ.columns)); head(ws3[1])
for _, r in summ.iterrows(): ws3.append([round(v, 3) if isinstance(v, float) else v for v in r])
ws3.column_dimensions["A"].width = 26

ws4 = wb.create_sheet("Training selection")
ws4.append(list(sel_tab.columns)); head(ws4[1])
for _, r in sel_tab.sort_values(["vo2_range", "selected_for_training", "vo2max"], ascending=[True, False, True]).iterrows(): ws4.append(list(r.values))
for col, w in zip("ABCDEFGHI", [18, 9, 8, 10, 13, 9, 10, 70, 45]): ws4.column_dimensions[col].width = w

ws5 = wb.create_sheet("Model")
for k, v in [("Model (same selection rule as v12)", final), ("Equation", meta["equation"]),
             ("Trained on", ", ".join(meta["trained_on"])), ("80% prediction range (+-)", round(meta["interval_halfwidth"], 2)),
             ("Run", dt.datetime.now().isoformat(timespec="seconds")), ("Log", str(logfile))]:
    ws5.append([k, v])
ws5.column_dimensions["A"].width = 36; ws5.column_dimensions["B"].width = 110
xl = out / "VO2max_v13_actual_vs_predicted.xlsx"; wb.save(xl)

(out / "metrics.json").write_text(json.dumps(dict(model=final, equation=meta["equation"], trained_on=meta["trained_on"],
                                                  metrics={r.group: {k: r[k] for k in M.columns if k != "group"} for _, r in M.iterrows()},
                                                  runtime_s=round(time.time() - t0, 1), log=str(logfile)), indent=2, default=float), encoding="utf-8")
log.info("Per-athlete:\n%s", res[["athlete", "vo2_range", "selected_for_training", "vo2max", "pred_honest", "diff"]].round(1).to_string(index=False))
log.info("Excel: %s | done in %.0f s", xl, time.time() - t0)
