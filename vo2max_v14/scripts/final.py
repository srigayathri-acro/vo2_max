"""v14 step 3: FULLY NESTED evaluation of the shortlisted setups (the setup itself is chosen inside each LOAO fold),
train the final model, save it, and write the Excel report.     python scripts/final.py"""
from __future__ import annotations
import json, logging, pickle, sys, time, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / f"final_{time.strftime('%Y%m%d_%H%M%S')}.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger()
out = ROOT / "output"; (ROOT / "models").mkdir(exist_ok=True)

HR = ["slope", "slope_huber", "hr_at_100", "hr_at_300", "hr_rest", "hr_p10", "hr_p50", "hr_max",
      "hr_reserve", "uth", "pulse", "rms_p50", "frac_hr_gt_160", "corr_hr_rms"]       # slope_binned dropped (undefined for ramp tests)
AN = ["bmi", "age", "sex_f", "weight_kg", "height_cm"]


class Model:
    """kind: 'ridge' = RidgeCV on all HR+body features (standardised), or a plain least-squares equation on `feats`."""
    def __init__(self, kind, feats): self.kind, self.feats = kind, list(feats)
    def fit(self, d):
        X = d[self.feats].astype(float); self.med = X.median(); X = X.fillna(self.med).to_numpy(); y = d.vo2max.to_numpy(float)
        if self.kind == "ridge":
            self.m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))).fit(X, y)
        else:
            A = np.c_[np.ones(len(X)), X]; self.coef = np.linalg.lstsq(A, y, rcond=None)[0]
        return self
    def predict(self, d):
        X = d[self.feats].astype(float).fillna(self.med).to_numpy()
        return self.m.predict(X) if self.kind == "ridge" else np.c_[np.ones(len(X)), X] @ self.coef
    def equation(self):
        if self.kind == "ridge":
            sc, rg = self.m.named_steps["standardscaler"], self.m.named_steps["ridgecv"]
            c = rg.coef_ / sc.scale_; b = rg.intercept_ - c @ sc.mean_
            return f"VO2max = {b:.3f} " + " ".join(f"{x:+.5f} x {f}" for x, f in zip(c, self.feats)) + f"   (ridge alpha={rg.alpha_:.3g})"
        return f"VO2max = {self.coef[0]:.3f} " + " ".join(f"{x:+.4f} x {f}" for x, f in zip(self.coef[1:], self.feats))


SETUPS = {}
for days in (30, 60, 120):
    T = pd.read_csv(out / f"features_days_{days}.csv")
    for mname, kind, f in (("ridge all HR+body", "ridge", HR + AN), ("bmi+slope", "eq", ["bmi", "slope"]), ("slope", "eq", ["slope"])):
        SETUPS[f"+-{days} d | {mname}"] = (T, kind, f)
names = list(SETUPS[next(iter(SETUPS))][0].athlete)


def loo_preds(T, kind, f, idx):
    """LOO predictions for athletes `idx`, each model trained on idx minus that athlete."""
    p = {}
    for i in idx:
        tr = T[T.athlete.isin([a for a in idx if a != i])]
        p[i] = float(Model(kind, f).fit(tr).predict(T[T.athlete == i])[0])
    return p


# ---- 1. plain LOAO per setup (each setup fixed) ----
fixed = {}
for k, (T, kind, f) in SETUPS.items():
    p = loo_preds(T, kind, f, names); y = T.set_index("athlete").vo2max
    fixed[k] = pd.Series(p) - y.loc[list(p)]
    log.info("fixed setup %-32s LOAO MAE %.2f", k, fixed[k].abs().mean())

# ---- 2. fully nested: for each held-out athlete choose the setup by inner LOO on the other 20 ----
nested_pred, nested_choice = {}, {}
for i in names:
    rest = [a for a in names if a != i]; best = (np.inf, None)
    for k, (T, kind, f) in SETUPS.items():
        p = loo_preds(T, kind, f, rest); y = T.set_index("athlete").vo2max
        mae = np.mean([abs(p[a] - y[a]) for a in rest])
        if mae < best[0]: best = (mae, k)
    T, kind, f = SETUPS[best[1]]
    nested_pred[i] = float(Model(kind, f).fit(T[T.athlete.isin(rest)]).predict(T[T.athlete == i])[0]); nested_choice[i] = best[1]
    log.info("nested  %-16s chose %-30s", i, best[1])

# ---- 3. final setup = best by LOO on all athletes (same rule as inside the folds) ----
final_key = min(fixed, key=lambda k: fixed[k].abs().mean())
T, kind, f = SETUPS[final_key]
final = Model(kind, f).fit(T)
log.info("FINAL setup: %s\n  %s", final_key, final.equation())

lab = pd.read_csv(out / "labels.csv").set_index("athlete")
res = T[["athlete", "type", "label", "vo2max", "data_used", "hours", "slope", "bmi"]].copy()
res["pred_loao_final_setup"] = res.athlete.map(loo_preds(T, kind, f, names))
res["pred_nested"] = res.athlete.map(nested_pred); res["nested_choice"] = res.athlete.map(nested_choice)
res["pred_final_model_fit"] = final.predict(T)
res["diff"] = res.pred_nested - res.vo2max
res.round(3).to_csv(out / "final_predictions.csv", index=False)


def metrics(p, a):
    e = p - a; n = len(e)
    m = dict(n=n, MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e ** 2)), bias=np.mean(e), median_abs=np.median(np.abs(e)),
             max_abs=np.max(np.abs(e)), MAPE_pct=100 * np.mean(np.abs(e) / a), accuracy_pct=100 - 100 * np.mean(np.abs(e) / a),
             SD_diff=np.std(e, ddof=1), pearson_r=np.corrcoef(a, p)[0, 1], R2=1 - np.sum(e ** 2) / np.sum((a - a.mean()) ** 2),
             spearman=stats.spearmanr(a, p)[0],
             CCC=2 * np.cov(a, p, bias=True)[0, 1] / (a.var() + p.var() + (a.mean() - p.mean()) ** 2))
    m["LoA_low"], m["LoA_high"] = m["bias"] - 1.96 * m["SD_diff"], m["bias"] + 1.96 * m["SD_diff"]
    for c in (2, 3, 5): m[f"within_{c}_pct"] = 100 * np.mean(np.abs(e) <= c)
    return {k: float(v) for k, v in m.items()}


groups = {"All 21 (fully nested - headline)": res, "CPET-workbook labels (17)": res[res.label == "cpet"],
          "Free-training athletes": res[res.type == "free_training"], "Ramp-test athletes": res[res.type == "ramp_test"],
          "labels.csv labels (4)": res[res.label != "cpet"]}
M = []
for g, r in groups.items():
    M.append(dict(group=g, estimate="fully nested (honest)", **metrics(r.pred_nested.to_numpy(), r.vo2max.to_numpy())))
    M.append(dict(group=g, estimate="LOAO of final setup (slightly optimistic)", **metrics(r.pred_loao_final_setup.to_numpy(), r.vo2max.to_numpy())))
M = pd.DataFrame(M); M.to_csv(out / "final_accuracy_metrics.csv", index=False)
pd.set_option("display.width", 250)
log.info("\n%s", M[["group", "estimate", "n", "MAE", "RMSE", "bias", "within_2_pct", "within_3_pct", "within_5_pct", "accuracy_pct", "pearson_r"]].round(2).to_string(index=False))

with open(ROOT / "models" / "vo2max_v14_model.pkl", "wb") as fh:
    pickle.dump(dict(model=final, setup=final_key, features=f, data_window_days=int(final_key.split()[0][2:])), fh)
(ROOT / "models" / "vo2max_v14_model.json").write_text(json.dumps(dict(setup=final_key, equation=final.equation(), features=f,
    trained_on=names, nested_MAE=M.iloc[0].MAE, nested_within5_pct=M.iloc[0].within_5_pct), indent=2), encoding="utf-8")

# plot
fig, ax = plt.subplots(figsize=(7, 7))
for t, c in (("free_training", "tab:blue"), ("ramp_test", "tab:red")):
    x = res[res.type == t]; ax.scatter(x.vo2max, x.pred_nested, c=c, label=t)
for _, x in res.iterrows(): ax.annotate(x.athlete.split()[0], (x.vo2max, x.pred_nested), fontsize=7)
lo, hi = res[["vo2max", "pred_nested"]].min().min() - 3, res[["vo2max", "pred_nested"]].max().max() + 3
ax.plot([lo, hi], [lo, hi], "k-"); ax.fill_between([lo, hi], [lo - 5, hi - 5], [lo + 5, hi + 5], alpha=.12, color="green", label="+-5")
ax.set_xlabel("Actual VO2max (CPET)"); ax.set_ylabel("Predicted (athlete held out, nested)"); ax.legend(); ax.set_title("v14")
fig.savefig(out / "v14_pred_vs_actual.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# Excel
wb = Workbook(); ws = wb.active; ws.title = "Predictions"
H = PatternFill("solid", fgColor="1F4E78")
def head(row):
    for c in row: c.font = Font(bold=True, color="FFFFFF"); c.fill = H; c.alignment = Alignment(wrap_text=True, vertical="center")
ws.append(["Athlete", "Actual VO2max", "Predicted VO2max", "Difference (Pred - Actual)", "Absolute difference", "% difference",
           "Session type", "Label source", "Wearable data used", "Hours", "Final model fit (trained incl. this athlete)"])
for _, r in res.sort_values("vo2max").iterrows():
    ws.append([r.athlete, round(r.vo2max, 1), round(r.pred_nested, 1), round(r["diff"], 1), round(abs(r["diff"]), 1),
               round(r["diff"] / r.vo2max, 3), r.type, "CPET workbook" if r.label == "cpet" else "labels.csv", r.data_used,
               round(r.hours, 1), round(r.pred_final_model_fit, 1)])
head(ws[1]); n = ws.max_row
for row in ws.iter_rows(min_row=2, min_col=6, max_col=6):
    for c in row: c.number_format = "0.0%"
G, A, R = (PatternFill("solid", fgColor=x) for x in ("C6EFCE", "FFEB9C", "FFC7CE"))
ws.conditional_formatting.add(f"E2:E{n}", CellIsRule(operator="lessThanOrEqual", formula=["2"], fill=G))
ws.conditional_formatting.add(f"E2:E{n}", CellIsRule(operator="between", formula=["2.0001", "5"], fill=A))
ws.conditional_formatting.add(f"E2:E{n}", CellIsRule(operator="greaterThan", formula=["5"], fill=R))
for col, w in zip("ABCDEFGHIJK", [18, 10, 10, 12, 10, 9, 13, 14, 16, 8, 16]): ws.column_dimensions[col].width = w
ws.freeze_panes = "B2"
ws.append([]); ws.append(["Predicted VO2max = each athlete predicted by a model that never saw them (fully nested leave-one-athlete-out)."])

ws2 = wb.create_sheet("Accuracy metrics")
cols = [c for c in M.columns]
ws2.append(cols); head(ws2[1])
for _, r in M.iterrows(): ws2.append([round(v, 3) if isinstance(v, float) else v for v in r])
ws2.column_dimensions["A"].width = 34; ws2.column_dimensions["B"].width = 40

ws3 = wb.create_sheet("Setup comparison")
ws3.append(["Setup (data window | model)", "LOAO MAE", "Within ±5 %", "chosen in nested folds (times)"]); head(ws3[1])
cnt = pd.Series(nested_choice).value_counts()
for k, e in sorted(fixed.items(), key=lambda kv: kv[1].abs().mean()):
    ws3.append([k, round(e.abs().mean(), 3), round(100 * (e.abs() <= 5).mean(), 1), int(cnt.get(k, 0))])
ws3.column_dimensions["A"].width = 36
ex = out / "experiment_summary.csv"
if ex.exists():
    E = pd.read_csv(ex).dropna(subset=["MAE"]); ws4 = wb.create_sheet("Full experiment grid")
    ws4.append(list(E.columns)); head(ws4[1])
    for _, r in E.iterrows(): ws4.append([round(v, 3) if isinstance(v, float) else v for v in r])
    ws4.column_dimensions["C"].width = 38

ws5 = wb.create_sheet("Model")
for k, v in [("Final setup", final_key), ("Equation", final.equation()), ("Features", ", ".join(f)),
             ("Wearable data", f"windows within {final_key.split()[0]} of the CPET test date (athletes without a CPET date: all data)"),
             ("Trained on", ", ".join(names))]:
    ws5.append([k, v])
ws5.column_dimensions["A"].width = 18; ws5.column_dimensions["B"].width = 140
xl = ROOT.parent / "VO2max_v14_actual_vs_predicted.xlsx"; wb.save(xl); wb.save(out / xl.name)
log.info("Excel: %s", xl)
print(res[["athlete", "vo2max", "pred_nested", "diff", "nested_choice"]].round(1).to_string(index=False))
