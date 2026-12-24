"""Final v15 model (Huber regression, BMI + slope [+ resting HR], trained on CPET-verified labels, +-120 d data) +
metrics from the fully nested shortlist predictions + Excel in the main folder."""
import sys, json, pickle, numpy as np, pandas as pd
from pathlib import Path
g = {"__file__": str(Path("scripts/run_v15.py").resolve()), "__name__": "head"}
src = open("scripts/run_v15.py", encoding="utf-8").read(); exec(compile(src[: src.index("# 1) every setup")], "head", "exec"), g)
TABLES, NAMES, Reg, train_pool, loo = g["TABLES"], g["NAMES"], g["Reg"], g["train_pool"], g["loo"]
from scipy import stats
from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
y = TABLES["+-120d"].set_index("athlete").vo2max
cands = {"bmi+slope": ["bmi", "slope"], "bmi+slope+hr_rest": ["bmi", "slope", "hr_rest"]}
sc = {k: np.mean([abs(p - y[a]) for a, p in loo(("+-120d", f, "huber", "CPET labels only"), NAMES).items()]) for k, f in cands.items()}
fname = min(sc, key=sc.get); f = cands[fname]
T = TABLES["+-120d"]; m = Reg("huber", f).fit(T[T.athlete.isin(train_pool("CPET labels only", NAMES))])
eq = m.equation(); print("FINAL", fname, eq, sc)
pickle.dump(dict(sklearn_pipeline=m.m, features=f, window_days=120, train="CPET-verified labels", equation=eq), open("models/vo2max_v15_model.pkl", "wb"))
r = pd.read_csv("output/nested_small_predictions.csv").merge(T[["athlete", "type", "slope", "hr_rest", "hr_max", "bmi", "hours", "data_used"]], on="athlete")
r["final_fit"] = m.predict(T.set_index("athlete").loc[r.athlete].reset_index())

def metrics(p, a):
    e = p - a
    d = dict(n=len(e), MAE=np.mean(abs(e)), RMSD=np.sqrt(np.mean(e**2)), bias=np.mean(e), median_abs=np.median(abs(e)), max_abs=np.max(abs(e)),
             MAPE_pct=100*np.mean(abs(e)/a), accuracy_pct=100-100*np.mean(abs(e)/a), SD_diff=np.std(e, ddof=1),
             pearson_r=np.corrcoef(a, p)[0, 1], R2=1-np.sum(e**2)/np.sum((a-a.mean())**2), spearman=stats.spearmanr(a, p)[0],
             CCC=2*np.cov(a, p, bias=True)[0, 1]/(a.var()+p.var()+(a.mean()-p.mean())**2), SEE=np.sqrt(np.sum(e**2)/max(len(e)-2, 1)))
    d["LoA_low"], d["LoA_high"] = d["bias"]-1.96*d["SD_diff"], d["bias"]+1.96*d["SD_diff"]
    for c in (2, 3, 5): d[f"within_{c}_pct"] = 100*np.mean(abs(e) <= c)
    return {k: float(v) for k, v in d.items()}
G = {"All 21": r, "CPET-labelled (17)": r[r.label == "cpet"], "Free-training (17)": r[r.type == "free_training"],
     "Free-training CPET-labelled (13)": r[(r.type == "free_training") & (r.label == "cpet")], "Ramp-test (4)": r[r.type == "ramp_test"],
     "labels.csv labels (4)": r[r.label != "cpet"]}
M = pd.DataFrame([dict(group=k, **metrics(x.pred.to_numpy(), x.vo2max.to_numpy())) for k, x in G.items()])
M.to_csv("output/v15_final_metrics.csv", index=False); pd.set_option("display.width", 250)
print(M.set_index("group").T.round(3).to_string())
fig, ax = plt.subplots(figsize=(7, 7))
for t, c in (("free_training", "tab:blue"), ("ramp_test", "tab:red")):
    x = r[r.type == t]; ax.scatter(x.vo2max, x.pred, c=c, label=t)
for _, x in r.iterrows(): ax.annotate(x.athlete.split()[0] + ("*" if x.label != "cpet" else ""), (x.vo2max, x.pred), fontsize=7)
ax.plot([22, 72], [22, 72], "k-"); ax.fill_between([22, 72], [17, 67], [27, 77], alpha=.12, color="green", label="+-5")
ax.set_xlabel("Actual VO2max"); ax.set_ylabel("Predicted (fully nested)"); ax.legend(); ax.set_title("v15 Huber (* labels.csv)")
fig.savefig("output/v15_pred_vs_actual.png", dpi=130, bbox_inches="tight")
wb = Workbook(); ws = wb.active; ws.title = "Predictions"; HF = PatternFill("solid", fgColor="1F4E78")
def head(row):
    for c in row: c.font = Font(bold=True, color="FFFFFF"); c.fill = HF; c.alignment = Alignment(wrap_text=True)
ws.append(["Athlete", "Actual VO2max", "Predicted VO2max", "Difference (Pred - Actual)", "Absolute difference", "% difference", "Session type",
           "Label source", "Slope (bpm/RMS)", "Resting HR", "Max HR", "BMI", "Hours", "Final-model fit (saw this athlete)"])
for _, x in r.sort_values("vo2max").iterrows():
    ws.append([x.athlete, round(x.vo2max, 1), round(x.pred, 1), round(x["diff"], 1), round(abs(x["diff"]), 1), round(x["diff"]/x.vo2max, 3), x.type,
               "CPET workbook" if x.label == "cpet" else "labels.csv", round(x.slope, 4), round(x.hr_rest, 1), round(x.hr_max, 1), round(x.bmi, 2),
               round(x.hours, 1), round(x.final_fit, 1)])
head(ws[1]); n = ws.max_row
for row in ws.iter_rows(min_row=2, min_col=6, max_col=6):
    for c in row: c.number_format = "0.0%"
for op, fm, col in (("lessThanOrEqual", ["2"], "C6EFCE"), ("between", ["2.0001", "5"], "FFEB9C"), ("greaterThan", ["5"], "FFC7CE")):
    ws.conditional_formatting.add(f"E2:E{n}", CellIsRule(operator=op, formula=fm, fill=PatternFill("solid", fgColor=col)))
for c, wd in zip("ABCDEFGHIJKLMN", [18, 10, 10, 12, 10, 9, 13, 14, 10, 9, 9, 8, 8, 14]): ws.column_dimensions[c].width = wd
ws.freeze_panes = "B2"; ws.append([]); ws.append(["Predicted = fully nested leave-one-athlete-out (model AND model choice never saw the athlete)."])
w2 = wb.create_sheet("Accuracy metrics"); w2.append(list(M.columns)); head(w2[1])
for _, x in M.iterrows(): w2.append([round(v, 3) if isinstance(v, float) else v for v in x])
w2.column_dimensions["A"].width = 32
w3 = wb.create_sheet("Model")
for k, v in [("Model", "Huber robust linear regression"), ("Equation", eq), ("Inputs", ", ".join(f)),
             ("Wearable data", "60-s windows within +-120 days of the CPET test; slope = HR vs RMS (RMS 50-700)"),
             ("Trained on", ", ".join(train_pool("CPET labels only", NAMES)))]:
    w3.append([k, v])
w3.column_dimensions["A"].width = 14; w3.column_dimensions["B"].width = 140
p = Path("..") / "VO2max_v15_actual_vs_predicted.xlsx"; wb.save(p); wb.save("output/VO2max_v15_actual_vs_predicted.xlsx")
json.dump(dict(model="huber", features=f, equation=eq, metrics=M.set_index("group").to_dict("index")), open("models/vo2max_v15_model.json", "w"), indent=2, default=float)
print(r[["athlete", "label", "vo2max", "pred", "diff"]].round(1).to_string(index=False))
