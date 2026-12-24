"""v15-HR final: Huber on [bmi, slope_norm, hr_rest] (slope_norm = slope / (maxHR - restHR)), trained on CPET labels.
Full metrics (LOAO of this setup) + saved model + Excel in the main folder."""
import json, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from scipy import stats
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
F = pd.read_csv("output/features_hr.csv").set_index("athlete"); N = list(F.index); CP = [a for a in N if F.loc[a, "label"] == "cpet"]; y = F.vo2max
f = ["bmi", "slope_norm", "hr_rest_in"]
mk = lambda: make_pipeline(StandardScaler(), HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=2000))
pred = {i: float(mk().fit(F.loc[[a for a in CP if a != i], f], y[[a for a in CP if a != i]]).predict(F.loc[[i], f])[0]) for i in N}
final = mk().fit(F.loc[CP, f], y[CP]); sc, hb = final.steps[0][1], final.steps[1][1]
c = hb.coef_ / sc.scale_; b = hb.intercept_ - c @ sc.mean_
eq = f"VO2max = {b:.3f} {c[0]:+.4f} x BMI {c[1]:+.2f} x [slope / (maxHR - restHR)] {c[2]:+.4f} x restHR"
print(eq)
pickle.dump(dict(sklearn_pipeline=final, features=f, equation=eq, note="slope_norm = slope/(hr_max - hr_rest); hr_rest = resting HR; hr_max = max HR"), open("models/vo2max_v15_hr_model.pkl", "wb"))
r = F.loc[N, ["label", "type", "vo2max", "bmi", "slope", "hr_max_in", "hr_rest_in", "slope_norm"]].reset_index()
r["pred"] = r.athlete.map(pred); r["diff"] = r.pred - r.vo2max
def met(p, a):
    e = p - a
    d = dict(n=len(e), MAE=np.mean(abs(e)), RMSD=np.sqrt(np.mean(e**2)), bias=np.mean(e), median_abs=np.median(abs(e)), max_abs=np.max(abs(e)),
             MAPE_pct=100*np.mean(abs(e)/a), accuracy_pct=100-100*np.mean(abs(e)/a), SD_diff=np.std(e, ddof=1), pearson_r=np.corrcoef(a, p)[0, 1],
             R2=1-np.sum(e**2)/np.sum((a-a.mean())**2), spearman=stats.spearmanr(a, p)[0],
             CCC=2*np.cov(a, p, bias=True)[0, 1]/(a.var()+p.var()+(a.mean()-p.mean())**2), SEE=np.sqrt(np.sum(e**2)/max(len(e)-2, 1)))
    d["LoA_low"], d["LoA_high"] = d["bias"]-1.96*d["SD_diff"], d["bias"]+1.96*d["SD_diff"]
    for k in (2, 3, 5): d[f"within_{k}_pct"] = 100*np.mean(abs(e) <= k)
    return {k: float(v) for k, v in d.items()}
G = {"All 21": r, "CPET-labelled (17)": r[r.label == "cpet"], "Free-training CPET (13)": r[(r.type == "free_training") & (r.label == "cpet")],
     "Ramp-test (4)": r[r.type == "ramp_test"], "labels.csv (4)": r[r.label != "cpet"]}
M = pd.DataFrame([dict(group=k, **met(x.pred.to_numpy(), x.vo2max.to_numpy())) for k, x in G.items()]); M.to_csv("output/v15_hr_metrics.csv", index=False)
pd.set_option("display.width", 250); print(M.set_index("group").T.round(3).to_string())
wb = Workbook(); ws = wb.active; ws.title = "Predictions"; HF = PatternFill("solid", fgColor="1F4E78")
def head(row):
    for cc in row: cc.font = Font(bold=True, color="FFFFFF"); cc.fill = HF; cc.alignment = Alignment(wrap_text=True)
ws.append(["Athlete", "Actual VO2max", "Predicted VO2max", "Difference (Pred - Actual)", "Absolute difference", "% difference", "BMI",
           "Resting HR (input)", "Max HR (input)", "Slope (bpm/RMS)", "Label source", "Session type"])
for _, x in r.sort_values("vo2max").iterrows():
    ws.append([x.athlete, round(x.vo2max, 1), round(x.pred, 1), round(x["diff"], 1), round(abs(x["diff"]), 1), round(x["diff"]/x.vo2max, 3),
               round(x.bmi, 2), round(x.hr_rest_in, 1), round(x.hr_max_in, 1), round(x.slope, 4), "CPET" if x.label == "cpet" else "labels.csv", x.type])
head(ws[1]); n = ws.max_row
for row in ws.iter_rows(min_row=2, min_col=6, max_col=6):
    for cc in row: cc.number_format = "0.0%"
for op, fm, col in (("lessThanOrEqual", ["2"], "C6EFCE"), ("between", ["2.0001", "5"], "FFEB9C"), ("greaterThan", ["5"], "FFC7CE")):
    ws.conditional_formatting.add(f"E2:E{n}", CellIsRule(operator=op, formula=fm, fill=PatternFill("solid", fgColor=col)))
for col, wd in zip("ABCDEFGHIJKL", [18, 10, 10, 12, 10, 9, 8, 10, 10, 10, 11, 13]): ws.column_dimensions[col].width = wd
ws.freeze_panes = "B2"; ws.append([]); ws.append(["Predicted = leave-one-athlete-out (model never saw the athlete). Max HR = CPET peak HR (wearable 99.5th pct if no CPET); resting HR = lowest 5-min mean in wearable data."])
w2 = wb.create_sheet("Accuracy metrics"); w2.append(list(M.columns)); head(w2[1])
for _, x in M.iterrows(): w2.append([round(v, 3) if isinstance(v, float) else v for v in x])
w2.column_dimensions["A"].width = 26
w3 = wb.create_sheet("Model")
for k, v in [("Model", "Huber robust linear regression"), ("Equation", eq), ("Inputs", "BMI, resting HR, max HR, wearable HR+RMS (slope)"),
             ("Trained on", ", ".join(CP))]: w3.append([k, v])
w3.column_dimensions["A"].width = 12; w3.column_dimensions["B"].width = 140
wb.save(Path("..") / "VO2max_v15_HR_inputs_actual_vs_predicted.xlsx"); wb.save("output/VO2max_v15_HR_inputs_actual_vs_predicted.xlsx")
json.dump(dict(equation=eq, features=f, metrics=M.set_index("group").to_dict("index")), open("models/vo2max_v15_hr_model.json", "w"), indent=2, default=float)
print(r[["athlete", "label", "vo2max", "pred", "diff"]].round(1).to_string(index=False))
