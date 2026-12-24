"""v15: VO2max from HR, RMS, max HR, resting HR (+ BMI). Search over inputs, data windows, regression types and training
labels, scored by FULLY NESTED leave-one-athlete-out (the setup is chosen inside each fold). Saves model, Excel, metrics."""
from __future__ import annotations
import json, logging, pickle, sys, time, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from vo2.featlib import table

out = ROOT / "output"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / f"v15_{time.strftime('%Y%m%d_%H%M%S')}.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(); t0 = time.time()

# ---------------- data ----------------
TABLES = {}
for days in (60, 120, None):
    T = table(days)
    T["hr_ratio"] = T.hr_max / T.hr_rest                      # Uth-style HRmax/HRrest
    T["uth_vo2"] = 15.3 * T.hr_ratio                          # Uth et al. 2004 formula, mL/kg/min
    T["hr_reserve"] = T.hr_max - T.hr_rest
    T["slope_x_bmi"] = T.slope * T.bmi
    T = T.sort_values("athlete").reset_index(drop=True)
    TABLES["all" if days is None else f"+-{days}d"] = T
    T.to_csv(out / f"features_{'all' if days is None else days}.csv", index=False)
NAMES = list(TABLES["+-120d"].athlete)
CPET = set(TABLES["+-120d"].query("label == 'cpet'").athlete)


# ---------------- models ----------------
class Reg:
    """kind: ols | huber | ridge | gpr | et, on feature list f."""
    def __init__(self, kind, f): self.kind, self.f = kind, list(f)
    def _mk(self):
        k = self.kind
        if k in ("ols", "ridge1", "ridge5"):
            from sklearn.linear_model import Ridge
            return make_pipeline(StandardScaler(), Ridge(alpha={"ols": 1e-8, "ridge1": 1.0, "ridge5": 5.0}[k]))
        if k == "ridge": return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
        if k == "huber": return make_pipeline(StandardScaler(), HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=2000))
        if k == "gpr": return make_pipeline(StandardScaler(), GaussianProcessRegressor(ConstantKernel() * RBF(np.ones(len(self.f))) + WhiteKernel(), normalize_y=True, random_state=0))
        if k == "et": return ExtraTreesRegressor(300, min_samples_leaf=2, random_state=0)
    def fit(self, d):
        self.m = self._mk().fit(d[self.f].to_numpy(float), d.vo2max.to_numpy(float)); return self
    def predict(self, d): return self.m.predict(d[self.f].to_numpy(float))
    def equation(self):
        if self.kind in ("gpr", "et"): return f"{self.kind} on {self.f}"
        sc, rg = self.m.steps[0][1], self.m.steps[-1][1]
        c = rg.coef_ / sc.scale_; b = rg.intercept_ - c @ sc.mean_
        return f"VO2max = {b:.3f} " + " ".join(f"{x:+.4f} x {n}" for x, n in zip(c, self.f))


INPUTS = {
    "slope": ["slope"], "bmi+slope": ["bmi", "slope"],
    "slope+hr_rest": ["slope", "hr_rest"], "slope+hr_max": ["slope", "hr_max"], "slope+hr_ratio": ["slope", "hr_ratio"],
    "bmi+slope+hr_rest": ["bmi", "slope", "hr_rest"], "bmi+slope+hr_max": ["bmi", "slope", "hr_max"],
    "bmi+slope+hr_ratio": ["bmi", "slope", "hr_ratio"], "bmi+slope+hr_reserve": ["bmi", "slope", "hr_reserve"],
    "bmi+slope+hr_max+hr_rest": ["bmi", "slope", "hr_max", "hr_rest"],
    "ramp+bmi+slope": ["ramp", "bmi", "slope"], "ramp+bmi+slope+hr_rest": ["ramp", "bmi", "slope", "hr_rest"],
    "ramp+bmi+slope+hr_ratio": ["ramp", "bmi", "slope", "hr_ratio"],
    "uth formula input": ["uth_vo2"], "bmi+uth": ["bmi", "uth_vo2"],
}
SETUPS = {}
for w in TABLES:
    for iname, f in INPUTS.items():
        for kind in ("ols", "ridge1", "ridge5"):
            for tr in ("all labels", "CPET labels only"):
                SETUPS[f"{w} | {iname} | {kind} | train: {tr}"] = (w, f, kind, tr)
EXTRA = {}                                                   # slower non-linear models, reported as fixed setups only
for w in TABLES:
    EXTRA[f"{w} | bmi+slope+hr_max+hr_rest | gpr | train: all labels"] = (w, ["bmi", "slope", "hr_max", "hr_rest"], "gpr", "all labels")
    EXTRA[f"{w} | bmi+slope+hr_max+hr_rest | et | train: all labels"] = (w, ["bmi", "slope", "hr_max", "hr_rest"], "et", "all labels")
    EXTRA[f"{w} | ramp+bmi+slope+hr_rest | gpr | train: CPET labels only"] = (w, ["ramp", "bmi", "slope", "hr_rest"], "gpr", "CPET labels only")
    for iname in ("bmi+slope", "bmi+slope+hr_rest", "ramp+bmi+slope+hr_rest"):
        for tr in ("all labels", "CPET labels only"):
            EXTRA[f"{w} | {iname} | huber | train: {tr}"] = (w, INPUTS[iname], "huber", tr)
FAST = {"ols": 0.0, "ridge1": 1.0, "ridge5": 5.0}       # penalty in standardised units; intercept not penalised


def fast_fit(X, y, alpha):
    mu, sd = X.mean(0), np.where(X.std(0) == 0, 1, X.std(0))
    A = np.c_[np.ones(len(X)), (X - mu) / sd]; P = alpha * np.eye(A.shape[1]); P[0, 0] = 0
    K = np.linalg.solve(A.T @ A + P + 1e-10 * np.eye(A.shape[1]), A.T)
    return mu, sd, K @ y, A, K


def fast_loo(setup, names):
    """exact leave-one-out for linear/ridge (hat-matrix shortcut): e_i / (1 - h_ii)."""
    w, f, kind, tr = setup; T = TABLES[w].set_index("athlete")
    pool = train_pool(tr, names)
    X, y = T.loc[pool, f].to_numpy(float), T.loc[pool, "vo2max"].to_numpy(float)
    mu, sd, beta, A, K = fast_fit(X, y, FAST[kind])
    h = np.einsum("ij,ji->i", A, K); fit = A @ beta
    p = dict(zip(pool, y - (y - fit) / (1 - h)))
    others = [a for a in names if a not in p]
    if others:
        Xo = T.loc[others, f].to_numpy(float)
        p.update(zip(others, np.c_[np.ones(len(Xo)), (Xo - mu) / sd] @ beta))
    return p


def train_pool(tr, names):
    return [a for a in names if tr == "all labels" or a in CPET]


def loo(setup, names):
    """predictions for every athlete in `names`, each from a model trained on the others (subject to the label rule)."""
    w, f, kind, tr = setup
    if kind in FAST:
        return fast_loo(setup, names)
    T = TABLES[w].set_index("athlete"); p = {}
    for i in names:
        pool = [a for a in train_pool(tr, names) if a != i]
        m = Reg(kind, f).fit(T.loc[pool].reset_index())
        p[i] = float(m.predict(T.loc[[i]].reset_index())[0])
    return p


def mae(p, names): y = TABLES["all"].set_index("athlete").vo2max; return float(np.mean([abs(p[a] - y[a]) for a in names]))


# 1) every setup, plain LOAO
fixed = {}
for k, s in {**SETUPS, **EXTRA}.items():
    fixed[k] = loo(s, NAMES)
F = pd.DataFrame([dict(setup=k, MAE_all=mae(p, NAMES), MAE_cpet=mae(p, sorted(CPET))) for k, p in fixed.items()]).sort_values("MAE_all")
F.to_csv(out / "setup_comparison.csv", index=False)
log.info("Top fixed setups (LOAO, optimistic because the best of %d is picked):\n%s", len(F), F.head(15).round(3).to_string(index=False))

# 2) fully nested: inner LOO on the 20 others picks the setup (linear setups; fast)
nested, choice = {}, {}
for i in NAMES:
    rest = [a for a in NAMES if a != i]
    best = min(SETUPS, key=lambda k: mae(loo(SETUPS[k], rest), rest))
    w, f, kind, tr = SETUPS[best]; T = TABLES[w].set_index("athlete")
    nested[i] = float(Reg(kind, f).fit(T.loc[[a for a in train_pool(tr, rest)]].reset_index()).predict(T.loc[[i]].reset_index())[0])
    choice[i] = best; log.info("nested %-16s -> %s", i, best)

# 3) final model = setup with the best LOO on all athletes (same rule the nested folds used)
final_key = min(SETUPS, key=lambda k: mae(fixed[k], NAMES))
w, f, kind, tr = SETUPS[final_key]; T = TABLES[w]
final = Reg(kind, f).fit(T[T.athlete.isin(train_pool(tr, NAMES))])
log.info("FINAL: %s\n  %s", final_key, final.equation())
with open(ROOT / "models" / "vo2max_v15_model.pkl", "wb") as fh:
    pickle.dump(dict(model=final, setup=final_key, features=f, window=w), fh)

res = T[["athlete", "type", "label", "vo2max", "data_used", "hours", "slope", "hr_rest", "hr_max", "bmi"]].copy()
res["pred"] = res.athlete.map(nested); res["pred_fixed_final"] = res.athlete.map(fixed[final_key])
res["pred_final_fit"] = final.predict(T); res["nested_choice"] = res.athlete.map(choice); res["diff"] = res.pred - res.vo2max
res.round(3).to_csv(out / "v15_predictions.csv", index=False)


def metrics(p, a):
    e = p - a
    m = dict(n=len(e), MAE=np.mean(abs(e)), RMSD_RMSE=np.sqrt(np.mean(e ** 2)), bias=np.mean(e), median_abs=np.median(abs(e)),
             max_abs=np.max(abs(e)), MAPE_pct=100 * np.mean(abs(e) / a), accuracy_pct=100 - 100 * np.mean(abs(e) / a),
             SD_diff=np.std(e, ddof=1), pearson_r=np.corrcoef(a, p)[0, 1], R2=1 - np.sum(e ** 2) / np.sum((a - a.mean()) ** 2),
             spearman=stats.spearmanr(a, p)[0], CCC=2 * np.cov(a, p, bias=True)[0, 1] / (a.var() + p.var() + (a.mean() - p.mean()) ** 2),
             SEE=np.sqrt(np.sum(e ** 2) / max(len(e) - 2, 1)))
    m["LoA_low"], m["LoA_high"] = m["bias"] - 1.96 * m["SD_diff"], m["bias"] + 1.96 * m["SD_diff"]
    for c in (2, 3, 5): m[f"within_{c}_pct"] = 100 * np.mean(abs(e) <= c)
    return {k: float(v) for k, v in m.items()}


G = {"All 21": res, "CPET-labelled (17)": res[res.label == "cpet"], "Free-training (17)": res[res.type == "free_training"],
     "Free-training, CPET-labelled (13)": res[(res.type == "free_training") & (res.label == "cpet")],
     "Ramp-test (4)": res[res.type == "ramp_test"], "labels.csv labels (4)": res[res.label != "cpet"]}
M = pd.DataFrame([dict(group=g, estimate=e, **metrics(r[c].to_numpy(), r.vo2max.to_numpy()))
                  for g, r in G.items() for e, c in (("fully nested (honest)", "pred"), ("LOAO of final setup", "pred_fixed_final"))])
M.to_csv(out / "v15_accuracy_metrics.csv", index=False)
pd.set_option("display.width", 260)
log.info("\n%s", M[M.estimate.str.startswith("fully")].drop(columns="estimate").set_index("group").T.round(3).to_string())

# plot
fig, ax = plt.subplots(1, 2, figsize=(13, 6))
for t, c in (("free_training", "tab:blue"), ("ramp_test", "tab:red")):
    x = res[res.type == t]; ax[0].scatter(x.vo2max, x.pred, c=c, label=t)
for _, x in res.iterrows(): ax[0].annotate(x.athlete.split()[0] + ("*" if x.label != "cpet" else ""), (x.vo2max, x.pred), fontsize=7)
lo, hi = 22, 72; ax[0].plot([lo, hi], [lo, hi], "k-"); ax[0].fill_between([lo, hi], [lo - 5, hi - 5], [lo + 5, hi + 5], alpha=.12, color="green", label="+-5")
ax[0].set_xlabel("Actual VO2max"); ax[0].set_ylabel("Predicted (nested, athlete unseen)"); ax[0].legend(); ax[0].set_title("v15  (* = labels.csv label)")
mn = (res.vo2max + res.pred) / 2; ax[1].scatter(mn, res["diff"]); b, s = res["diff"].mean(), res["diff"].std()
for y, ls in ((b, "-"), (b + 1.96 * s, "--"), (b - 1.96 * s, "--")): ax[1].axhline(y, color="k", ls=ls)
ax[1].set_xlabel("Mean of actual and predicted"); ax[1].set_ylabel("Predicted - actual"); ax[1].set_title("Bland-Altman")
fig.savefig(out / "v15_pred_vs_actual.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# Excel
wb = Workbook(); ws = wb.active; ws.title = "Predictions"; HF = PatternFill("solid", fgColor="1F4E78")
def head(row):
    for c in row: c.font = Font(bold=True, color="FFFFFF"); c.fill = HF; c.alignment = Alignment(wrap_text=True, vertical="center")
ws.append(["Athlete", "Actual VO2max", "Predicted VO2max", "Difference (Pred - Actual)", "Absolute difference", "% difference",
           "Session type", "Label source", "Slope (bpm/RMS)", "Resting HR", "Max HR", "BMI", "Wearable data used", "Hours"])
for _, r in res.sort_values("vo2max").iterrows():
    ws.append([r.athlete, round(r.vo2max, 1), round(r.pred, 1), round(r["diff"], 1), round(abs(r["diff"]), 1), round(r["diff"] / r.vo2max, 3),
               r.type, "CPET workbook" if r.label == "cpet" else "labels.csv", round(r.slope, 4), round(r.hr_rest, 1), round(r.hr_max, 1),
               round(r.bmi, 2), r.data_used, round(r.hours, 1)])
head(ws[1]); n = ws.max_row
for row in ws.iter_rows(min_row=2, min_col=6, max_col=6):
    for c in row: c.number_format = "0.0%"
Gf, Af, Rf = (PatternFill("solid", fgColor=x) for x in ("C6EFCE", "FFEB9C", "FFC7CE"))
ws.conditional_formatting.add(f"E2:E{n}", CellIsRule(operator="lessThanOrEqual", formula=["2"], fill=Gf))
ws.conditional_formatting.add(f"E2:E{n}", CellIsRule(operator="between", formula=["2.0001", "5"], fill=Af))
ws.conditional_formatting.add(f"E2:E{n}", CellIsRule(operator="greaterThan", formula=["5"], fill=Rf))
for col, wd in zip("ABCDEFGHIJKLMN", [18, 10, 10, 12, 10, 9, 13, 14, 10, 9, 9, 8, 16, 8]): ws.column_dimensions[col].width = wd
ws.freeze_panes = "B2"; ws.append([]); ws.append(["Predicted = fully nested leave-one-athlete-out: each athlete predicted by a model (and model choice) that never saw them."])
ws2 = wb.create_sheet("Accuracy metrics"); ws2.append(list(M.columns)); head(ws2[1])
for _, r in M.iterrows(): ws2.append([round(v, 3) if isinstance(v, float) else v for v in r])
ws2.column_dimensions["A"].width = 32; ws2.column_dimensions["B"].width = 22
ws3 = wb.create_sheet("Setup comparison"); ws3.append(list(F.columns)); head(ws3[1])
for _, r in F.iterrows(): ws3.append([r.setup, round(r.MAE_all, 3), round(r.MAE_cpet, 3)])
ws3.column_dimensions["A"].width = 75
ws4 = wb.create_sheet("Model")
for k, v in [("Final setup", final_key), ("Equation", final.equation()), ("Inputs", ", ".join(f)), ("Trained on", ", ".join(train_pool(tr, NAMES)))]:
    ws4.append([k, v])
ws4.column_dimensions["A"].width = 14; ws4.column_dimensions["B"].width = 150
xl = ROOT.parent / "VO2max_v15_actual_vs_predicted.xlsx"; wb.save(xl); wb.save(out / xl.name)
(out / "v15_metrics.json").write_text(json.dumps(dict(final=final_key, equation=final.equation(),
    metrics={r.group: {k: r[k] for k in M.columns if k not in ("group", "estimate")} for _, r in M[M.estimate.str.startswith("fully")].iterrows()}),
    indent=2, default=float), encoding="utf-8")
log.info("Excel %s | %.0f s", xl, time.time() - t0)
print(res[["athlete", "label", "vo2max", "pred", "diff", "nested_choice"]].round(1).to_string(index=False))
