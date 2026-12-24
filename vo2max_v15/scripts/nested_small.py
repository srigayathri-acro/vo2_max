"""Fully nested LOAO over a SMALL physiological shortlist (fewer choices = less selection over-fitting)."""
import sys, runpy, numpy as np, pandas as pd
sys.argv = ["x"]
g = {"__file__": str(__import__("pathlib").Path("scripts/run_v15.py").resolve()), "__name__": "head"}
src = open("scripts/run_v15.py", encoding="utf-8").read()
src = src[: src.index("# 1) every setup")]                      # reuse data + model code only
exec(compile(src, "run_v15_head", "exec"), g)
TABLES, NAMES, loo, Reg, train_pool = g["TABLES"], g["NAMES"], g["loo"], g["Reg"], g["train_pool"]
SHORT = {}
for f_name, f in (("bmi+slope", ["bmi", "slope"]), ("bmi+slope+hr_rest", ["bmi", "slope", "hr_rest"]), ("bmi+slope+hr_max+hr_rest", ["bmi", "slope", "hr_max", "hr_rest"])):
    for kind in ("ols", "huber"):
        for tr in ("all labels", "CPET labels only"):
            SHORT[f"+-120d | {f_name} | {kind} | {tr}"] = ("+-120d", f, kind, tr)
y = TABLES["+-120d"].set_index("athlete").vo2max
def mae(p, names): return np.mean([abs(p[a] - y[a]) for a in names])
pred, ch = {}, {}
for i in NAMES:
    rest = [a for a in NAMES if a != i]
    best = min(SHORT, key=lambda k: mae(loo(SHORT[k], rest), rest))
    w, f, kind, tr = SHORT[best]; T = TABLES[w].set_index("athlete")
    pred[i] = float(Reg(kind, f).fit(T.loc[train_pool(tr, rest)].reset_index()).predict(T.loc[[i]].reset_index())[0]); ch[i] = best
    print(i, round(pred[i], 1), best, flush=True)
r = pd.DataFrame(dict(athlete=NAMES, vo2max=[y[a] for a in NAMES], pred=[pred[a] for a in NAMES], choice=[ch[a] for a in NAMES]))
r["label"] = TABLES["+-120d"].set_index("athlete").loc[NAMES, "label"].values
r["diff"] = r.pred - r.vo2max; r.to_csv("output/nested_small_predictions.csv", index=False)
for g_, x in (("all", r), ("cpet", r[r.label == "cpet"])):
    e = x["diff"]; print(g_, "MAE %.2f RMSD %.2f within5 %.0f%%" % (e.abs().mean(), np.sqrt((e**2).mean()), 100*(e.abs() <= 5).mean()))
