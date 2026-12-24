"""Predict VO2max with the saved v13 model for every athlete (labelled pool + athletes without a label, e.g. Sri Gayathri).
Writes <main folder>/VO2max_predictions_all_athletes.xlsx"""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from vo2.config import load_config
from vo2.dataset import _windows
from vo2.features import athlete_features
from vo2.final import load_model

UNLABELLED = [dict(name="Sri Gayathri", wear_root="v9_wear", wearable_folder="Sri Gayathri", session_type="free_training")]

cfg = load_config()
model, meta = load_model(ROOT / "models" / "vo2max_model.pkl")
out = ROOT / "output"
pool = pd.read_csv(out / "predictions_all_athletes.csv")          # labelled athletes from run_all.py
pt = pd.read_csv(out / "pool_athlete_table.csv").set_index("athlete")

rows = []
for _, r in pool.iterrows():
    p = float(model.predict(pt.loc[[r.athlete]])[0])
    train = bool(r.selected_for_training)
    rows.append(dict(athlete=r.athlete, actual=r.vo2max, pred=p, slope=pt.loc[r.athlete, "slope"],
                     hours=pt.loc[r.athlete, "hours_used"], train=train,
                     note=(f"Used in training. Prediction when left out of training: {r.pred_honest:.1f}" if train else "Not used in training")))
for a in UNLABELLED:
    W = _windows(a, cfg, None)
    f = athlete_features(W["w"], cfg)
    p = float(model.predict(pd.DataFrame([f]))[0])
    hours = len(W["w"]) * cfg["windowing"]["step_s"] / 3600
    warn = ["No CPET VO2max available - prediction only"]
    lo, hi = pt["slope"].min(), pt["slope"].max()
    if not lo <= f["slope"] <= hi:
        warn.append(f"slope {f['slope']:.3f} is outside the range of the athletes used to build the model ({lo:.3f} to {hi:.3f}) - prediction is an extrapolation and NOT reliable")
    if hours < 20:
        warn.append(f"only {hours:.1f} h of wearable data (others have 20-450 h)")
    rows.append(dict(athlete=a["name"], actual=np.nan, pred=p, slope=f["slope"], hours=hours, train=False, note="; ".join(warn)))

wb = Workbook(); ws = wb.active; ws.title = "Predictions"
ws.append(["Athlete", "Actual VO2max (CPET)", "Predicted VO2max", "Difference (Pred - Actual)", "Absolute difference",
           "Used in training?", "Slope (HR per RMS)", "Wearable hours", "Note"])
for r in rows:
    has = np.isfinite(r["actual"])
    ws.append([r["athlete"], round(r["actual"], 1) if has else None, round(r["pred"], 1),
               round(r["pred"] - r["actual"], 1) if has else None, round(abs(r["pred"] - r["actual"]), 1) if has else None,
               "Yes" if r["train"] else "No", round(r["slope"], 4), round(r["hours"], 1), r["note"]])
n = ws.max_row
for c in ws[1]:
    c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1F4E78"); c.alignment = Alignment(wrap_text=True, vertical="center")
for col, w in zip("ABCDEFGHI", [18, 12, 12, 14, 12, 10, 11, 10, 90]): ws.column_dimensions[col].width = w
G, A, R = (PatternFill("solid", fgColor=x) for x in ("C6EFCE", "FFEB9C", "FFC7CE"))
ws.conditional_formatting.add(f"E2:E{n}", CellIsRule(operator="lessThanOrEqual", formula=["2"], fill=G))
ws.conditional_formatting.add(f"E2:E{n}", CellIsRule(operator="between", formula=["2.0001", "5"], fill=A))
ws.conditional_formatting.add(f"E2:E{n}", CellIsRule(operator="greaterThan", formula=["5"], fill=R))
ws.freeze_panes = "B2"
ws.append([]); ws.append([f"Model (v13): {meta['equation']}   |   trained on: {', '.join(meta['trained_on'])}"])
ws.append(["Colours: green = within ±2, amber = within ±5, red = more than 5 mL/kg/min off. Units: mL/kg/min."])
dst = ROOT.parent / "VO2max_predictions_all_athletes.xlsx"; wb.save(dst); print(dst)
print(pd.DataFrame(rows)[["athlete", "actual", "pred", "slope", "hours"]].round(2).to_string(index=False))
