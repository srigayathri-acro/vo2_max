"""Excel sheet of v12-model predictions for all athletes: actual vs predicted VO2max and the difference.
Features: v12 training + test tables; the 6 extra athletes' features are read (read-only) from vo2max_v13/output/athlete_table.csv
(computed with the identical feature code/settings)."""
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
from openpyxl.utils import get_column_letter
from vo2.final import load_model

model, meta = load_model(ROOT / "models" / "vo2max_model.pkl")
out = ROOT / "output"
train = pd.read_csv(out / "athlete_table.csv").assign(group="Training (v12)")
test = pd.read_csv(out / "test_athlete_table.csv").assign(group="Test - v11 athlete")
v13 = pd.read_csv(ROOT.parent / "vo2max_v13" / "output" / "athlete_table.csv")
extra = v13[~v13.athlete.isin(set(train.athlete) | set(test.athlete))].assign(
    group=lambda d: np.where(d.label_source == "none", "Test - V9 athlete, no VO2max label", "Test - V9 athlete (label from labels.csv)"))
loao = pd.read_csv(out / "loao_selected_per_athlete.csv").set_index("athlete")["pred"]

rows = []
for _, r in pd.concat([train, test, extra], ignore_index=True).iterrows():
    ok = all(np.isfinite(r[f]) for f in meta["feats"])
    pred = float(model.predict(pd.DataFrame([r]))[0]) if ok else np.nan
    act = r["vo2max"] if np.isfinite(r["vo2max"]) else np.nan
    note = ""
    if r["group"].startswith("Training"):
        note = f"In training set (fitted value). Held-out (LOAO) prediction: {loao[r.athlete]:.1f}"
    if not ok:
        note = "No weight/height -> BMI unknown, v12 model cannot predict"
    rows.append([r["athlete"], r["group"], r["session_type"], act, round(pred, 1) if ok else None,
                 round(pred - act, 1) if ok and np.isfinite(act) else None,
                 round(abs(pred - act), 1) if ok and np.isfinite(act) else None,
                 round(r["bmi"], 2) if np.isfinite(r["bmi"]) else None, round(r["slope"], 4), note])

wb = Workbook(); ws = wb.active; ws.title = "Predictions"
hdr = ["Athlete", "Group", "Session type", "Actual VO2max", "Predicted VO2max", "Difference (Pred - Actual)",
       "Absolute difference", "BMI", "Slope (HR per RMS)", "Note"]
ws.append(hdr)
for r in rows: ws.append([None if (isinstance(v, float) and np.isnan(v)) else v for v in r])
n = len(rows) + 1
for c in ws[1]:
    c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1F4E78"); c.alignment = Alignment(wrap_text=True, vertical="center")
for col, w in zip("ABCDEFGHIJ", [18, 36, 14, 13, 14, 16, 13, 8, 12, 60]): ws.column_dimensions[col].width = w
for row in ws.iter_rows(min_row=2, min_col=4, max_col=9):
    for c in row: c.number_format = "0.0" if c.column <= 7 else "0.00##"
G, A, R = (PatternFill("solid", fgColor=x) for x in ("C6EFCE", "FFEB9C", "FFC7CE"))
rng = f"G2:G{n}"
ws.conditional_formatting.add(rng, CellIsRule(operator="lessThanOrEqual", formula=["2"], fill=G))
ws.conditional_formatting.add(rng, CellIsRule(operator="between", formula=["2.0001", "5"], fill=A))
ws.conditional_formatting.add(rng, CellIsRule(operator="greaterThan", formula=["5"], fill=R))
ws.freeze_panes = "A2"; ws.auto_filter.ref = f"A1:J{n}"

s = wb.create_sheet("Summary")
s.append(["v12 model", meta["equation"]]); s.append(["Trained on", ", ".join(meta["trained_on"])]); s.append([])
s.append(["Group (athletes with actual + predicted)", "N", "MAE", "Mean difference (bias)", "RMSE", "Within ±2", "Within ±3", "Within ±5"])
d = pd.DataFrame(rows, columns=hdr).dropna(subset=["Difference (Pred - Actual)"])
for g, x in [("Test - all athletes not used in training", d[~d.Group.str.startswith("Training")])] + list(d.groupby("Group")):
    e = x["Difference (Pred - Actual)"]
    s.append([g, len(x), round(e.abs().mean(), 2), round(e.mean(), 2), round(float(np.sqrt((e**2).mean())), 2),
              f"{(e.abs()<=2).mean():.0%}", f"{(e.abs()<=3).mean():.0%}", f"{(e.abs()<=5).mean():.0%}"])
s.append([]); s.append(["Note: training-group numbers are in-sample fits (optimistic). Colours on the Predictions sheet: green ≤2, amber ≤5, red >5 mL/kg/min."])
for c in s[4]: c.font = Font(bold=True)
s.column_dimensions["A"].width = 48
for col in "BCDEFGH": s.column_dimensions[col].width = 14
p = out / "VO2max_v12_predictions_all_athletes.xlsx"; wb.save(p); print(p)
print(pd.DataFrame(rows, columns=hdr).iloc[:, [0, 3, 4, 5]].to_string(index=False))
