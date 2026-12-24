"""Builds output/VO2max_v12_results.docx from the CSV/JSON outputs of run_all.py."""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor

out = ROOT / "output"
M = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
loao = pd.read_csv(out / "loao_selected_per_athlete.csv")
ext = pd.read_csv(out / "external_test_selected_per_athlete.csv")
lsum = pd.read_csv(out / "loao_summary.csv")
tsum = pd.read_csv(out / "external_test_summary.csv")
aud = pd.read_csv(out / "data_audit.csv")
extrap = pd.read_csv(out / "external_test_extrapolation.csv") if (out / "external_test_extrapolation.csv").stat().st_size > 5 else pd.DataFrame()

doc = Document()
doc.styles["Normal"].font.name = "Calibri"; doc.styles["Normal"].font.size = Pt(10.5)


def table(df: pd.DataFrame, fmt=None, colour_col=None):
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Light Grid Accent 1"
    for i, c in enumerate(df.columns):
        t.rows[0].cells[i].text = str(c)
    for _, r in df.iterrows():
        cells = t.add_row().cells
        for i, c in enumerate(df.columns):
            v = r[c]
            cells[i].text = (fmt or {}).get(c, "{}").format(v) if not (isinstance(v, float) and pd.isna(v)) else "-"
            if c == colour_col and isinstance(v, (int, float)):
                run = cells[i].paragraphs[0].runs[0]
                run.font.color.rgb = RGBColor(0x1B, 0x7F, 0x3B) if abs(v) <= 2 else (RGBColor(0xC2, 0x7C, 0x0E) if abs(v) <= 5 else RGBColor(0xC0, 0x1F, 0x1F))
    return t


def results_table(r: pd.DataFrame):
    d = pd.DataFrame({"Athlete": r.athlete, "Session type": r.session_type, "Actual VO2max": r.actual,
                      "Predicted VO2max": r.pred, "Difference (Pred - Actual)": r.err, "Absolute error": r.err.abs(),
                      "% error": 100 * r.err / r.actual})
    table(d, {"Actual VO2max": "{:.1f}", "Predicted VO2max": "{:.1f}", "Difference (Pred - Actual)": "{:+.1f}",
              "Absolute error": "{:.1f}", "% error": "{:+.1f}%"}, colour_col="Difference (Pred - Actual)")


doc.add_heading("VO2max Estimation v12 - Results", 0)
doc.add_paragraph(f"Run: {M['run_at']}   |   Units: mL/kg/min   |   Difference = Predicted - Actual (CPET)")

doc.add_heading("1. Summary", 1)
L, E = M["loao_training_athletes"], M["external_test"]
for s in [
    f"Model: {M['selected_model']} (same pipeline and model selection as vo2max_v11).",
    f"Equation: {M['equation']}   (slope = bpm of wearable HR per unit accelerometer RMS, 60-s windows).",
    f"Trained on the 4 CPET workbooks in vo2_v12/data: {', '.join(M['trained_on'])} (ramp-test sessions).",
    f"Internal validation (leave-one-athlete-out, 4 athletes): MAE {L['mae']:.2f}, RMSE {L['rmse']:.2f}, r = {L['pearson_r']:.3f}, "
    f"{L['within_2']*100:.0f}% within +-2.",
    f"External test on 11 v11 athletes never seen in training: MAE {E['mae']:.2f}, RMSE {E['rmse']:.2f}, bias {E['bias']:+.2f}, "
    f"r = {E['pearson_r']:.3f}, {E['within_2']*100:.0f}% within +-2, {E['within_3']*100:.0f}% within +-3, {E['within_5']*100:.0f}% within +-5.",
]:
    doc.add_paragraph(s, style="List Bullet")
p = doc.add_paragraph()
p.add_run("Interpretation: ").bold = True
p.add_run("the near-perfect leave-one-out score comes from fitting a 3-parameter equation to only 4 athletes and is not a "
          "trustworthy accuracy estimate. The external test is the honest number: the model over-predicts the free-training "
          "athletes by about 5 mL/kg/min on average because their HR/RMS slope (weeks of daily training) lies outside the range "
          "seen in the 20-30 min ramp-test sessions used for training. Much more training data, especially free-training "
          "athletes, is needed before this model is usable.")

doc.add_heading("2. External test - actual vs predicted (11 v11 athletes)", 1)
results_table(ext)
doc.add_paragraph("Green = within +-2, amber = within +-5, red = more than 5 mL/kg/min off.")
doc.add_picture(str(out / "external_test_pred_vs_actual.png"), width=Inches(4.5))

doc.add_heading("3. Training athletes - leave-one-athlete-out, actual vs predicted", 1)
results_table(loao)
doc.add_picture(str(out / "loao_pred_vs_actual.png"), width=Inches(4.5))

doc.add_heading("4. Accuracy and evaluation metrics, all models", 1)
cols = ["model", "n", "mae", "rmse", "bias", "max_abs", "pearson_r", "within_2", "within_3", "within_5"]
f3 = {c: "{:.2f}" for c in cols[2:]}; f3["n"] = "{:.0f}"
for c in ("within_2", "within_3", "within_5"): f3[c] = "{:.0%}"
doc.add_heading("4.1 External test (fit on 4 v12 athletes, tested on 11 v11 athletes)", 2)
table(tsum[cols], f3)
doc.add_heading("4.2 Leave-one-athlete-out on the 4 training athletes", 2)
table(lsum[cols], f3)
doc.add_paragraph("Metric definitions: MAE = mean absolute error; RMSE = root mean squared error; bias = mean(predicted - actual); "
                  "max_abs = largest absolute error; pearson_r = correlation of predicted vs actual; within_k = share of athletes "
                  "with |error| <= k mL/kg/min.")

doc.add_heading("5. Training data audit", 1)
table(aud[["athlete", "session_type", "hours_used", "vo2max_results_sheet", "rer_peak", "flags"]].fillna(""),
      {"hours_used": "{:.2f}", "vo2max_results_sheet": "{:.1f}", "rer_peak": "{:.2f}"})
if len(extrap):
    doc.add_heading("6. Extrapolation warnings (test features outside the training range)", 1)
    table(extrap)

doc.add_heading("Files", 1)
for s in ["models/vo2max_model.pkl + .json - trained model", "output/metrics.json - headline metrics",
          "output/*.csv - all per-athlete predictions and summaries", f"logs/ - run and test logs ({Path(M['log_file']).name})"]:
    doc.add_paragraph(s, style="List Bullet")

path = out / "VO2max_v12_results.docx"
doc.save(path); print(path)
