"""Predict VO2max with the saved v13 model for every athlete sub-folder of a wearable folder.
    python scripts/predict_folder.py "<folder with one sub-folder per athlete>" "<output.xlsx>"
Actual VO2max (where one is known) is taken from output/pool_athlete_table.csv for comparison."""
from __future__ import annotations
import logging, re, sys, datetime as dt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from vo2.config import load_config
from vo2.features import athlete_features
from vo2.final import load_model
from vo2.io_wearable import load_folder
from vo2.windows import build_windows

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
cfg = load_config()
logfile = cfg["_logs_dir"] / f"predict_folder_{dt.datetime.now():%Y%m%d_%H%M%S}.log"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(logfile, encoding="utf-8"), logging.StreamHandler(sys.stdout)])
model, meta = load_model(ROOT / "models" / "vo2max_model.pkl")
pool = pd.read_csv(ROOT / "output" / "pool_athlete_table.csv")
train_names = set(meta["trained_on"])
S_LO, S_HI = pool["slope"].min(), pool["slope"].max()


def key(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower().replace("kumar", "kumar").replace("pragadesh", "pragadeesh").replace("manojkumar", "manojkumar"))


known = {key(a): (a, v) for a, v in zip(pool.athlete, pool.vo2max)}
rows = []
for fol in sorted(p for p in src.iterdir() if p.is_dir()):
    name = fol.name; logging.info("athlete %s", name)
    r = dict(athlete=name, actual=np.nan, pred=np.nan, slope=np.nan, a=np.nan, hours=0.0, rms_lo=np.nan, rms_hi=np.nan,
             in_training="No", status="", warnings="")
    k = key(name)
    if k in known:
        r["actual"] = known[k][1]; r["in_training"] = "Yes" if known[k][0] in train_names else "No"
    try:
        hr, rms = load_folder(fol)
        w = build_windows(hr, rms, cfg)
        if len(w) < 20:
            raise ValueError(f"only {len(w)} valid 60-s windows")
        f = athlete_features(w, cfg)
        H, R = w.hr.to_numpy(float), w.rms.to_numpy(float); m = (R > 50) & (R < 700)
        r["slope"] = f["slope"]; r["a"] = float(np.polyfit(R[m], H[m], 1)[1]) if m.sum() > 20 else np.nan
        r["hours"] = len(w) * cfg["windowing"]["step_s"] / 3600
        r["rms_lo"], r["rms_hi"] = (np.percentile(R[m], 5), np.percentile(R[m], 95)) if m.sum() else (np.nan, np.nan)
        if not np.isfinite(f["slope"]):
            raise ValueError("not enough windows with movement 50-700 to fit the slope")
        r["pred"] = float(model.predict(pd.DataFrame([f]))[0])
        warn = []
        if not S_LO <= f["slope"] <= S_HI:
            warn.append(f"slope {f['slope']:.3f} outside model range {S_LO:.3f}-{S_HI:.3f} (extrapolation)")
        if r["hours"] < 20: warn.append(f"only {r['hours']:.1f} h of data (need >= 20 h)")
        if r["rms_hi"] - r["rms_lo"] < 250: warn.append("narrow movement range - slope unreliable")
        r["warnings"] = "; ".join(warn)
        r["status"] = "Reliable" if not warn else "Low confidence"
    except Exception as e:                                   # noqa: BLE001
        r["status"] = "No prediction"; r["warnings"] = str(e)
    logging.info("  pred=%s slope=%s hours=%.1f %s", r["pred"], r["slope"], r["hours"], r["warnings"])
    rows.append(r)

wb = Workbook(); ws = wb.active; ws.title = "Predictions"
ws.append(["Athlete", "Predicted VO2max", "Actual VO2max (CPET)", "Difference (Pred - Actual)", "Absolute difference",
           "Prediction confidence", "Used in model training?", "Slope (bpm per RMS)", "a / intercept (bpm)",
           "Wearable hours", "Movement range used (RMS, 5-95%)", "Notes"])
for r in rows:
    has = np.isfinite(r["actual"]) and np.isfinite(r["pred"])
    ws.append([r["athlete"], round(r["pred"], 1) if np.isfinite(r["pred"]) else None,
               round(r["actual"], 1) if np.isfinite(r["actual"]) else None,
               round(r["pred"] - r["actual"], 1) if has else None, round(abs(r["pred"] - r["actual"]), 1) if has else None,
               r["status"], r["in_training"], round(r["slope"], 4) if np.isfinite(r["slope"]) else None,
               round(r["a"], 1) if np.isfinite(r["a"]) else None, round(r["hours"], 1),
               f"{r['rms_lo']:.0f}-{r['rms_hi']:.0f}" if np.isfinite(r["rms_lo"]) else "", r["warnings"]])
n = ws.max_row
for c in ws[1]:
    c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1F4E78"); c.alignment = Alignment(wrap_text=True, vertical="center")
for col, wd in zip("ABCDEFGHIJKL", [22, 11, 11, 13, 11, 14, 11, 11, 11, 10, 14, 70]): ws.column_dimensions[col].width = wd
G, A, R_ = (PatternFill("solid", fgColor=x) for x in ("C6EFCE", "FFEB9C", "FFC7CE"))
ws.conditional_formatting.add(f"E2:E{n}", CellIsRule(operator="lessThanOrEqual", formula=["2"], fill=G))
ws.conditional_formatting.add(f"E2:E{n}", CellIsRule(operator="between", formula=["2.0001", "5"], fill=A))
ws.conditional_formatting.add(f"E2:E{n}", CellIsRule(operator="greaterThan", formula=["5"], fill=R_))
ws.conditional_formatting.add(f"F2:F{n}", CellIsRule(operator="equal", formula=['"Reliable"'], fill=G))
ws.conditional_formatting.add(f"F2:F{n}", CellIsRule(operator="equal", formula=['"Low confidence"'], fill=A))
ws.conditional_formatting.add(f"F2:F{n}", CellIsRule(operator="equal", formula=['"No prediction"'], fill=R_))
ws.freeze_panes = "B2"; ws.auto_filter.ref = f"A1:L{n}"
ws.append([]); ws.append([f"Model (v13): {meta['equation']}   (slope from heart rate = a + slope x movement, 60-s windows, movement 50-700 RMS)"])
ws.append([f"Data: {src}"]); ws.append(["Expected error on a new athlete: about +-5.6 mL/kg/min on average (95% range -7 to +16). 'Low confidence' rows are less reliable than that."])
d = pd.DataFrame(rows).dropna(subset=["actual", "pred"])
if len(d):
    e = d.pred - d.actual; nt = d[d.in_training == "No"]; et = nt.pred - nt.actual
    s = wb.create_sheet("Accuracy (athletes with actual)")
    s.append(["Group", "N", "MAE", "RMSE", "Bias", "Within ±2", "Within ±3", "Within ±5", "Accuracy % (100 - MAPE)"])
    for g, x, ee in [("All with actual VO2max", d, e), ("Not used in training", nt, et)]:
        if len(x):
            s.append([g, len(x), round(ee.abs().mean(), 2), round(float(np.sqrt((ee ** 2).mean())), 2), round(ee.mean(), 2),
                      f"{(ee.abs() <= 2).mean():.0%}", f"{(ee.abs() <= 3).mean():.0%}", f"{(ee.abs() <= 5).mean():.0%}",
                      f"{100 - (ee.abs() / x.actual).mean() * 100:.1f}%"])
    for c in s[1]: c.font = Font(bold=True)
    s.column_dimensions["A"].width = 28
wb.save(dst); logging.info("saved %s", dst)
print(pd.DataFrame(rows)[["athlete", "pred", "actual", "slope", "hours", "status", "warnings"]].round(2).to_string(index=False))
