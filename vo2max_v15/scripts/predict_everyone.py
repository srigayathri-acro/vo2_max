"""Predict VO2max with the v15 model (Huber: BMI + slope) for every athlete with wearable data.
Labelled athletes: leave-one-out prediction (model never saw them). Others: final model, slope from their latest 120 days,
BMI = median of training athletes when weight/height is unknown. Writes <main folder>/VO2max_v15_all_athletes_30h_plus.xlsx"""
import pickle, sys, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font
from vo2.config import load_config
from vo2.featlib import feats
from vo2.io_wearable import load_folder
from vo2.windows import build_windows

cfg = load_config()
M = pickle.load(open(ROOT / "models" / "vo2max_v15_model.pkl", "rb")); pipe, f = M["sklearn_pipeline"], M["features"]
lab = pd.read_csv(ROOT / "output" / "nested_small_predictions.csv")          # labelled athletes, honest predictions
T = pd.read_csv(ROOT / "output" / "features_120.csv")
bmi_fill = float(T[T.label == "cpet"].bmi.median())
H = T.set_index("athlete").hours
rows = [(r.athlete, r.vo2max, r.pred, H[r.athlete]) for r in lab.itertuples()]

done = {"Ajay D", "Akash Raj", "Gokul Krishna", "Gokul V", "Jayaraman T", "Manojkumar S", "Mithra M R", "Nirmal Kumar",
        "Pragadesh sk", "Rahul Balaji", "Sarabeshwar L", "Sriaswath", "Vignesh V", "Yuvan Shravan S"}
src = cfg["_roots"]["br_wear"]
for fol in sorted(p for p in src.iterdir() if p.is_dir() and p.name not in done):
    try:
        hr, rms = load_folder(fol); w = build_windows(hr, rms, cfg)
        w = w[w.t >= w.t.max() - 120 * 86400]                                   # latest 120 days
        x = feats(w); hrs = len(w) * 10 / 3600
        p = float(pipe.predict(pd.DataFrame([dict(bmi=bmi_fill, slope=x.get("slope", np.nan))])[f])[0]) if np.isfinite(x.get("slope", np.nan)) else np.nan
    except Exception as e:
        print(fol.name, "ERR", e); p = np.nan; hrs = 0
    print(fol.name, p, hrs, flush=True)
    rows.append((fol.name, np.nan, p, hrs))

wb = Workbook(); ws = wb.active; ws.title = "VO2max"
ws.append(["Athlete", "Actual VO2max", "Predicted VO2max", "Difference"])
for c in ws[1]: c.font = Font(bold=True)
rows = [r for r in rows if r[3] >= 30]
for a, act, pr, _ in sorted(rows, key=lambda r: (np.isnan(r[1]), r[0])):
    ws.append([a, round(act, 1) if np.isfinite(act) else "-", round(pr, 1) if np.isfinite(pr) else "-",
               round(pr - act, 1) if np.isfinite(act) and np.isfinite(pr) else "-"])
for col, wd in zip("ABCD", [22, 14, 16, 12]): ws.column_dimensions[col].width = wd
out = ROOT.parent / "VO2max_v15_all_athletes_30h_plus.xlsx"; wb.save(out); print(out, len(rows), "athletes")
