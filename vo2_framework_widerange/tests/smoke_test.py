"""Quick check that the shipped wide model loads and predicts:   python tests/smoke_test.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from core import widerange as w

m = w.load_wide_model()
t = pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(np.arange(0, 1200, 3), unit="s")
hr = np.r_[np.linspace(75, 175, 300), np.linspace(175, 110, 100)]
s = pd.DataFrame({"timestamp": t, "hr": hr})
tabs, summ = m.predict_sessions([s], dict(age=25, sex="M", weight=70, height=175))
v = tabs[0]["vo2_ml_kg_min"]
assert v.notna().all() and 2 <= v.min() and v.max() < 80, "implausible VO2"
tabs2, summ2 = m.predict_sessions([s], dict(age=25, sex="M", weight=70, height=175), vo2max_known=55)
print("OK  peak VO2 (HR+profile):", round(v.max(), 1), " VO2max est:", summ["vo2max_est_ml_kg_min"],
      " peak VO2 anchored(55):", round(tabs2[0]["vo2_ml_kg_min"].max(), 1))
