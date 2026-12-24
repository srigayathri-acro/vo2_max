"""How fragile is the selected equation? Re-computes the HR-vs-RMS slope with other RMS ranges / window lengths and re-runs LOAO."""
from __future__ import annotations
import copy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import argparse
import pandas as pd
from vo2.config import load_config
from vo2.dataset import build_dataset
from vo2.evaluate import loao, summarise
from vo2.features import athlete_features
from vo2.models import EqModel

ap = argparse.ArgumentParser(); ap.add_argument("--data-dir"); a = ap.parse_args()
cfg = load_config(None, a.data_dir)
table, wins, _ = build_dataset(cfg)
rows = []
for lo, hi in [(20, 700), (50, 500), (50, 700), (50, 1000), (100, 700), (100, 1000), (0, 10000)]:
    c = copy.deepcopy(cfg); c["features"]["slope_rms_lo"], c["features"]["slope_rms_hi"] = lo, hi
    t = table.copy(); t["slope"] = [athlete_features(wins[n], c)["slope"] for n in t["athlete"]]
    for feats in (["bmi", "slope"], ["slope"]):
        s = summarise(loao(EqModel(feats), t))
        rows.append(dict(rms_range=f"{lo}-{hi}", model="+".join(feats), mae=s["mae"], within_2=s["within_2"], within_3=s["within_3"], max_abs=s["max_abs"]))
r = pd.DataFrame(rows); print(r.round(2).to_string(index=False))
(Path(cfg["_output_dir"]) / "sensitivity_slope_range.csv").write_text(r.round(3).to_csv(index=False))
