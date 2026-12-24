"""Step 2: RR-derived respiratory rate for every session; compare with lab CPET Rf at matched HR."""
import pickle, sys, glob
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; P = HERE.parent; ROOT = P.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "vo2_framework_with_breath_rate"))
from resp import windows_rf  # noqa
from core.io_utils import read_cpet  # noqa

allw = []
for f in sorted((P / "cache").glob("*.pkl")):
    if f.stem.startswith("_"): continue
    for s in pickle.load(open(f, "rb")):
        W = windows_rf(s["beats"], s["grid"]); W["athlete"] = f.stem; W["file"] = s["file"]; allw.append(W)
W = pd.concat(allw, ignore_index=True); W.to_pickle(P / "cache" / "_resp_windows.pkl")

# --- lab reference: every CPET file with Rf
D = ROOT / "vo2_framework_with_breath_rate" / "data" / "sprint"
files = [f for d in ("cpet_train", "holdout_400m", "Balke protocol datasets") for f in glob.glob(str(D / d / "*.xls*")) if "~$" not in f]
tests = []
for f in files:
    try:
        c = read_cpet(f)
    except Exception as e:
        print("skip", Path(f).name, e); continue
    if c.df.rf.notna().sum() > 50: tests.append(c)
pickle.dump(tests, open(P / "cache" / "_cpet.pkl", "wb"))
L = pd.concat([c.df.assign(test=c.file) for c in tests]); L = L[(L.rf > 4) & (L.rf < 80)]
bins = np.arange(60, 201, 10)
lab = L.groupby(pd.cut(L.hr, bins)).rf.agg(["median", lambda x: x.quantile(.25), lambda x: x.quantile(.75), "size"])
lab.columns = ["lab_rf_med", "lab_rf_q25", "lab_rf_q75", "lab_n"]
ok = W[W.ok]
wear = ok.groupby(pd.cut(ok.hr, bins)).rf.agg(["median", "size"]); wear.columns = ["rr_rf_med", "rr_n"]
acc = W.groupby(pd.cut(W.hr, bins)).ok.mean().rename("rr_accept_rate")
C = pd.concat([lab, wear, acc], axis=1).round(2); C.index = C.index.astype(str)
C.to_csv(P / "output" / "rf_rr_vs_lab_by_hr.csv"); print(f"CPET tests with Rf: {len(tests)}"); print(C.to_string())
S = W.groupby("athlete").agg(windows=("ok", "size"), accepted_pct=("ok", lambda x: round(100 * x.mean(), 1)),
                             rf_median=("rf", "median"), rf_p10=("rf", lambda x: x.quantile(.1)), rf_p90=("rf", lambda x: x.quantile(.9))).round(1)
S.to_csv(P / "output" / "rf_rr_summary_by_athlete.csv"); print(S.to_string())
rest = W[W.ok & (W.hr < 85)]; print("rest windows (HR<85):", len(rest), "Rf median", rest.rf.median(), "IQR", rest.rf.quantile([.25, .75]).tolist())
