"""CPET files -> one row per test: sex, age, height, weight, resting HR, VO2max (the Polar training table)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src.cpet_loader import find_cpet_files, load_test


def subject_row(path, group):
    r = load_test(path); d, i = r["df"], r["info"]
    ph = d["phase"].astype(str).str.upper()
    rest = d[ph.str.contains("REST")]["hr"]
    rest_hr = rest.median() if len(rest) >= 30 else d["hr"].iloc[:120].median()      # pre-test resting HR (seated/standing)
    return dict(group=group, subject=i["subject"], name=i["name"], sex=i["sex"], age=i["age"],
                height_cm=i["height_cm"], weight_kg=i["weight_kg"], rest_hr=rest_hr,
                vo2max_kgmin=i["vo2max"], vo2max_Lmin=i["vo2max"] * i["weight_kg"] / 1000,
                hrv_log_rmssd=np.nan)          # cart HR is not beat-to-beat -> no HRV; fill from R-R data if you have it


def main():
    rows = [subject_row(f, "train") for f in find_cpet_files(C.TRAIN_DIRS)] + \
           [subject_row(f, "holdout") for f in find_cpet_files(C.HOLDOUT_DIR)]
    T = pd.DataFrame(rows)
    if C.ACTIVITY_CSV.exists():
        A = pd.read_csv(C.ACTIVITY_CSV)
        T = T.merge(A[["subject", "activity_level"]], on="subject", how="left")
    else:
        T["activity_level"] = np.nan
        T[["subject", "activity_level"]].to_csv(C.ACTIVITY_CSV, index=False)
        print(f"Template written: {C.ACTIVITY_CSV}  (fill activity_level 1-6 per test, then re-run)")
    C.OUT_DIR.mkdir(exist_ok=True)
    T.to_csv(C.OUT_DIR / "subjects_table.csv", index=False)
    print(T.groupby("group").size().to_dict(), "tests ->", C.OUT_DIR / "subjects_table.csv")


if __name__ == "__main__":
    main()
