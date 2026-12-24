"""Adapters that turn PUBLIC exercise-test datasets into the same `CpetTest` objects the lab xlsx reader produces,
so they can be pooled with your own CPET files for training.

Supported
---------
1. PhysioNet "Treadmill Maximal Exercise Tests ... University of Malaga" (v1.0.1, 992 maximal treadmill tests,
   ages 10-63, breath-by-breath HR + VO2).  Files:  subject-info.csv  +  test_measure.csv
   https://physionet.org/content/treadmill-exercise-cardioresp/1.0.1/
   Citation: Mongin D, Garcia Romero J, Alvero Cruz JR. PhysioNet (2021). doi:10.13026/DE8X-QG95
2. ANY other dataset that you convert to ONE csv per folder with columns
      test_id, time_s, hr, vo2_ml_kg_min   (+ a  subjects.csv  with  test_id, age, sex, height_cm, weight_kg)
   -> read_generic_folder()

Column names are matched case-insensitively against several aliases; if something cannot be matched the error
message lists the columns that were found so you can add an alias below.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from core.io_utils import CpetTest

ALIASES = {
    "test_id": ["id_test", "test_id", "idtest", "test", "id"],
    "subject_id": ["id", "subject_id", "participant", "subject"],
    "time": ["time", "t", "time_s", "seconds", "time (s)"],
    "hr": ["hr", "heart_rate", "heartrate", "bpm"],
    "vo2_kg": ["vo2/kg", "vo2_kg", "vo2_ml_kg_min", "vo2kg", "vo2_rel"],
    "vo2_abs": ["vo2", "vo2_ml_min", "vo2_abs"],
    "age": ["age", "age_years"],
    "sex": ["sex", "gender"],
    "height": ["height", "height_cm", "stature"],
    "weight": ["weight", "weight_kg", "mass", "body_mass"],
}


def _col(df, key, required=True):
    low = {str(c).lower().strip(): c for c in df.columns}
    for a in ALIASES[key]:
        if a in low:
            return low[a]
    if required:
        raise ValueError(f"could not find a '{key}' column. Columns present: {list(df.columns)}. "
                         f"Add an alias in core/public_data.py -> ALIASES['{key}'].")
    return None


def _to_seconds(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    td = pd.to_timedelta(s.astype(str), errors="coerce")        # "00:01:23" style
    return td.dt.total_seconds()


def _sex(series: pd.Series, sex1_is: str | None) -> pd.Series:
    """-> 1 = male, 0 = female.  Text labels are understood directly.  Numeric codes are ambiguous between
    datasets, so the caller must say what the code 1 means (sex1_is = 'male' or 'female')."""
    if not pd.api.types.is_numeric_dtype(series):
        return series.astype(str).str.strip().str.lower().str[0].map({"m": 1, "h": 1, "f": 0, "w": 0, "v": 0})
    if sex1_is not in ("male", "female"):
        raise ValueError(
            "the sex column is numeric (value counts: "
            f"{series.value_counts().to_dict()}). Say what code 1 means with --public-sex1-is male|female "
            "(check the dataset's documentation / README on the download page).")
    one_is_male = sex1_is == "male"
    return series.map(lambda v: (1 if one_is_male else 0) if v == 1 else (0 if one_is_male else 1)).astype(float)


def _rolling_best_30s(t, v):
    s = pd.Series(np.asarray(v, float), index=pd.to_timedelta(np.asarray(t, float), unit="s"))
    return float(s.rolling("30s", min_periods=4).mean().max())


def _make_test(test_id, name, rows: pd.DataFrame, age, sex, height, weight) -> CpetTest | None:
    rows = rows.dropna(subset=["t", "hr", "vo2_kg"]).sort_values("t")
    rows = rows[(rows.hr > 30) & (rows.hr < 230) & (rows.vo2_kg > 0) & (rows.vo2_kg < 100)]
    if len(rows) < 120 or rows.t.max() - rows.t.min() < 300:
        return None
    if not all(np.isfinite([age, sex, height, weight])) or weight < 20 or height < 100:
        return None
    df = pd.DataFrame({"t": rows.t.values - rows.t.min(), "rf": np.nan, "hr": rows.hr.values,
                       "vo2_ml": rows.vo2_kg.values * weight, "vo2_kg": rows.vo2_kg.values,
                       "speed": np.nan, "grade": 0.0, "phase": "EXERCISE"}).reset_index(drop=True)
    x = CpetTest(athlete=str(name), file=f"public_{test_id}", sex=int(sex), age=float(age), height=float(height),
                 weight=float(weight), hr_max_sheet=float(df.hr.max()),
                 vo2max_label=_rolling_best_30s(df.t, df.vo2_kg), df=df)
    return x


def read_physionet_treadmill(folder, sex1_is=None, max_tests=None, verbose=True):
    """folder must contain  subject-info.csv  and  test_measure.csv  (PhysioNet treadmill-exercise-cardioresp)."""
    folder = Path(folder)
    si_path, tm_path = folder / "subject-info.csv", folder / "test_measure.csv"
    if not (si_path.exists() and tm_path.exists()):
        raise FileNotFoundError(f"{folder} must contain subject-info.csv and test_measure.csv "
                                f"(run:  python tools/fetch_public_data.py)")
    si = pd.read_csv(si_path)
    tm = pd.read_csv(tm_path)
    tid_si, tid_tm = _col(si, "test_id"), _col(tm, "test_id")
    c = {k: _col(si, k) for k in ("age", "sex", "height", "weight")}
    ct = _col(tm, "time")
    chr_ = _col(tm, "hr")
    ckg = _col(tm, "vo2_kg", required=False)
    cab = _col(tm, "vo2_abs", required=False) if ckg is None else None
    sex = _sex(si[c["sex"]], sex1_is)
    sinfo = pd.DataFrame({"tid": si[tid_si], "age": si[c["age"]], "sex": sex, "height": si[c["height"]],
                          "weight": si[c["weight"]]}).set_index("tid")
    tests, skipped = [], 0
    for tid, g in tm.groupby(tid_tm, sort=True):
        if tid not in sinfo.index:
            skipped += 1
            continue
        s = sinfo.loc[tid]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[0]
        vo2 = g[ckg].astype(float) if ckg else None
        if vo2 is None:                                           # absolute VO2 -> ml/kg/min
            a = g[cab].astype(float)
            med = float(a.median())
            ml = a * 1000.0 if med < 10 else a                    # L/min -> ml/min
            vo2 = ml / float(s["weight"])
        rows = pd.DataFrame({"t": _to_seconds(g[ct]), "hr": g[chr_].astype(float), "vo2_kg": vo2})
        x = _make_test(tid, f"pub{tid}", rows, s["age"], s["sex"], s["height"], s["weight"])
        if x is None:
            skipped += 1
            continue
        x.cohort = "public_physionet"
        tests.append(x)
        if max_tests and len(tests) >= max_tests:
            break
    if verbose:
        v = np.array([t.vo2max_label for t in tests])
        print(f"[public] PhysioNet treadmill: {len(tests)} usable tests, {skipped} skipped. "
              f"VO2max range {v.min():.0f}-{v.max():.0f}, age {min(t.age for t in tests):.0f}-"
              f"{max(t.age for t in tests):.0f}, female share {np.mean([t.sex == 0 for t in tests]):.2f}")
    return tests


def read_generic_folder(folder, verbose=True):
    """folder/measurements.csv: test_id,time_s,hr,vo2_ml_kg_min   folder/subjects.csv: test_id,age,sex,height_cm,weight_kg"""
    folder = Path(folder)
    tm = pd.read_csv(folder / "measurements.csv")
    si = pd.read_csv(folder / "subjects.csv")
    tid_tm, tid_si = _col(tm, "test_id"), _col(si, "test_id")
    ct, chr_, ckg = _col(tm, "time"), _col(tm, "hr"), _col(tm, "vo2_kg")
    c = {k: _col(si, k) for k in ("age", "sex", "height", "weight")}
    sex = _sex(si[c["sex"]], "male")
    sinfo = pd.DataFrame({"tid": si[tid_si], "age": si[c["age"]], "sex": sex, "height": si[c["height"]],
                          "weight": si[c["weight"]]}).set_index("tid")
    tests = []
    for tid, g in tm.groupby(tid_tm):
        if tid not in sinfo.index:
            continue
        s = sinfo.loc[tid]
        rows = pd.DataFrame({"t": _to_seconds(g[ct]), "hr": g[chr_].astype(float), "vo2_kg": g[ckg].astype(float)})
        x = _make_test(tid, f"{folder.name}_{tid}", rows, s["age"], s["sex"], s["height"], s["weight"])
        if x is not None:
            x.cohort = f"public_{folder.name}"
            tests.append(x)
    if verbose:
        print(f"[public] {folder.name}: {len(tests)} usable tests")
    return tests
