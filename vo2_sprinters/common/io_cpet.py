"""Loader for lab CPET (breath-by-breath) Excel files.

Speed and Grade columns are deliberately NOT read: the model is not allowed to use them.
Only time, HR, VO2 and the athlete's profile (age, sex, height, weight) are taken.
"""
import datetime as dt
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd


def _to_sec(x):
    if isinstance(x, dt.time):
        return x.hour * 3600 + x.minute * 60 + x.second
    if isinstance(x, dt.timedelta):
        return x.total_seconds()
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def _read_meta(rows):
    meta = {}
    for r in rows[:14]:
        for k, v in ((0, 1), (3, 4), (6, 7)):
            if len(r) > v and r[k] is not None:
                meta[str(r[k]).strip()] = r[v]
    return meta


def _read_lab_results(wb):
    """Official lab VO2max from the 'Results' sheet ('Max' column)."""
    if "Results" not in wb.sheetnames:
        return {}
    max_idx, out = None, {}
    for r in wb["Results"].iter_rows(values_only=True):
        if not r or r[0] is None:
            continue
        if r[0] == "Parameter" and max_idx is None and "Max" in r:
            max_idx = list(r).index("Max")
        if max_idx is not None and r[0] in ("VO2/Kg", "VO2", "HR") and r[0] not in out:
            if len(r) > max_idx and isinstance(r[max_idx], (int, float)):
                out[r[0]] = float(r[max_idx])
    return {"vo2max_rel": out.get("VO2/Kg"), "vo2max_abs": out.get("VO2"), "hr_peak_lab": out.get("HR")}


def load_cpet_file(path):
    """-> (df[t, hr, vo2_abs], profile dict, lab dict)"""
    path = Path(path)
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = list(wb["Data"].iter_rows(values_only=True))
    hdr = list(rows[0][9:])
    n = len(hdr)
    data = []
    for r in rows[2:]:
        if len(r) > 9 and r[9] is not None:
            vals = list(r[9:9 + n])
            data.append(vals + [None] * (n - len(vals)))
    raw = pd.DataFrame(data, columns=hdr)
    df = pd.DataFrame({
        "t": raw["t"].map(_to_sec),
        "hr": pd.to_numeric(raw["HR"], errors="coerce"),
        "vo2_abs": pd.to_numeric(raw["VO2"], errors="coerce"),     # mL/min
    }).dropna(subset=["t"]).sort_values("t").reset_index(drop=True)

    m = _read_meta(rows)
    sex = str(m.get("Gender", "")).strip().lower()
    profile = {
        "athlete_id": str(m.get("First Name", path.stem)).strip(),
        "file": path.name,
        "age": float(m.get("Age", np.nan)),
        "sex": "M" if sex.startswith("m") else "F",
        "height_cm": float(m.get("Height (cm)", np.nan)),
        "weight_kg": float(m.get("Weight (kg)", np.nan)),
    }
    return df, profile, _read_lab_results(wb)


def load_cpet_folder(folder):
    items = []
    for p in sorted(Path(folder).glob("*.xls*")):
        if p.name.startswith("~$"):
            continue
        df, prof, lab = load_cpet_file(p)
        items.append({"df": df, "profile": prof, "lab": lab})
    return items
