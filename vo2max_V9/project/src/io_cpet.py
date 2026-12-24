"""Reading breath-by-breath CPET Excel files (COSMED-style 'Data' sheet).

Layout detected in the supplied data: header row 0 (t, Rf, VT, VE, IV, VO2, VCO2, RQ, ..., HR, VO2/HR ...),
units row 1, breath data from row 3; subject meta-data stored in columns A:H as (key, value) pairs.
"""
from __future__ import annotations

import datetime as dt
import logging
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from .config import ConfigError
from .utils import ml_min_to_ml_kg_min

log = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")


@dataclass
class CpetTest:
    """One CPET test: breath-by-breath table + meta-data."""
    path: Path
    meta: dict
    df: pd.DataFrame                      # columns: t_s, vo2, vco2, rer, hr, vo2_kg, mets (some may be NaN)
    columns_found: list[str] = field(default_factory=list)
    units: dict = field(default_factory=dict)
    sheet_names: list[str] = field(default_factory=list)
    header_row: int = 0

    @property
    def test_id(self) -> str:
        return self.path.stem

    @property
    def weight_kg(self) -> float:
        return _to_float(self.meta.get("Weight (kg)"))

    @property
    def sex(self) -> str:
        g = str(self.meta.get("Gender", "")).strip().lower()
        return "M" if g.startswith("m") else "F" if g.startswith("f") else ""

    @property
    def group(self) -> str:
        """Person key for grouped CV: date of birth (+sex) if present, else file stem."""
        dob = str(self.meta.get("D.O.B.", "")).strip()
        return f"{dob}|{self.sex}" if dob and dob.lower() != "none" else self.path.stem


def _to_float(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def discover_cpet_files(folder: str | Path) -> list[Path]:
    """All .xlsx/.xlsm files in a folder (non-recursive), ignoring Excel lock files."""
    folder = Path(folder)
    if not folder.exists():
        raise ConfigError(f"CPET folder not found: {folder}")
    return sorted(p for p in folder.iterdir()
                  if p.suffix.lower() in (".xlsx", ".xlsm") and not p.name.startswith("~$"))


def _time_to_s(v) -> float:
    if isinstance(v, dt.time):
        return v.hour * 3600 + v.minute * 60 + v.second + v.microsecond / 1e6
    if isinstance(v, dt.timedelta):
        return v.total_seconds()
    if isinstance(v, dt.datetime):
        return v.hour * 3600 + v.minute * 60 + v.second
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        m = re.match(r"^\s*(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)\s*$", v)
        if m:
            h, mi, s = m.groups()
            return int(h or 0) * 3600 + int(mi) * 60 + float(s)
    return float("nan")


def _find(headers: list, names: list[str]) -> int | None:
    low = [str(h).strip().lower() if h is not None else "" for h in headers]
    for n in names:
        if n.lower() in low:
            return low.index(n.lower())
    return None


def read_cpet(path: str | Path, cfg: dict) -> CpetTest:
    """Parse one CPET workbook. Raises ConfigError with a precise hint if a needed column is missing."""
    path = Path(path)
    c = cfg["cpet"]
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        sheets = list(wb.sheetnames)
        if c["sheet"] not in sheets:
            raise ConfigError(f"{path.name}: sheet '{c['sheet']}' not found (sheets: {sheets}). "
                              f"Fix cpet.sheet in config.yaml.")
        rows = [list(r) for r in wb[c["sheet"]].iter_rows(values_only=True)]
    finally:
        wb.close()
    # header row: the row that contains the time column name AND a VO2 column name
    hdr = None
    for i, r in enumerate(rows[: c["header_scan_rows"]]):
        low = [str(x).strip().lower() for x in r if x is not None]
        if any(n.lower() in low for n in c["columns"]["time"]) and any(n.lower() in low for n in c["columns"]["vo2"]):
            hdr = i
            break
    if hdr is None:
        raise ConfigError(f"{path.name}: no header row with time {c['columns']['time']} and VO2 "
                          f"{c['columns']['vo2']} in the first {c['header_scan_rows']} rows. "
                          f"Fix cpet.columns / cpet.header_scan_rows in config.yaml.")
    headers = rows[hdr]
    idx = {k: _find(headers, v) for k, v in c["columns"].items()}
    for need in ("time", "vo2"):
        if idx[need] is None:
            raise ConfigError(f"{path.name}: column for '{need}' not found; headers = "
                              f"{[h for h in headers if h]}. Fix cpet.columns.{need} in config.yaml.")
    tcol = idx["time"]
    # units row is the row right below the header if its time cell is a unit string
    units = {}
    if len(rows) > hdr + 1:
        for j, h in enumerate(headers):
            if h is not None and j >= tcol and j < len(rows[hdr + 1]):
                units[str(h)] = rows[hdr + 1][j]
    # meta-data: (key,value) pairs in columns left of the data block
    meta: dict = {}
    for r in rows[: min(len(rows), 40)]:
        for k, v in ((0, 1), (3, 4), (6, 7)):
            if k < tcol - 0 and k < len(r) and v < len(r) and r[k] is not None and r[v] is not None:
                meta.setdefault(str(r[k]).strip(), r[v])
    recs = []
    for r in rows[hdr + 1:]:
        if tcol >= len(r):
            continue
        t = _time_to_s(r[tcol])
        if np.isnan(t):
            continue

        def g(key):
            j = idx.get(key)
            return _to_float(r[j]) if j is not None and j < len(r) else np.nan
        recs.append((t, g("vo2"), g("vco2"), g("rer"), g("hr"), g("vo2_kg"), g("mets")))
    df = pd.DataFrame(recs, columns=["t_s", "vo2", "vco2", "rer", "hr", "vo2_kg", "mets"])
    df = df.sort_values("t_s").drop_duplicates("t_s").reset_index(drop=True)
    if df.empty or df["vo2"].notna().sum() < 20:
        raise ConfigError(f"{path.name}: fewer than 20 breaths with VO2 found - is this a CPET file?")
    return CpetTest(path=path, meta=meta, df=df, columns_found=[str(h) for h in headers if h is not None],
                    units=units, sheet_names=sheets, header_row=hdr)


# --------------------------------------------------------------------------- derived series
def to_1s_grid(df: pd.DataFrame, cols: list[str], max_gap_s: float = 20.0) -> pd.DataFrame:
    """Linear interpolation of breath-by-breath columns to a 1 s grid (no interpolation across gaps > max_gap_s)."""
    t = df["t_s"].to_numpy()
    grid = np.arange(np.ceil(t.min()), np.floor(t.max()) + 1.0)
    out = {"t_s": grid}
    for c in cols:
        v = df[c].to_numpy(float)
        ok = np.isfinite(v)
        if ok.sum() < 2:
            out[c] = np.full_like(grid, np.nan)
            continue
        tv = t[ok]
        y = np.interp(grid, tv, v[ok], left=np.nan, right=np.nan)
        # blank out grid points whose neighbouring valid samples are > max_gap_s apart
        k = np.searchsorted(tv, grid)
        k = np.clip(k, 1, len(tv) - 1)
        gap = tv[k] - tv[k - 1]
        y[gap > max_gap_s] = np.nan
        out[c] = y
    return pd.DataFrame(out)


def vo2_kg_series(test: CpetTest, cfg: dict) -> np.ndarray:
    """Per-breath VO2 in mL/kg/min according to cpet.vo2_kg_source."""
    src = cfg["cpet"]["vo2_kg_source"]
    w_over = cfg.get("lab", {}).get("weight_kg_override", {}) or {}
    w = w_over.get(test.test_id, test.weight_kg)
    if src == "column" and test.df["vo2_kg"].notna().sum() > 20:
        return test.df["vo2_kg"].to_numpy(float)
    if not np.isfinite(w) or w <= 0:
        raise ConfigError(f"{test.path.name}: no usable body mass for VO2/kg. Add lab.weight_kg_override "
                          f"{{'{test.test_id}': <kg>}} to config.yaml or use cpet.vo2_kg_source: column.")
    return ml_min_to_ml_kg_min(test.df["vo2"].to_numpy(float), w)


def measured_vo2max(test: CpetTest, cfg: dict) -> dict:
    """Highest rolling mean of VO2 + maximal-effort criteria. All times in seconds."""
    c = cfg["cpet"]
    roll = int(c["vo2max_rolling_s"])
    df = test.df.copy()
    df["vo2_kg_use"] = vo2_kg_series(test, cfg)
    g = to_1s_grid(df, ["vo2", "vo2_kg_use", "rer", "hr"])
    r = g[["vo2", "vo2_kg_use", "rer", "hr"]].rolling(roll, min_periods=int(roll * 0.8)).mean()
    i = int(np.nanargmax(r["vo2"].to_numpy()))
    peak_ml = float(r["vo2"].iloc[i])
    peak_kg = float(r["vo2_kg_use"].iloc[i])
    t_peak = float(g["t_s"].iloc[i])
    lb = int(c["max_criteria"]["plateau_lookback_s"])
    j = max(0, i - lb)
    delta = peak_ml - float(r["vo2"].iloc[j]) if np.isfinite(r["vo2"].iloc[j]) else np.nan
    rer_peak = float(np.nanmax(r["rer"].to_numpy()))
    hr_max = float(np.nanmax(r["hr"].to_numpy())) if np.isfinite(r["hr"]).any() else np.nan
    age = _to_float(test.meta.get("Age"))
    return dict(
        vo2max_ml_min=peak_ml, vo2max_ml_kg_min=peak_kg,
        vo2max_ml_kg_min_computed=peak_ml / test.weight_kg if np.isfinite(test.weight_kg) else np.nan,
        t_peak_s=t_peak, t_end_s=float(g["t_s"].iloc[-1]),
        rer_peak_30s=rer_peak, hr_max=hr_max,
        hr_max_pct_pred=hr_max / (220 - age) if np.isfinite(age) and np.isfinite(hr_max) else np.nan,
        vo2_delta_last_lookback_ml_min=delta,
        fail_rer=bool(rer_peak < c["max_criteria"]["rer_min"]),
        no_plateau=bool(not (delta < c["max_criteria"]["plateau_ml_min"])) if np.isfinite(delta) else True,
    )


def lab_rest_hr(g: pd.DataFrame) -> float:
    """Resting HR of a lab test: lowest 30-s mean HR in the first 3 minutes."""
    h = g.loc[g["t_s"] <= 180, "hr"].rolling(30, min_periods=20).mean()
    return float(np.nanmin(h)) if np.isfinite(h).any() else float("nan")


def person_names_of_test(test: CpetTest) -> list[str]:
    """Candidate person names for a test: file stem and 'First Last' from meta-data."""
    first, last = str(test.meta.get("First Name", "")).strip(), str(test.meta.get("Last Name", "")).strip()
    names = [test.path.stem]
    if first:
        names.append(f"{first} {last}".strip())
    return names


def results_sheet_max(path: str | Path) -> dict:
    """Values in the 'Max' column of the 'Results' sheet (VO2, VO2/Kg, RQ, METS, Speed, Grade) if present."""
    out: dict = {}
    try:
        wb = load_workbook(path, read_only=True, data_only=True)
        if "Results" not in wb.sheetnames:
            return out
        rows = [list(r) for r in wb["Results"].iter_rows(values_only=True)]
        wb.close()
    except Exception:  # noqa: BLE001
        return out
    max_col = None
    for r in rows:
        if r and r[0] == "Parameter" and "Max" in [str(x) for x in r]:
            max_col = [str(x) for x in r].index("Max")
        elif r and max_col is not None and r[0] in ("VO2", "VO2/Kg", "RQ", "METS", "Speed", "Grade", "HR") and r[0] not in out:
            if max_col < len(r) and isinstance(r[max_col], (int, float)):
                out[r[0]] = float(r[max_col])
    return out
