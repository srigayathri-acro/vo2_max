"""CPET workbooks: we keep ONLY the VO2max value (+ the test clock time and body data from the header).

Heart rate from the CPET is deliberately never read - HR comes from the wearable.
"""
from __future__ import annotations

import datetime as dt
import re
import warnings
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from .config import ConfigError

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")
META_KEYS = {"Test date", "Test Time", "Test Duration", "Exercise Duration", "First Name", "Gender", "Age",
             "Height (cm)", "Weight (kg)", "Maximal Effort"}


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _secs(v) -> float:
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


def find_cpet_file(folder: Path, needle: str) -> Path:
    hits = [p for p in sorted(folder.iterdir())
            if p.suffix.lower() in (".xlsx", ".xlsm") and not p.name.startswith("~$")
            and needle.lower() in p.name.lower()]
    if len(hits) != 1:
        raise ConfigError(f"CPET file for '{needle}': expected exactly 1 match in {folder}, found "
                          f"{[h.name for h in hits]}. Fix cpet_file in config.yaml.")
    return hits[0]


def _results_max(wb) -> dict:
    out: dict = {}
    if "Results" not in wb.sheetnames:
        return out
    rows = [list(r) for r in wb["Results"].iter_rows(values_only=True)]
    col = None
    for r in rows:
        if r and r[0] == "Parameter" and "Max" in [str(x) for x in r]:
            col = [str(x) for x in r].index("Max")
        elif r and col is not None and r[0] in ("VO2", "VO2/Kg", "RQ") and r[0] not in out:
            if col < len(r) and isinstance(r[col], (int, float)):
                out[r[0]] = float(r[col])
    return out


def read_cpet(path: Path, cfg: dict) -> dict:
    """Return dict with vo2max (mL/kg/min, both definitions), RER peak, header data and the test clock times."""
    c = cfg["cpet"]
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        if c["sheet"] not in wb.sheetnames:
            raise ConfigError(f"{path.name}: sheet '{c['sheet']}' missing (have {wb.sheetnames}).")
        rows = [list(r) for r in wb[c["sheet"]].iter_rows(values_only=True)]
        res = _results_max(wb)
    finally:
        wb.close()
    meta: dict = {}
    for r in rows[:25]:
        for i in range(len(r) - 1):
            if isinstance(r[i], str) and r[i].strip() in META_KEYS and r[i + 1] is not None:
                meta.setdefault(r[i].strip(), r[i + 1])
    hdr = None
    for i, r in enumerate(rows[: c["header_scan_rows"]]):
        low = [str(x).strip().lower() for x in r if x is not None]
        if "t" in low and "vo2" in low:
            hdr = i
            break
    if hdr is None:
        raise ConfigError(f"{path.name}: no header row with 't' and 'VO2' in the first {c['header_scan_rows']} rows.")
    low = [str(x).strip().lower() if x is not None else "" for x in rows[hdr]]
    it, iv = low.index("t"), low.index("vo2")
    ik = low.index("vo2/kg") if "vo2/kg" in low else None
    ir = next((low.index(k) for k in ("rq", "rer", "r") if k in low), None)
    t, vk, rer = [], [], []
    for r in rows[hdr + 1:]:
        if it >= len(r):
            continue
        s = _secs(r[it])
        if np.isnan(s):
            continue
        t.append(s)
        vk.append(_f(r[ik]) if ik is not None and ik < len(r) else np.nan)
        rer.append(_f(r[ir]) if ir is not None and ir < len(r) else np.nan)
    t, vk, rer = np.array(t), np.array(vk), np.array(rer)
    if np.isfinite(vk).sum() < 20:
        raise ConfigError(f"{path.name}: fewer than 20 breaths with VO2/Kg.")
    o = np.argsort(t)
    t, vk, rer = t[o], vk[o], rer[o]
    grid = np.arange(np.ceil(t.min()), np.floor(t.max()) + 1)
    ok = np.isfinite(vk)
    g = np.interp(grid, t[ok], vk[ok])
    roll = np.convolve(g, np.ones(30) / 30, mode="valid")
    rolling = float(roll.max())
    gr = np.interp(grid, t[np.isfinite(rer)], rer[np.isfinite(rer)]) if np.isfinite(rer).sum() > 20 else np.full_like(g, np.nan)
    rer_peak = float(np.nanmax(np.convolve(gr, np.ones(30) / 30, mode="valid"))) if np.isfinite(gr).any() else float("nan")

    tdate = str(meta.get("Test date", ""))
    m = re.match(r"(\d{1,2})-(\d{1,2})-(\d{4})", tdate)
    start_epoch = float("nan")
    if m and isinstance(meta.get("Test Time"), dt.time):
        d, mo, y = map(int, m.groups())
        local = dt.datetime(y, mo, d) + dt.timedelta(seconds=_secs(meta["Test Time"]))
        utc = local - dt.timedelta(hours=float(c["timezone_offset_hours"]))
        start_epoch = (utc - dt.datetime(1970, 1, 1)).total_seconds()
    results_val = res.get("VO2/Kg", float("nan"))
    use = {"results_sheet": results_val, "rolling_30s": rolling}[c["vo2max_source"]]
    if not np.isfinite(use):
        use = rolling
    return dict(
        file=path.name, vo2max=float(use), vo2max_results_sheet=results_val, vo2max_rolling_30s=rolling,
        rer_peak=rer_peak, maximal_effort_flag=str(meta.get("Maximal Effort", "")),
        age=_f(meta.get("Age")), weight_kg=_f(meta.get("Weight (kg)")), height_cm=_f(meta.get("Height (cm)")),
        sex=str(meta.get("Gender", ""))[:1].upper(), test_date=tdate,
        test_start_epoch=start_epoch, test_duration_s=_secs(meta.get("Test Duration")),
        exercise_duration_s=_secs(meta.get("Exercise Duration")),
    )
