"""Read COSMED/Netrin CPET Excel files -> 1 Hz table + subject metadata."""
from __future__ import annotations
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
from . import config as C


def _to_seconds(x):
    if isinstance(x, dt.time):
        return x.hour * 3600 + x.minute * 60 + x.second + x.microsecond / 1e6
    if isinstance(x, dt.timedelta):
        return x.total_seconds()
    try:
        return float(x)
    except Exception:
        return np.nan


def read_cpet(path) -> tuple[pd.DataFrame, dict]:
    path = Path(path)
    raw = pd.read_excel(path, sheet_name="Data", header=None, engine="openpyxl")
    meta = {}
    for i in range(min(16, len(raw))):
        for k, v in ((0, 1), (3, 4), (6, 7)):
            lab = raw.iat[i, k] if raw.shape[1] > v else None
            if isinstance(lab, str):
                meta[lab.strip()] = raw.iat[i, v]
    hdr = [str(h) for h in raw.iloc[0, 9:].tolist()]
    seen, cols = {}, []
    for h in hdr:                                    # de-duplicate column names
        seen[h] = seen.get(h, 0) + 1
        cols.append(h if seen[h] == 1 else f"{h}.{seen[h]}")
    body = raw.iloc[2:, 9:].copy()
    body.columns = cols
    body["t_s"] = body["t"].map(_to_seconds)
    body = body.dropna(subset=["t_s"])
    for c in ["Rf", "VO2", "VO2/Kg", "HR", "Speed", "Grade"]:
        if c in body:
            body[c] = pd.to_numeric(body[c], errors="coerce")
    body["Phase"] = body.get("Phase", "").astype(str)
    return body.reset_index(drop=True), meta


def subject_info(meta: dict, body: pd.DataFrame) -> dict:
    g = str(meta.get("Gender", "")).strip().lower()
    return dict(
        name=f"{meta.get('First Name', '')} {meta.get('Last Name', '')}".strip(),
        sex="M" if g.startswith("m") else "F" if g.startswith("f") else "",
        age=float(meta.get("Age", np.nan)),
        height_cm=float(meta.get("Height (cm)", np.nan)),
        weight_kg=float(meta.get("Weight (kg)", np.nan)),
        hrmax_cart=float(pd.to_numeric(meta.get("HR Max"), errors="coerce")),
    )


def to_1hz(body: pd.DataFrame, weight_kg: float) -> pd.DataFrame:
    """Interpolate breath-by-breath data to a regular 1 s grid."""
    b = body.sort_values("t_s").drop_duplicates("t_s")
    vo2kg = b["VO2/Kg"].where(b["VO2/Kg"].notna(), b["VO2"] / weight_kg)
    hr = b["HR"].where(b["HR"] > 35)
    grid = np.arange(np.ceil(b["t_s"].min()), np.floor(b["t_s"].max()) + 1, 1.0)
    out = pd.DataFrame({"t": grid})
    for name, ser in (("hr", hr), ("vo2_raw", vo2kg), ("rf", b["Rf"]),
                      ("speed", b["Speed"]), ("grade", b["Grade"])):
        m = ser.notna()
        out[name] = np.interp(grid, b["t_s"][m], ser[m]) if m.sum() > 5 else np.nan
    ph = b["Phase"].where(b["Phase"].str.len() > 0)
    idx = np.searchsorted(b["t_s"].values, grid).clip(0, len(b) - 1)
    out["phase"] = ph.ffill().bfill().values[idx]
    return out


def load_test(path) -> dict:
    body, meta = read_cpet(path)
    info = subject_info(meta, body)
    df = to_1hz(body, info["weight_kg"])
    df = df.dropna(subset=["hr", "vo2_raw"]).reset_index(drop=True)
    df["vo2"] = df["vo2_raw"].rolling(C.VO2_SMOOTH_S, center=True, min_periods=3).mean()
    obs = float(np.nanmax(df["hr"].rolling(5, center=True, min_periods=1).mean()))
    pred = info["hrmax_cart"]          # the cart stores the age-predicted HRmax (~220-age)
    # sub-maximal tests would bias %HRmax, so never go below the preset/predicted value
    info["hrmax"] = max(obs, pred) if np.isfinite(pred) else obs
    info["vo2max"] = float(df["vo2_raw"].rolling(C.VO2MAX_WINDOW_S, center=True, min_periods=10).mean().max())
    info["file"] = Path(path).name
    info["subject"] = Path(path).stem
    return dict(df=df, info=info)


def find_cpet_files(dirs) -> list[Path]:
    files = []
    for d in ([dirs] if isinstance(dirs, (str, Path)) else dirs):
        d = Path(d)
        if d.exists():
            files += [p for p in sorted(d.iterdir())
                      if p.suffix.lower() in (".xlsx", ".xlsm") and not p.name.startswith("~")]
    return files
