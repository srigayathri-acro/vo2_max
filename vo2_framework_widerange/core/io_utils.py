"""Readers for every file type used in the project.

1. CPET lab files (.xlsx/.xlsm)      -> read_cpet()             (training / testing)
2. Wearable athlete folders (zips)   -> read_wearable_athlete() (RMS state model + VO2max training)
3. Any new HR/RMS csv you give later -> read_input()            (prediction on unseen data)
"""
import datetime as dt
import glob
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- CPET lab files
@dataclass
class CpetTest:
    athlete: str
    file: str
    sex: int             # 1 = male, 0 = female
    age: float
    height: float
    weight: float
    hr_max_sheet: float
    vo2max_label: float  # ml/kg/min, 'Max' column of the Results sheet
    df: pd.DataFrame     # t, rf (breaths/min), hr, vo2_kg, vo2_ml, speed, grade, phase


def _to_seconds(x):
    if isinstance(x, dt.time):
        return x.hour * 3600 + x.minute * 60 + x.second
    if isinstance(x, dt.timedelta):
        return x.total_seconds()
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def read_cpet(path) -> CpetTest:
    path = str(path)
    raw = pd.read_excel(path, sheet_name="Data", header=None, engine="openpyxl")
    meta = {}
    for r in range(0, 14):
        for c in (0, 3, 6):
            k, v = raw.iloc[r, c], raw.iloc[r, c + 1]
            if isinstance(k, str):
                meta[k.strip()] = v
    header = list(raw.iloc[0, 9:])
    body = raw.iloc[1:, 9:].copy()
    body.columns = header
    body = body.loc[:, [c for c in body.columns if isinstance(c, str)]]
    body["t"] = body["t"].map(_to_seconds)
    body = body[body["t"].notna()]
    for c in ("HR", "VO2", "VO2/Kg", "Speed", "Grade"):
        body[c] = pd.to_numeric(body[c], errors="coerce")
    rf = pd.to_numeric(body["Rf"], errors="coerce").values if "Rf" in body.columns else np.full(len(body), np.nan)
    df = pd.DataFrame({
        "t": body["t"].values, "rf": rf, "hr": body["HR"].values, "vo2_ml": body["VO2"].values,
        "vo2_kg": body["VO2/Kg"].values, "speed": body["Speed"].values,
        "grade": body["Grade"].values, "phase": body["Phase"].astype(str).values,
    }).dropna(subset=["hr", "vo2_kg"]).sort_values("t").reset_index(drop=True)

    res = pd.read_excel(path, sheet_name="Results", header=None, engine="openpyxl")
    label = np.nan
    hdr_row = res.index[res[0].astype(str).str.strip() == "Parameter"]
    if len(hdr_row):
        cols = list(res.iloc[hdr_row[0]])
        if "Max" in cols:
            ci = cols.index("Max")
            rr = res.index[res[0].astype(str).str.strip() == "VO2/Kg"]
            if len(rr):
                label = pd.to_numeric(res.iloc[rr[0], ci], errors="coerce")
    if not np.isfinite(label):  # fallback: best 30 s rolling mean
        label = df["vo2_kg"].rolling(10, min_periods=5).mean().max()

    name = str(meta.get("First Name", Path(path).stem)).strip()
    sex = 1 if str(meta.get("Gender", "Male")).lower().startswith("m") else 0
    return CpetTest(
        athlete=name, file=Path(path).name, sex=sex,
        age=float(meta.get("Age", np.nan)), height=float(meta.get("Height (cm)", np.nan)),
        weight=float(meta.get("Weight (kg)", np.nan)),
        hr_max_sheet=float(meta.get("HR Max", df["hr"].max())), vo2max_label=float(label), df=df)


def read_cpet_folder(folder):
    files = sorted(glob.glob(str(Path(folder) / "*.xls*")))
    return [read_cpet(f) for f in files if not Path(f).name.startswith("~$")]


# ----------------------------------------------------------------------------- wearable folders
@dataclass
class Session:
    session_id: str
    df: pd.DataFrame            # timestamp, hr, rms
    comment: str = ""


@dataclass
class WearableAthlete:
    name: str
    sessions: list = field(default_factory=list)
    readiness_hr: pd.Series = None
    metrics: pd.DataFrame = None


def _read_zip_csvs(folder, kind):
    out = {}
    for z in glob.glob(str(Path(folder) / f"*{kind}*.zip")):
        try:
            zf = zipfile.ZipFile(z)
        except zipfile.BadZipFile:
            continue
        for n in zf.namelist():
            if n.lower().endswith(".csv"):
                out[Path(n).name] = pd.read_csv(zf.open(n))
    return out


def read_wearable_athlete(folder) -> WearableAthlete:
    """One athlete folder holding *_Accelerometer-RMS*.zip and *_Corrected-HR-Training*.zip."""
    folder = Path(folder)
    rms, hr = _read_zip_csvs(folder, "Accelerometer-RMS"), _read_zip_csvs(folder, "Corrected-HR-Training")
    ready = _read_zip_csvs(folder, "Corrected-HR-Readiness")
    metrics = None
    mf = glob.glob(str(folder / "*Training-Metrics*.csv"))
    if mf:
        metrics = pd.read_csv(mf[0])
    a = WearableAthlete(name=folder.name, metrics=metrics)
    for fname, r in rms.items():
        h = hr.get(fname)
        if h is None:
            continue
        m = r[["timestamp", "value"]].rename(columns={"value": "rms"}).merge(
            h[["timestamp", "value"]].rename(columns={"value": "hr"}), on="timestamp")
        m["timestamp"] = pd.to_datetime(m["timestamp"], utc=True)
        sid = str(r["session_id"].iloc[0]) if "session_id" in r else fname
        comment = ""
        if metrics is not None and "session_id" in metrics:
            row = metrics[metrics["session_id"] == sid]
            if len(row) and pd.notna(row["session_comment"].iloc[0]):
                comment = str(row["session_comment"].iloc[0])
        if len(m) > 20:
            a.sessions.append(Session(sid, m[["timestamp", "hr", "rms"]], comment))
    if ready:
        a.readiness_hr = pd.concat([d["value"] for d in ready.values()], ignore_index=True)
    return a


def read_wearable_root(root):
    root = Path(root)
    return [read_wearable_athlete(p) for p in sorted(root.iterdir()) if p.is_dir()]


# ----------------------------------------------------------------------------- unseen input
_ALIASES = {
    "timestamp": ["timestamp", "time", "datetime", "date_time", "t"],
    "hr": ["hr", "heart_rate", "heartrate", "bpm", "value_hr"],
    "rms": ["rms", "accelerometer_rms", "acc_rms", "movement_rms", "value_rms"],
    "session_id": ["session_id", "session"],
    "rf": ["rf", "breathing_rate", "resp_rate", "respiratory_rate", "respiration_rate", "br", "breaths_per_min"],
}


def _find(df, key):
    low = {c.lower().strip(): c for c in df.columns}
    for a in _ALIASES[key]:
        if a in low:
            return low[a]
    return None


def read_input(path=None, hr_path=None, rms_path=None) -> pd.DataFrame:
    """df[session_id, timestamp, hr, rms] from either
       (a) ONE csv with timestamp, hr, rms columns        -> path=...   (+ optional rf = breathing rate, breaths/min)
       (b) TWO wearable-style csvs (timestamp,value)      -> hr_path=..., rms_path=..."""
    if path:
        d = pd.read_csv(path)
        found = {k: _find(d, k) for k in ("timestamp", "hr", "rms")}
        if not all(found.values()):
            raise ValueError(f"{path}: need timestamp, hr and rms columns. Found: {list(d.columns)}")
        out = pd.DataFrame({k: d[v] for k, v in found.items()})
        rc = _find(d, "rf")                      # OPTIONAL breathing rate (breaths/min)
        if rc:
            out["rf"] = pd.to_numeric(d[rc], errors="coerce")
        sc = _find(d, "session_id")
        out["session_id"] = d[sc] if sc else Path(path).stem
    else:
        h, r = pd.read_csv(hr_path), pd.read_csv(rms_path)
        out = r[["timestamp", "value"]].rename(columns={"value": "rms"}).merge(
            h[["timestamp", "value"]].rename(columns={"value": "hr"}), on="timestamp")
        out["session_id"] = Path(hr_path).stem
    ts = out["timestamp"]
    if pd.api.types.is_numeric_dtype(ts):  # seconds since start
        out["timestamp"] = pd.Timestamp("2000-01-01", tz="UTC") + pd.to_timedelta(ts, unit="s")
    else:
        out["timestamp"] = pd.to_datetime(ts, utc=True)
    return out.sort_values(["session_id", "timestamp"]).reset_index(drop=True)
