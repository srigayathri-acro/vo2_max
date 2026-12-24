"""Wearable exports (HR + accelerometer RMS) -> tidy DataFrames. Times are epoch seconds (UTC)."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ConfigError

HR_PAT, RMS_PAT = "Corrected-HR-Training", "Accelerometer-RMS"


def read_stream(folder: Path, pattern: str) -> pd.DataFrame:
    """All CSVs inside zips / loose CSVs whose file name contains `pattern` -> session_id, t, value."""
    frames = []
    for p in sorted(Path(folder).iterdir()):
        if pattern.lower() not in p.name.lower():
            continue
        blobs = []
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                blobs = [z.read(n) for n in z.namelist() if n.lower().endswith(".csv")]
        elif p.suffix.lower() == ".csv":
            blobs = [p.read_bytes()]
        for b in blobs:
            d = pd.read_csv(io.BytesIO(b))
            if d.empty:
                continue
            need = {"session_id", "timestamp", "value"}
            if not need.issubset(d.columns):
                raise ConfigError(f"{p.name}: expected columns {sorted(need)}, found {list(d.columns)}")
            frames.append(d[["session_id", "timestamp", "value"]])
    if not frames:
        raise ConfigError(f"No '{pattern}' files found in {folder}")
    d = pd.concat(frames, ignore_index=True)
    ts = pd.to_datetime(d["timestamp"], utc=True, errors="coerce")
    d["t"] = (ts - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    d = d.dropna(subset=["t"]).drop_duplicates(["session_id", "t"]).sort_values(["session_id", "t"])
    return d[["session_id", "t", "value"]].reset_index(drop=True)


def load_folder(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    return read_stream(folder, HR_PAT), read_stream(folder, RMS_PAT)
