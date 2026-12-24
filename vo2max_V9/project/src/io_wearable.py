"""Reading wearable exports: per-athlete folders of zips/CSVs (HR + accelerometer RMS) and labels.csv."""
from __future__ import annotations

import io
import logging
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ConfigError
from .utils import name_match

log = logging.getLogger(__name__)


@dataclass
class AthleteRaw:
    """Raw (uncleaned) streams for one athlete. Times are epoch seconds (UTC, float)."""
    name: str
    folder: Path
    accel: pd.DataFrame                    # session_id, t, value
    hr: pd.DataFrame                       # session_id, t, value
    hr_quality: pd.DataFrame               # session_id, t, value (may be empty)
    readiness: pd.DataFrame                # session_id, t, value (morning rest HR samples; may be empty)
    sessions: pd.DataFrame                 # training-metrics rows (start/end, avg_hr, activities ...)
    athlete_ids: list[int] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    n_duplicate_rows: int = 0
    timezone_offsets: list[str] = field(default_factory=list)
    source_folders: list[Path] = field(default_factory=list)


def _iter_csv_payloads(folder: Path, pattern: str):
    """Yield (container_name, member_name, bytes) for every CSV inside zips / loose CSVs matching pattern."""
    for p in sorted(folder.iterdir()):
        if pattern.lower() not in p.name.lower():
            continue
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                for m in z.namelist():
                    if m.lower().endswith(".csv"):
                        yield p.name, m, z.read(m)
        elif p.suffix.lower() == ".csv":
            yield p.name, p.name, p.read_bytes()


def _read_stream(folder: Path, pattern: str) -> tuple[pd.DataFrame, int, list[str], list[int]]:
    frames, files, ids = [], set(), set()
    for cont, mem, payload in _iter_csv_payloads(folder, pattern):
        try:
            df = pd.read_csv(io.BytesIO(payload))
        except Exception as e:  # noqa: BLE001
            log.warning("Unreadable CSV %s::%s (%s)", cont, mem, e)
            continue
        if df.empty:
            continue
        need = {"session_id", "timestamp", "value"}
        if not need.issubset(df.columns):
            raise ConfigError(f"{folder.name}/{cont}::{mem}: expected columns {sorted(need)}, found "
                              f"{list(df.columns)}. Adjust athletes.streams / the loader for your export.")
        if "athlete_id" in df.columns:
            ids.update(int(x) for x in df["athlete_id"].dropna().unique())
        files.add(cont)
        frames.append(df[["session_id", "timestamp", "value"]])
    if not frames:
        return pd.DataFrame(columns=["session_id", "t", "value"]), 0, [], sorted(ids)
    d = pd.concat(frames, ignore_index=True)
    ts = pd.to_datetime(d["timestamp"], utc=True, errors="coerce")
    d["t"] = (ts - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)   # unit-independent epoch seconds
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    n0 = len(d)
    d = d.dropna(subset=["t"]).drop_duplicates(["session_id", "t"]).sort_values(["session_id", "t"])
    return d[["session_id", "t", "value"]].reset_index(drop=True), n0 - len(d), sorted(files), sorted(ids)


def load_athlete(folder: str | Path, cfg: dict) -> AthleteRaw:
    """Load all streams of one athlete folder."""
    folder = Path(folder)
    s = cfg["athletes"]["streams"]
    acc, d1, f1, ids1 = _read_stream(folder, s["accel"])
    hr, d2, f2, ids2 = _read_stream(folder, s["hr"])
    hq, _, _, _ = _read_stream(folder, s["hr_quality"])
    rd, _, f3, _ = _read_stream(folder, s["hr_readiness"])
    metrics, tz = [], set()
    for cont, mem, payload in _iter_csv_payloads(folder, s["training_metrics"]):
        m = pd.read_csv(io.BytesIO(payload))
        metrics.append(m)
        if "timezone_offset" in m:
            tz.update(m["timezone_offset"].dropna().astype(str).unique())
    sess = pd.concat(metrics, ignore_index=True).drop_duplicates("session_id") if metrics else pd.DataFrame()
    return AthleteRaw(name=folder.name, folder=folder, accel=acc, hr=hr, hr_quality=hq, readiness=rd,
                      sessions=sess, athlete_ids=sorted(set(ids1) | set(ids2)), files=sorted(set(f1) | set(f2) | set(f3)),
                      n_duplicate_rows=d1 + d2, timezone_offsets=sorted(tz), source_folders=[folder])


def discover_athletes(wear_dir: str | Path) -> list[Path]:
    """Athlete sub-folders that contain at least one file."""
    wear_dir = Path(wear_dir)
    if not wear_dir.exists():
        raise ConfigError(f"Wearable folder not found: {wear_dir}. Edit paths.wearable in config.yaml.")
    return sorted(p for p in wear_dir.iterdir() if p.is_dir() and any(p.iterdir()))


def read_labels(cfg: dict, path: str | Path) -> pd.DataFrame:
    """Read labels.csv and rename to the canonical column names. Raises with a hint on missing columns."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Labels file not found: {path}. Edit paths.labels in config.yaml.")
    df = pd.read_csv(path)
    cmap = cfg["labels"]["columns"]
    missing = [v for k, v in cmap.items() if v not in df.columns and k in ("person_id", "vo2max")]
    if missing:
        raise ConfigError(f"{path.name}: required columns {missing} not found (have {list(df.columns)}). "
                          f"Fix labels.columns in config.yaml.")
    ren = {v: k for k, v in cmap.items() if v in df.columns}
    df = df.rename(columns=ren)
    for k in cmap:
        if k not in df.columns:
            df[k] = np.nan
    df["person_id"] = df["person_id"].astype(str).str.strip()
    df["sex_num"] = df["sex"].map(cfg["labels"]["sex_coding"])
    return df


def match_label_to_folders(label_name: str, folders: list[Path], aliases: dict) -> list[Path]:
    """Folders that belong to a labelled person (name match + configured aliases)."""
    names = [label_name] + list((aliases or {}).get(label_name, []))
    out = []
    for f in folders:
        if any(name_match(n, f.name) == "full" for n in names):
            out.append(f)
    return out


def load_person(folders: list[Path], cfg: dict) -> AthleteRaw:
    """Load and merge several folders that belong to one person (aliases)."""
    parts = [load_athlete(f, cfg) for f in folders]
    if len(parts) == 1:
        return parts[0]
    base = parts[0]
    cat = lambda k: pd.concat([getattr(p, k) for p in parts], ignore_index=True).drop_duplicates(["session_id", "t"]).sort_values(["session_id", "t"]).reset_index(drop=True)  # noqa: E731
    return AthleteRaw(name=base.name, folder=base.folder, accel=cat("accel"), hr=cat("hr"),
                      hr_quality=cat("hr_quality"), readiness=cat("readiness"),
                      sessions=pd.concat([p.sessions for p in parts], ignore_index=True),
                      athlete_ids=sorted({i for p in parts for i in p.athlete_ids}),
                      files=sorted({x for p in parts for x in p.files}),
                      n_duplicate_rows=sum(p.n_duplicate_rows for p in parts),
                      timezone_offsets=sorted({x for p in parts for x in p.timezone_offsets}),
                      source_folders=[f for p in parts for f in p.source_folders])
