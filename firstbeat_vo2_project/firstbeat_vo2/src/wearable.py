"""Read the wearable exports (HR every ~3 s inside per-session CSVs, zipped) and build athlete profiles."""
from __future__ import annotations
import io, re, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from . import config as C
from .cpet_loader import find_cpet_files, load_test

MAX_GAP_S = 15          # HR gaps longer than this split a session into separate segments


def _zip_for(athlete_dir: Path, key: str):
    z = sorted(athlete_dir.glob(f"*{key}*.zip"))
    return z[0] if z else None


def iter_sessions(athlete_dir: Path, kind="Corrected-HR-Training-Sessions"):
    """Yield (session_name, DataFrame[timestamp, value]) from the zip with the given kind."""
    z = _zip_for(Path(athlete_dir), kind)
    if z is None:
        return
    with zipfile.ZipFile(z) as zf:
        for n in sorted(zf.namelist()):
            if n.lower().endswith(".csv"):
                df = pd.read_csv(io.BytesIO(zf.read(n)))
                if len(df) < 5 or "value" not in df:
                    continue
                df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
                yield Path(n).stem, df.sort_values("timestamp").reset_index(drop=True)


def to_segments(df: pd.DataFrame, max_gap=MAX_GAP_S):
    """Split at gaps; resample each segment to 1 Hz by linear interpolation. Yields (t0, hr_array)."""
    t = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds().values
    v = df["value"].astype(float).values
    ok = np.isfinite(v) & (v > 30) & (v < 250)
    t, v = t[ok], v[ok]
    if len(t) < 5:
        return
    cuts = np.where(np.diff(t) > max_gap)[0] + 1
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(t)]):
        if b - a < 5:
            continue
        grid = np.arange(np.ceil(t[a]), np.floor(t[b - 1]) + 1, 1.0)
        yield df["timestamp"].iloc[0] + pd.to_timedelta(grid[0], unit="s"), np.interp(grid, t[a:b], v[a:b])


def _tokens(s):
    return [w for w in re.split(r"[^a-z]+", s.lower()) if w]


def match_cpet(athlete: str, cpet_files):
    """Full name tokens must all appear; a single-letter token (initial) must match the initial of a
    *different* token (so 'Vignesh V' does not match 'Vignesh M')."""
    at = _tokens(athlete)
    full = [w for w in at if len(w) > 1]
    inits = [w for w in at if len(w) == 1]
    hits = []
    for f in cpet_files:
        ct = _tokens(f.stem)
        if not all(w in ct for w in full):
            continue
        rest = list(ct)
        for w in full:
            rest.remove(w)
        if all(any(c.startswith(i) or c == i for c in rest) for i in inits):
            hits.append(f)
    return hits


def resting_hr(athlete_dir: Path) -> float:
    vals = []
    for _, df in iter_sessions(athlete_dir, "Corrected-HR-Readiness-Sessions"):
        v = df["value"].astype(float)
        vals.append(v.rolling(20, min_periods=10).mean().min())
    return float(np.nanpercentile(vals, 10)) if vals else np.nan


def observed_hrmax(athlete_dir: Path) -> float:
    allv = []
    for _, df in iter_sessions(athlete_dir):
        v = df["value"].astype(float).values
        allv.append(v[(v > 30) & (v < 250)])
    return float(np.percentile(np.concatenate(allv), 99.95)) if allv else np.nan


def build_profile(athlete_dir: Path, overrides: dict | None = None, name: str | None = None) -> dict:
    """Priority: profile CSV > matching lab CPET > data-derived estimate (flagged)."""
    name = name or Path(athlete_dir).name
    prof = dict(athlete=name, source="estimated", hrmax=np.nan, vo2max=np.nan)
    hits = match_cpet(name, find_cpet_files(C.TRAIN_DIRS + [C.HOLDOUT_DIR]))
    if hits:
        infos = [load_test(h)["info"] for h in hits]
        prof.update(source="lab CPET: " + "; ".join(i["file"][:30] for i in infos),
                    hrmax=max(i["hrmax"] for i in infos), vo2max=max(i["vo2max"] for i in infos))
    obs = observed_hrmax(athlete_dir)
    if not np.isfinite(prof["hrmax"]):
        prof["hrmax"] = obs
    prof["hr_obs_p99.95"] = obs
    prof["hr_rest"] = resting_hr(athlete_dir)
    if not np.isfinite(prof["vo2max"]):          # Uth et al. 2004: VO2max ~ 15.3 x HRmax/HRrest (rough!)
        rest = prof["hr_rest"] if np.isfinite(prof["hr_rest"]) else 60.0
        prof["vo2max"] = 15.3 * prof["hrmax"] / rest
    if overrides:
        for k, v in overrides.items():
            if k in ("hrmax", "vo2max") and pd.notna(v):
                prof[k] = float(v); prof["source"] = "profile csv"
    return prof
