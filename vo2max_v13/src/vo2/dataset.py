"""Athlete table for the whole pool: label (CPET workbook or labels table) + wearable HR/RMS features + data-quality audit.
Windows are cached per athlete in cache/. Shared sensor folders are split by CPET CLOCK TIME only."""
from __future__ import annotations
import hashlib, logging, pickle
import numpy as np
import pandas as pd
from .config import ConfigError
from .features import athlete_features
from .io_cpet import find_cpet_file, read_cpet
from .io_wearable import load_folder
from .windows import build_windows

log = logging.getLogger(__name__)


def _iso(epoch: float) -> str:
    return pd.Timestamp(epoch, unit="s", tz="UTC").tz_convert("Asia/Kolkata").strftime("%Y-%m-%d %H:%M")


def select_sessions(hr: pd.DataFrame, rms: pd.DataFrame, lo: float, hi: float):
    span = hr.groupby("session_id")["t"].agg(["min", "max"])
    keep = span[(np.minimum(span["max"], hi) - np.maximum(span["min"], lo)) > 0].index
    return hr[hr["session_id"].isin(keep)], rms[rms["session_id"].isin(keep)], list(keep)


def range_of(v: float, ranges: dict) -> str:
    for k, (lo, hi) in ranges.items():
        if lo <= v < hi:
            return k
    return "unknown"


def _windows(a: dict, cfg: dict, L: dict | None):
    key = hashlib.md5(repr((a["wear_root"], a["wearable_folder"], a.get("shared_folder"), L and L["test_start_epoch"],
                            cfg["cleaning"], cfg["windowing"], cfg["shared_session"])).encode()).hexdigest()[:12]
    cp = cfg["_cache_dir"] / f"{a['name'].replace(' ', '_')}_{key}.pkl"
    if cp.exists():
        return pickle.loads(cp.read_bytes())
    fol = cfg["_roots"][a["wear_root"]] / a["wearable_folder"]
    if not fol.exists():
        raise ConfigError(f"Wearable folder missing for {a['name']}: {fol}")
    log.info("  loading wearable %s", fol)
    hr, rms = load_folder(fol)
    n_sess = hr["session_id"].nunique()
    if a.get("shared_folder"):
        pad = cfg["shared_session"]["pad_s"]
        lo, hi = L["test_start_epoch"] - pad, L["test_start_epoch"] + L["test_duration_s"] + pad
        hr, rms, kept = select_sessions(hr, rms, lo, hi)
        if not kept:
            raise ConfigError(f"{a['name']}: no wearable session overlaps the CPET test time.")
        n_sess = len(kept)
    res = dict(w=build_windows(hr, rms, cfg), t0=float(hr["t"].min()), t1=float(hr["t"].max()), n_sess=n_sess)
    cfg["_cache_dir"].mkdir(parents=True, exist_ok=True)
    cp.write_bytes(pickle.dumps(res))
    return res


def build_dataset(cfg: dict):
    rows, audit = [], []
    for a in cfg["pool"]:
        name = a["name"]; log.info("athlete %s", name)
        L = None
        if a["label"] == "cpet":
            L = read_cpet(find_cpet_file(cfg["_roots"][a["cpet_root"]], a["cpet_file"]), cfg)
            lab = dict(vo2max=L["vo2max"], age=L["age"], sex=L["sex"], weight_kg=L["weight_kg"], height_cm=L["height_cm"])
        else:
            lab = {k: a[k] for k in ("vo2max", "age", "sex", "weight_kg", "height_cm")}
        W = _windows(a, cfg, L); w = W["w"]
        if len(w) < 20:
            raise ConfigError(f"{name}: only {len(w)} valid windows.")
        f = athlete_features(w, cfg)
        hours = len(w) * cfg["windowing"]["step_s"] / 3600
        rows.append(dict(athlete=name, label_source=a["label"], session_type=a["session_type"],
                         ramp=float(a["session_type"] == "ramp_test"), vo2max=float(lab["vo2max"]),
                         vo2_range=range_of(float(lab["vo2max"]), cfg["ranges"]), age=float(lab["age"]),
                         sex_f=1.0 if lab["sex"] == "F" else 0.0, weight_kg=float(lab["weight_kg"]),
                         height_cm=float(lab["height_cm"]), bmi=lab["weight_kg"] / (lab["height_cm"] / 100) ** 2,
                         hours_used=round(hours, 2), **f))
        flags = []
        gap = np.nan; rer = np.nan; dur = np.nan
        if L is not None:
            ts = L["test_start_epoch"]; rer = L["rer_peak"]; dur = L["test_duration_s"]
            gap = 0.0 if (W["t0"] <= ts <= W["t1"] or a.get("shared_folder") or not np.isfinite(ts)) else min(abs(ts - W["t0"]), abs(ts - W["t1"])) / 86400
            if np.isfinite(rer) and rer < 1.10: flags.append("RER<1.10 (maybe not maximal)")
            if L["vo2max"] < 30: flags.append("VO2max < 30 (check test)")
            if dur < 720: flags.append("CPET shorter than 12 min")
            if gap > 14: flags.append(f"wearable {gap:.0f} d away from CPET date")
        else:
            flags.append("label from labels.csv (no CPET workbook)")
        audit.append(dict(athlete=name, label_source=a["label"], session_type=a["session_type"], vo2max=lab["vo2max"],
                          vo2_range=rows[-1]["vo2_range"], cpet_file=L["file"] if L else "", rer_peak=round(rer, 2) if np.isfinite(rer) else np.nan,
                          cpet_duration_min=round(dur / 60, 1) if np.isfinite(dur) else np.nan, days_cpet_to_wearable=round(gap, 1) if np.isfinite(gap) else np.nan,
                          wearable_first=_iso(W["t0"]), wearable_last=_iso(W["t1"]), sessions_used=W["n_sess"], hours_used=round(hours, 2),
                          n_flags=len(flags), flags="; ".join(flags)))
    return pd.DataFrame(rows), pd.DataFrame(audit)
