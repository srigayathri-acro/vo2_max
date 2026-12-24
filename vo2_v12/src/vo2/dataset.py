"""Builds the athlete table: label (VO2max from CPET) + features (wearable HR/RMS) for every athlete.

Shared sensor folders (several athletes, one device) are split by CPET CLOCK TIME only - never by CPET heart rate.
"""
from __future__ import annotations
import logging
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
    """Keep sessions whose time span overlaps [lo, hi] (epoch seconds)."""
    span = hr.groupby("session_id")["t"].agg(["min", "max"])
    keep = span[(np.minimum(span["max"], hi) - np.maximum(span["min"], lo)) > 0].index
    return hr[hr["session_id"].isin(keep)], rms[rms["session_id"].isin(keep)], list(keep)


def build_dataset(cfg: dict, which: str = "athletes"):
    """which='athletes' -> training set (CPET from v12 data); 'test_athletes' -> external test set (CPET from v11)."""
    wear = cfg["_wearable_dir"]
    cpet = cfg["_cpet_dir"] if which == "athletes" else cfg["_test_cpet_dir"]
    for p in (wear, cpet):
        if not p.exists():
            raise ConfigError(f"Folder not found: {p}.")
    cache, rows, wins, audit = {}, [], {}, []
    for a in cfg[which]:
        name = a["name"]
        fol = wear / a["wearable_folder"]
        if not fol.exists():
            raise ConfigError(f"Wearable folder missing for {name}: {fol}")
        if fol not in cache:
            cache[fol] = load_folder(fol)
        hr, rms = cache[fol]
        L = read_cpet(find_cpet_file(cpet, a["cpet_file"]), cfg)
        n_sess = hr["session_id"].nunique()
        if a.get("shared_folder"):
            pad = cfg["shared_session"]["pad_s"]
            lo, hi = L["test_start_epoch"] - pad, L["test_start_epoch"] + L["test_duration_s"] + pad
            hr, rms, kept = select_sessions(hr, rms, lo, hi)
            if not kept:
                raise ConfigError(f"{name}: no wearable session overlaps the CPET test time in {fol.name}.")
            n_sess = len(kept)
        w = build_windows(hr, rms, cfg)
        if len(w) < 20:
            raise ConfigError(f"{name}: only {len(w)} valid windows.")
        wins[name] = w
        f = athlete_features(w, cfg)
        t0, t1 = float(hr["t"].min()), float(hr["t"].max())
        ts = L["test_start_epoch"]
        gap = 0.0 if (t0 <= ts <= t1 or a.get("shared_folder")) else min(abs(ts - t0), abs(ts - t1)) / 86400
        sex_f = 1.0 if L["sex"] == "F" else 0.0
        rows.append(dict(athlete=name, session_type=a["session_type"], ramp=float(a["session_type"] == "ramp_test"),
                         vo2max=L["vo2max"], age=L["age"], sex_f=sex_f, weight_kg=L["weight_kg"], height_cm=L["height_cm"],
                         bmi=L["weight_kg"] / (L["height_cm"] / 100) ** 2, **f))
        audit.append(dict(athlete=name, session_type=a["session_type"], cpet_file=L["file"], cpet_test_date=L["test_date"],
                          wearable_first=_iso(t0), wearable_last=_iso(t1), sessions_used=n_sess,
                          days_between_cpet_and_wearable=round(gap, 1), hours_used=round(len(w) * cfg["windowing"]["step_s"] / 3600, 2),
                          vo2max_results_sheet=round(L["vo2max_results_sheet"], 1), vo2max_rolling_30s=round(L["vo2max_rolling_30s"], 1),
                          rer_peak=round(L["rer_peak"], 2),
                          flags="; ".join(x for x in [
                              "RER<1.10 (maybe not maximal)" if np.isfinite(L["rer_peak"]) and L["rer_peak"] < 1.10 else "",
                              f"wearable {gap:.0f} d away from CPET date" if gap > 14 else "",
                              "VO2max < 30 (check test)" if L["vo2max"] < 30 else "",
                              "CPET shorter than 12 min" if L["test_duration_s"] < 720 else ""] if x)))
    table = pd.DataFrame(rows)
    aud = pd.DataFrame(audit)
    thr = cfg["cpet"].get("exclude_if_rer_below")
    if thr:
        bad = set(aud.loc[aud["rer_peak"] < thr, "athlete"])
        table = table[~table["athlete"].isin(bad)].reset_index(drop=True)
        log.warning("Excluded for RER < %s: %s", thr, sorted(bad))
    return table, wins, aud
