"""Builds the athlete table: label (VO2max from CPET) + features (from wearable HR/RMS) for every athlete.

The shared 'Amal-HS' folder is split between athletes using ONLY the CPET test clock times.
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


def build_dataset(cfg: dict):
    """Returns (table, windows_by_athlete, audit)."""
    wear = cfg["_data_dir"] / cfg["paths"]["wearable"]
    cpet = cfg["_data_dir"] / cfg["paths"]["cpet"]
    for p in (wear, cpet):
        if not p.exists():
            raise ConfigError(f"Folder not found: {p}. Put the dataset there or set paths.data_dir / --data-dir.")
    folder_cache: dict = {}
    rows, wins, audit = [], {}, []
    # CPET first (needed for the split of shared folders)
    lab = {a["name"]: read_cpet(find_cpet_file(cpet, a["cpet_file"]), cfg) for a in cfg["athletes"]}
    # sanity: shared-folder windows must not overlap
    shared = {}
    for a in cfg["athletes"]:
        if a.get("shared_folder"):
            L = lab[a["name"]]
            lo = L["test_start_epoch"] - cfg["shared_session"]["pre_s"]
            hi = L["test_start_epoch"] + L["test_duration_s"] + cfg["shared_session"]["post_s"]
            shared.setdefault(a["wearable_folder"], []).append((a["name"], lo, hi))
    for fol, items in shared.items():
        items.sort(key=lambda x: x[1])
        for (n1, _, h1), (n2, l2, _) in zip(items, items[1:]):
            if l2 < h1:
                raise ConfigError(f"CPET test windows of {n1} and {n2} overlap in shared folder {fol}; "
                                  f"reduce shared_session.pre_s/post_s.")
    for a in cfg["athletes"]:
        name, fol = a["name"], cfg["_data_dir"] / cfg["paths"]["wearable"] / a["wearable_folder"]
        if not fol.exists():
            raise ConfigError(f"Wearable folder missing for {name}: {fol}")
        if fol not in folder_cache:
            folder_cache[fol] = load_folder(fol)
        hr, rms = folder_cache[fol]
        L = lab[name]
        if a.get("shared_folder"):
            lo = L["test_start_epoch"] - cfg["shared_session"]["pre_s"]
            hi = L["test_start_epoch"] + L["test_duration_s"] + cfg["shared_session"]["post_s"]
            w = build_windows(hr, rms, cfg, lo, hi)
        else:
            w = build_windows(hr, rms, cfg)
        if len(w) < 20:
            raise ConfigError(f"{name}: only {len(w)} valid windows - check the wearable files / split times.")
        wins[name] = w
        f = athlete_features(w, cfg)
        t0, t1 = float(hr["t"].min()), float(hr["t"].max())
        ts = L["test_start_epoch"]
        gap_days = 0.0 if t0 <= ts <= t1 else min(abs(ts - t0), abs(ts - t1)) / 86400
        if a.get("shared_folder"):
            gap_days = 0.0
        rows.append(dict(athlete=name, session_type=a["session_type"], vo2max=L["vo2max"],
                         vo2max_results_sheet=L["vo2max_results_sheet"], vo2max_rolling_30s=L["vo2max_rolling_30s"],
                         age=L["age"], weight_kg=L["weight_kg"], height_cm=L["height_cm"], **f))
        audit.append(dict(athlete=name, session_type=a["session_type"], wearable_folder=a["wearable_folder"],
                          cpet_file=L["file"], cpet_test_date=L["test_date"],
                          wearable_first=_iso(t0), wearable_last=_iso(t1),
                          days_between_cpet_and_wearable=round(gap_days, 1),
                          windows_used=len(w), hours_used=round(len(w) * cfg["windowing"]["step_s"] / 3600, 2),
                          vo2max_results_sheet=round(L["vo2max_results_sheet"], 1),
                          vo2max_rolling_30s=round(L["vo2max_rolling_30s"], 1), rer_peak=round(L["rer_peak"], 2),
                          cpet_maximal_effort=L["maximal_effort_flag"],
                          flags="; ".join(x for x in [
                              "RER<1.10 (maybe not maximal)" if np.isfinite(L["rer_peak"]) and L["rer_peak"] < 1.10 else "",
                              f"wearable {gap_days:.0f} d away from CPET" if gap_days > 14 else "",
                              "VO2max < 30 (check test)" if L["vo2max"] < 30 else ""] if x)))
    table = pd.DataFrame(rows)
    thr = cfg["cpet"].get("exclude_if_rer_below")
    aud = pd.DataFrame(audit)
    if thr:
        bad = set(aud.loc[aud["rer_peak"] < thr, "athlete"])
        table = table[~table["athlete"].isin(bad)].reset_index(drop=True)
        log.warning("Excluded for RER < %s: %s", thr, sorted(bad))
    return table, wins, aud
