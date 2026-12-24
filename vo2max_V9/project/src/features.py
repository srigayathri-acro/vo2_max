"""Turns raw athlete streams / lab tests into window tables and class-level pulse features."""
from __future__ import annotations

import hashlib
import json
import logging
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .cleaning import clean_hr, clean_rms, to_grid
from .config import out_dir
from .io_cpet import CpetTest, lab_rest_hr, measured_vo2max, to_1s_grid, vo2_kg_series
from .io_wearable import AthleteRaw
from .windowing import lab_windows, wearable_windows, window_means

log = logging.getLogger(__name__)


# ============================================================================ wearable
def _lag_corr(a: np.ndarray, b: np.ndarray, max_lag: int) -> tuple[int, float, float]:
    """Best lag (in samples; positive = HR lags RMS), its r, and r at lag 0."""
    best, best_r, r0 = 0, -2.0, np.nan
    for lag in range(-max_lag, max_lag + 1):
        x, y = (a[lag:], b[: len(b) - lag]) if lag >= 0 else (a[: len(a) + lag], b[-lag:])
        ok = ~np.isnan(x) & ~np.isnan(y)
        if ok.sum() < 30 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
            continue
        r = float(np.corrcoef(x[ok], y[ok])[0, 1])
        if lag == 0:
            r0 = r
        if r > best_r:
            best, best_r = lag, r
    return best, best_r, r0


def process_athlete(raw: AthleteRaw, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Clean, align and window all sessions of one athlete.

    Returns (window table, stats). Window table columns: session_id, t_start, hr, rms, valid_frac, pulse.
    """
    w, c = cfg["windowing"], cfg["cleaning"]
    st: Counter = Counter()
    frames, all_hr = [], []
    lags, offsets, overlaps = [], [], []
    acc_g = dict(tuple(raw.accel.groupby("session_id")))
    hr_g = dict(tuple(raw.hr.groupby("session_id")))
    hq_g = dict(tuple(raw.hr_quality.groupby("session_id"))) if (c["use_hr_quality"] and len(raw.hr_quality)) else {}
    sessions = sorted(set(acc_g) & set(hr_g))
    st["sessions_acc_only"] = len(set(acc_g) - set(hr_g))
    st["sessions_hr_only"] = len(set(hr_g) - set(acc_g))
    raw_secs = 0.0
    gaps_hr = gaps_rms = 0
    for sid in sessions:
        a, h = acc_g[sid], hr_g[sid]
        ta, va = a["t"].to_numpy(), a["value"].to_numpy(float)
        th, vh = h["t"].to_numpy(), h["value"].to_numpy(float)
        st["hr_samples_raw"] += len(th)
        st["rms_samples_raw"] += len(ta)
        vh_c, s1 = clean_hr(th, vh, cfg)
        if sid in hq_g:  # optional quality gating (nearest quality value)
            q = hq_g[sid]
            qi = np.clip(np.searchsorted(q["t"].to_numpy(), th), 0, len(q) - 1)
            bad = q["value"].to_numpy()[qi] < c["hr_quality_min"]
            st["hr_low_quality"] += int((bad & ~np.isnan(vh_c)).sum())
            vh_c[bad] = np.nan
        va_c, s2 = clean_rms(ta, va, th, vh_c, cfg)
        st.update(s1)
        st.update(s2)
        gaps_hr += int((np.diff(th) > 30).sum())
        gaps_rms += int((np.diff(ta) > 30).sum())
        t0 = float(max(ta.min(), th.min()))
        t1 = float(min(ta.max(), th.max()))
        offsets.append((float(th.min() - ta.min()), float(th.max() - ta.max())))
        union = max(ta.max(), th.max()) - min(ta.min(), th.min())
        overlaps.append(max(0.0, t1 - t0) / union if union > 0 else 0.0)
        raw_secs += union
        if t1 - t0 < w["window_s"]:
            st["sessions_too_short_overlap"] += 1
            continue
        n = int(np.floor(t1 - t0)) + 1
        hg, rg = to_grid(th, vh_c, t0, n), to_grid(ta, va_c, t0, n)
        all_hr.append(vh_c[~np.isnan(vh_c)])
        win = wearable_windows(t0, hg, rg, cfg)
        # time-alignment diagnostic: cross-correlation of 10-s window means
        starts, m, _ = window_means({"hr": hg, "rms": rg}, int(w["window_s"]), int(w["step_s"]))
        if len(starts) >= 60:
            lg, rb, r0 = _lag_corr(m["hr"], m["rms"], max(1, int(120 // w["step_s"])))
            lags.append((lg * w["step_s"], rb, r0))
        if len(win):
            win.insert(0, "session_id", sid)
            frames.append(win)
        st["sessions_used"] += 1
    windows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["session_id", "t_start", "hr", "rms", "valid_frac", "pulse"])
    hr_all = np.concatenate(all_hr) if all_hr else np.array([])
    stats = dict(st)
    stats.update(
        athlete=raw.name, athlete_ids=raw.athlete_ids, n_sessions=len(sessions),
        raw_hours=raw_secs / 3600.0, n_windows=len(windows),
        valid_hours=len(windows) * w["step_s"] / 3600.0,
        n_gaps_gt30s_hr=gaps_hr, n_gaps_gt30s_rms=gaps_rms, n_duplicate_rows=raw.n_duplicate_rows,
        hr_p01=float(np.percentile(hr_all, 1)) if len(hr_all) else np.nan,
        hr_p50=float(np.percentile(hr_all, 50)) if len(hr_all) else np.nan,
        hr_max_obs=float(np.percentile(hr_all, c.get("_p", cfg["athletes"]["hr_max_percentile"]))) if len(hr_all) else np.nan,
        hr_min=float(hr_all.min()) if len(hr_all) else np.nan, hr_max=float(hr_all.max()) if len(hr_all) else np.nan,
        rms_p50=float(windows["rms"].median()) if len(windows) else np.nan,
        rms_p95=float(windows["rms"].quantile(0.95)) if len(windows) else np.nan,
        rms_max=float(windows["rms"].max()) if len(windows) else np.nan,
        rms_min=float(windows["rms"].min()) if len(windows) else np.nan,
        align_median_abs_start_offset_s=float(np.median(np.abs([o[0] for o in offsets]))) if offsets else np.nan,
        align_median_abs_end_offset_s=float(np.median(np.abs([o[1] for o in offsets]))) if offsets else np.nan,
        align_median_overlap=float(np.median(overlaps)) if overlaps else np.nan,
        xcorr_best_lag_s_median=float(np.median([l[0] for l in lags])) if lags else np.nan,
        xcorr_r_best_median=float(np.median([l[1] for l in lags])) if lags else np.nan,
        xcorr_r_lag0_median=float(np.nanmedian([l[2] for l in lags])) if lags else np.nan,
        n_readiness_sessions=int(raw.readiness["session_id"].nunique()) if len(raw.readiness) else 0,
        rest_hr_readiness=_rest_hr_readiness(raw, cfg),
    )
    return windows, stats


def _rest_hr_readiness(raw: AthleteRaw, cfg: dict) -> float:
    """Median over morning readiness sessions of the session-mean (valid) HR; NaN if none."""
    if raw.readiness.empty:
        return float("nan")
    c = cfg["cleaning"]
    d = raw.readiness
    d = d[(d["value"] >= c["hr_min"]) & (d["value"] <= c["hr_max"])]
    m = d.groupby("session_id")["value"].mean()
    return float(m.median()) if len(m) else float("nan")


def process_athlete_cached(raw: AthleteRaw, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """process_athlete with an on-disk cache keyed by input file sizes + cleaning/windowing settings."""
    if not cfg["runtime"].get("cache_windows", True):
        return process_athlete(raw, cfg)
    sig = json.dumps([cfg["cleaning"], cfg["windowing"], cfg["athletes"]["streams"], cfg["athletes"]["hr_max_percentile"],
                      sorted((q.parent.name + '/' + q.name, q.stat().st_size) for fo in (raw.source_folders or [raw.folder]) for q in fo.iterdir())], sort_keys=True, default=str)
    key = hashlib.sha1((raw.name + sig).encode()).hexdigest()[:16]
    f = out_dir(cfg, "cache") / f"win_{key}.pkl"
    if f.exists():
        with open(f, "rb") as fh:
            return pickle.load(fh)
    res = process_athlete(raw, cfg)
    with open(f, "wb") as fh:
        pickle.dump(res, fh)
    return res


def athlete_hr_reference(stats: dict, label_row: pd.Series | None, cfg: dict) -> tuple[float, float]:
    """(resting HR, max HR) used for %HR-reserve. Sources follow athletes.* in config; every fallback is logged."""
    a = cfg["athletes"]
    age = float(label_row["age"]) if label_row is not None and pd.notna(label_row.get("age")) else np.nan
    src = a["hr_max_source"]
    if src == "tanaka" and np.isfinite(age):
        hrmax = 208 - 0.7 * age
    elif src == "220_minus_age" and np.isfinite(age):
        hrmax = 220 - age
    else:
        hrmax = stats["hr_max_obs"]
    rs = a["resting_hr_source"]
    rest = np.nan
    if rs == "readiness":
        rest = stats.get("rest_hr_readiness", np.nan)
    if (rs == "label" or not np.isfinite(rest)) and label_row is not None and pd.notna(label_row.get("resting_hr")):
        rest = float(label_row["resting_hr"])
    if not np.isfinite(rest):
        rest = stats["hr_p01"] if a["resting_hr_fallback_percentile"] == 1 else stats["hr_p01"]
    return float(rest), float(hrmax)


# ============================================================================ lab
def process_lab_test(test: CpetTest, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Window table + summary row for one CPET test (windows only up to VO2 peak if lab.use_windows_until == 'peak')."""
    mv = measured_vo2max(test, cfg)
    df = test.df.copy()
    df["vo2_kg_use"] = vo2_kg_series(test, cfg)
    g = to_1s_grid(df, ["vo2", "vo2_kg_use", "hr", "rer"])
    t_lim = mv["t_peak_s"] if cfg["lab"]["use_windows_until"] == "peak" else None
    win = lab_windows(g, test.weight_kg, cfg, t_limit=t_lim)
    rest = lab_rest_hr(g)
    hr_peak = mv["hr_max"]
    summ = dict(test_id=test.test_id, group=test.group, sex=test.sex, age=test.meta.get("Age"),
                weight_kg=test.weight_kg, height_cm=test.meta.get("Height (cm)"),
                protocol=test.meta.get("Protocol"), ergometer=test.meta.get("Ergometer"),
                lab_rest_hr=rest, **mv, n_windows=len(win))
    if len(win):
        win.insert(0, "test_id", test.test_id)
        win.insert(1, "group", test.group)
        win["hrr_frac"] = (win["hr"] - rest) / max(hr_peak - rest, 1.0)
        win["vo2max_kg"] = mv["vo2max_ml_kg_min"]
        win["vo2max_abs"] = mv["vo2max_ml_min"]
    return win, summ


def class_point_table(df: pd.DataFrame, id_col: str, class_col: str, value_cols: list[str], min_windows: int) -> pd.DataFrame:
    """One row per (id, class): mean of value_cols and window count; rows below min_windows are dropped."""
    g = df.groupby([id_col, class_col])
    t = g[value_cols].mean()
    t["n_windows"] = g.size()
    t = t[t["n_windows"] >= min_windows].reset_index()
    return t


def build_lab_dataset(cfg: dict, force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read every lab CPET file (train + Balke + hold-out), window it and summarise it.

    Returns (windows, summary). summary has one row per test with columns incl. `set`
    (cpet_train | balke | holdout), measured VO2max, maximal-criteria flags and `exclude_reason`
    (non-empty => not used for TRAINING; hold-out tests are never excluded from evaluation).
    """
    from .config import data_path
    from .io_cpet import discover_cpet_files, read_cpet
    from .utils import hash_files

    sets = {"cpet_train": "cpet_train", "balke": "balke", "holdout": "holdout"}
    files: list[tuple[str, Path]] = []
    for name, key in sets.items():
        p = data_path(cfg, key, must_exist=(name == "cpet_train"))
        if not p.exists():
            log.warning("Optional lab folder missing: %s (skipped)", p)
            continue
        files += [(name, f) for f in discover_cpet_files(p)]
    sig = json.dumps([cfg["cpet"], cfg["windowing"], cfg["lab"], [(s, f.name, f.stat().st_size) for s, f in files]], sort_keys=True, default=str)
    cache = out_dir(cfg, "cache") / f"lab_{hashlib.sha1(sig.encode()).hexdigest()[:16]}.pkl"
    if cache.exists() and not force and cfg["runtime"].get("cache_windows", True):
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    from .io_cpet import read_cpet
    wins, rows = [], []
    for sname, f in files:
        try:
            t = read_cpet(f, cfg)
            w, s = process_lab_test(t, cfg)
        except Exception as e:  # noqa: BLE001  (reported, never silent)
            log.error("FAILED to process %s: %s", f.name, e)
            rows.append(dict(test_id=f.stem, set=sname, error=str(e), exclude_reason=f"read error: {e}"))
            continue
        s["set"] = sname
        s["file"] = f.name
        reasons = []
        thr = cfg["cpet"].get("exclude_if_rer_below")
        if thr is not None and s["rer_peak_30s"] < thr:
            reasons.append(f"peak RER {s['rer_peak_30s']:.2f} < {thr}")
        if cfg["cpet"].get("exclude_if_no_plateau") and s["no_plateau"]:
            reasons.append("no VO2 plateau")
        if s["n_windows"] < 10:
            reasons.append(f"only {s['n_windows']} windows")
        s["exclude_reason"] = "; ".join(reasons)
        rows.append(s)
        if len(w):
            w["set"] = sname
            wins.append(w)
    windows = pd.concat(wins, ignore_index=True) if wins else pd.DataFrame()
    summary = pd.DataFrame(rows)
    with open(cache, "wb") as fh:
        pickle.dump((windows, summary), fh)
    return windows, summary


# ============================================================================ wearable dataset assembly
from dataclasses import dataclass  # noqa: E402


@dataclass
class AthleteData:
    """Everything needed about one labelled athlete."""
    person: str
    windows: pd.DataFrame            # session_id, t_start, hr, rms, valid_frac, pulse, hrr_frac
    stats: dict
    label: float                     # VO2max (label unit)
    weight_kg: float
    height_cm: float
    age: float
    sex_num: float
    rest_hr: float
    hr_max: float
    valid_hours: float
    folders: list[str]


def build_wearable_dataset(cfg: dict, labels: pd.DataFrame) -> tuple[list[AthleteData], pd.DataFrame]:
    """Load + clean + window every labelled athlete. Returns (athletes passing min hours, exclusion table).

    Nothing is dropped silently: the second return value lists every labelled athlete that was excluded and why.
    """
    from .config import data_path
    from .io_wearable import discover_athletes, load_person, match_label_to_folders

    folders = discover_athletes(data_path(cfg, "wearable"))
    aliases = cfg["labels"].get("name_aliases", {})
    out, excl = [], []
    for _, r in labels.iterrows():
        fs = match_label_to_folders(r["person_id"], folders, aliases)
        if not fs:
            excl.append(dict(person=r["person_id"], reason="no wearable folder matches this label name "
                                                         "(add labels.name_aliases in config.yaml)"))
            continue
        raw = load_person(fs, cfg)
        win, st = process_athlete_cached(raw, cfg)
        if st["valid_hours"] < cfg["athletes"]["min_valid_hours"]:
            excl.append(dict(person=r["person_id"], reason=f"valid hours {st['valid_hours']:.1f} < {cfg['athletes']['min_valid_hours']}"))
            continue
        if not np.isfinite(r["vo2max"]):
            excl.append(dict(person=r["person_id"], reason="label vo2max missing"))
            continue
        rest, hrmax = athlete_hr_reference(st, r, cfg)
        win = win.copy()
        win["hrr_frac"] = ((win["hr"] - rest) / max(hrmax - rest, 1.0)).clip(-0.5, 1.5)
        out.append(AthleteData(person=r["person_id"], windows=win, stats=st, label=float(r["vo2max"]),
                               weight_kg=float(r["weight_kg"]), height_cm=float(r["height_cm"]), age=float(r["age"]),
                               sex_num=float(r["sex_num"]) if pd.notna(r["sex_num"]) else np.nan,
                               rest_hr=rest, hr_max=hrmax, valid_hours=st["valid_hours"], folders=[f.name for f in fs]))
    return out, pd.DataFrame(excl, columns=["person", "reason"])
