#!/usr/bin/env python
"""Predict VO2max for a NEW athlete from a folder of HR + accelerometer-RMS files.

Examples
  python predict_cli.py "C:/data/new_athlete" --name "Jane Doe" --age 21 --sex F --weight 58 --height 165
  python predict_cli.py ./new_athlete_folder --name test1

Accepted input (auto-detected, in this order):
  1. the vendor export used in wearable/<athlete>/ : zips/CSVs named *Accelerometer-RMS* and *Corrected-HR-Training*
     with columns  session_id,timestamp,value
  2. generic CSVs (optionally zipped): any file whose name contains 'hr'/'heart' (HR, bpm) or 'rms'/'acc' (accelerometer RMS)
     with a time column (timestamp/time/datetime, ISO text or epoch seconds/ms) and a value column (value/hr/rms/bpm).
     An optional session_id column separates sessions; otherwise each file pair is one session.
Everything is written to output/<name>/.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.calibration import design1_from_params, design2_from_params  # noqa: E402
from src.classes import assign_by_bounds  # noqa: E402
from src.config import ConfigError, load_config, models_dir, out_dir, setup_logging  # noqa: E402
from src.features import process_athlete  # noqa: E402
from src.io_wearable import AthleteRaw, load_athlete  # noqa: E402
from src.models import AnthroModel  # noqa: E402
from src.plots import class_distribution, example_timeseries  # noqa: E402

log = logging.getLogger("predict")


def _to_epoch(col: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(col):
        v = col.to_numpy(float)
        return v / 1000.0 if np.nanmedian(v) > 1e11 else v
    ts = pd.to_datetime(col, utc=True, errors="coerce")
    return ((ts - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)).to_numpy()


def _read_generic(folder: Path) -> AthleteRaw:
    hr_frames, acc_frames = [], []
    for p in sorted(folder.rglob("*")):
        blobs = []
        if p.suffix.lower() == ".csv":
            blobs.append((p.stem, p.read_bytes()))
        elif p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                blobs += [(Path(m).stem, z.read(m)) for m in z.namelist() if m.lower().endswith(".csv")]
        for stem, b in blobs:
            low = stem.lower()
            kind = "acc" if any(k in low for k in ("rms", "acc")) else "hr" if any(k in low for k in ("hr", "heart", "bpm")) else None
            if kind is None:
                continue
            df = pd.read_csv(io.BytesIO(b))
            tcol = next((c for c in df.columns if c.lower() in ("timestamp", "time", "datetime", "t", "date")), None)
            vcol = next((c for c in df.columns if c.lower() in ("value", "hr", "rms", "bpm", "heart_rate")), None)
            if tcol is None or vcol is None:
                raise ConfigError(f"{p.name}: need a time column (timestamp/time/datetime) and a value column (value/hr/rms/bpm); found {list(df.columns)}.")
            sid = df["session_id"].astype(str) if "session_id" in df.columns else pd.Series(stem.lower().replace("hr", "").replace("rms", "").strip("_- ") or "S1", index=df.index)
            d = pd.DataFrame({"session_id": sid, "t": _to_epoch(df[tcol]), "value": pd.to_numeric(df[vcol], errors="coerce")}).dropna(subset=["t"])
            (acc_frames if kind == "acc" else hr_frames).append(d)
    if not hr_frames or not acc_frames:
        raise ConfigError(f"No usable HR and RMS files found in {folder}. Expected vendor export names (*Accelerometer-RMS*, *Corrected-HR-Training*) "
                          f"or CSV files with 'hr' and 'rms' in the file name.")
    cat = lambda fr: pd.concat(fr, ignore_index=True).drop_duplicates(["session_id", "t"]).sort_values(["session_id", "t"]).reset_index(drop=True)  # noqa: E731
    empty = pd.DataFrame(columns=["session_id", "t", "value"])
    return AthleteRaw(name=folder.name, folder=folder, accel=cat(acc_frames), hr=cat(hr_frames), hr_quality=empty, readiness=empty,
                      sessions=pd.DataFrame(), source_folders=[folder])


def load_new_athlete(folder: Path, cfg: dict) -> AthleteRaw:
    raw = load_athlete(folder, cfg)
    if len(raw.accel) and len(raw.hr):
        log.info("Detected vendor export format.")
        return raw
    log.info("Vendor export not found; trying generic CSV format.")
    return _read_generic(folder)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder with the new athlete's HR + RMS files")
    ap.add_argument("--name", default=None, help="athlete name (output goes to output/<name>/); default: folder name")
    ap.add_argument("--age", type=float)
    ap.add_argument("--sex", choices=["M", "F", "m", "f"])
    ap.add_argument("--weight", type=float, help="body mass, kg")
    ap.add_argument("--height", type=float, help="height, cm")
    ap.add_argument("--config", default=None)
    ap.add_argument("--models-dir", default=None, help="folder holding wearable_model.json (default: config paths.models_dir)")
    ap.add_argument("--output-dir", default=None, help="override paths.output_dir")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.output_dir:
        cfg["paths"]["output_dir"] = a.output_dir
    setup_logging(cfg)
    try:
        folder = Path(a.folder)
        if not folder.is_dir():
            raise ConfigError(f"Folder not found: {folder}")
        mdir = Path(a.models_dir) if a.models_dir else models_dir(cfg)
        mf = mdir / "wearable_model.json"
        if not mf.exists():
            raise ConfigError(f"{mf} not found. Run `python scripts/03_calibrate_wearable.py` (after 02_train_lab.py) first.")
        bundle = json.loads(mf.read_text())
        mcfg = bundle["meta"]["config"]
        mcfg["_root"] = cfg["_root"]
        # processing settings must be the ones used in training
        cfg_run = dict(cfg)
        for k in ("windowing", "cleaning", "classes", "model", "athletes"):
            cfg_run[k] = mcfg[k]
        names = cfg_run["classes"]["names"]
        d1, d2 = design1_from_params(bundle["design1"], cfg_run), design2_from_params(bundle["design2"], cfg_run)
        name = a.name or folder.name
        out = out_dir(cfg, name.replace("/", "_"))
        raw = load_new_athlete(folder, cfg_run)
        win, st = process_athlete(raw, cfg_run)
        mh = cfg_run["athletes"]["min_valid_hours"]
        warn = []
        if st["valid_hours"] < mh:
            warn.append(f"Only {st['valid_hours']:.1f} valid hours (< {mh} h required in config). Prediction is unreliable.")
        if len(win) == 0:
            raise ConfigError("No valid 60-s windows after cleaning (check timestamps/units: HR in bpm, RMS in the same unit as the training data).")
        med = float(win["rms"].median())
        if med > 5 * 49 or med < 49 / 5:
            warn.append(f"Median window RMS = {med:.0f}, far from the training athletes' ~49 (a.u.): different sensor/units? Class thresholds may not apply.")
        w = a.weight
        p1, p2 = d1.predict(win, w), d2.predict(win)
        rows = [dict(method="Design 1 (lab equations + calibration), class mean", prediction=p1[f"class_mean_p{d1.cfg['model']['calibration_params']}"]),
                dict(method="Design 1, time-weighted", prediction=p1[f"time_weighted_p{d1.cfg['model']['calibration_params']}"]),
                dict(method="Design 2 (direct per-class RMS/HR), class mean", prediction=p2["class_mean"]),
                dict(method="Design 2, time-weighted", prediction=p2["time_weighted"]),
                dict(method="Mean of training labels (no information)", prediction=bundle["mean_baseline"])]
        if None not in (a.age, a.sex, a.weight, a.height):
            am = bundle["anthro"]
            m = AnthroModel(am["features"], am["alpha"])
            m.mu, m.sd, m.coef, m.intercept = np.array(am["mu"]), np.array(am["sd"]), np.array(am["coef"]), am["intercept"]
            x = pd.DataFrame([dict(age=a.age, sex=1.0 if a.sex.upper() == "M" else 0.0, weight_kg=a.weight, height_cm=a.height)])
            rows.append(dict(method="Anthropometrics only (ridge)", prediction=float(m.predict(x)[0])))
        else:
            warn.append("Anthropometric baseline skipped (give --age --sex --weight --height).")
        pred = pd.DataFrame(rows)
        pred["unit"] = cfg_run["labels"]["vo2max_unit"].replace("_", "/")
        pred["model_version"] = bundle["meta"]["version"]
        pred.to_csv(out / "predictions.csv", index=False)
        # window table
        cls = assign_by_bounds(win["rms"].to_numpy(), d1.thr)
        wt = win.copy()
        wt["class"] = [names[k] for k in cls]
        wt["t_start_utc"] = pd.to_datetime(wt["t_start"], unit="s", utc=True)
        wt["pred_design1"] = d1.window_predict(win, w, "class_mean", d1.cfg["model"]["calibration_params"])
        wt["pred_design2"] = d2.window_predict(win)
        wt.to_csv(out / "window_table.csv", index=False)
        cs = wt.groupby("class").agg(n_windows=("hr", "size"), mean_hr=("hr", "mean"), mean_rms=("rms", "mean"), mean_pulse=("pulse", "mean"),
                                    mean_pred_design1=("pred_design1", "mean"), mean_pred_design2=("pred_design2", "mean")).reindex(names)
        cs["share_of_time"] = cs["n_windows"] / cs["n_windows"].sum()
        cs.to_csv(out / "class_summary.csv")
        ath = SimpleNamespace(windows=win, person=name)
        example_timeseries(ath, d1.thr, names, out / "timeseries_classes.png")
        class_distribution([ath], d1.thr, names, out / "class_distribution.png")
        (out / "report.md").write_text(_report(name, bundle, st, pred, cs, warn, d1.thr, names), encoding="utf-8")
        print(pred[["method", "prediction", "unit"]].round(1).to_string(index=False))
        for w_ in warn:
            print("WARNING:", w_)
        print(f"\nAll files written to {out}")
        return 0
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


def _report(name, bundle, st, pred, cs, warn, thr, names) -> str:
    v = bundle["meta"]
    L = [f"# VO2max prediction - {name}", "", f"Model version `{v['version']}` (trained {v['trained']}, {v['n_athletes']} athletes, {v['n_lab_tests']} lab tests).", "",
         "> **Read this first.** In leave-one-athlete-out validation on the 10 training athletes, no wearable-based model was more accurate than "
         "simply predicting the training mean (see output/results.md). Treat these numbers as exploratory, not as a measurement.", ""]
    if warn:
        L += ["## Warnings", ""] + [f"- {w}" for w in warn] + [""]
    L += ["## Data", "", f"- Sessions used: {st.get('sessions_used', 0)}; valid hours: {st['valid_hours']:.1f}; valid 60-s windows: {st['n_windows']}",
          f"- HR range {st['hr_min']:.0f}-{st['hr_max']:.0f} bpm; RMS median {st['rms_p50']:.0f}, p95 {st['rms_p95']:.0f} (a.u.)",
          f"- RMS class thresholds: {', '.join(f'{t:.1f}' for t in thr)} -> {', '.join(names)}", "",
          "## Predictions", "", pred.round(1).to_markdown(index=False), "", "## Class summary", "", cs.round(3).to_markdown(), ""]
    return "\n".join(L)


if __name__ == "__main__":
    raise SystemExit(main())
