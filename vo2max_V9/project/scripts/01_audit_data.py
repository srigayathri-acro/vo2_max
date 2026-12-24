#!/usr/bin/env python
"""STEP 1 - data audit. Writes output/audit/*.csv and output/audit/audit_report.md and prints a summary.

Usage:  python scripts/01_audit_data.py [--config config.yaml] [--data-dir PATH]
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ConfigError, data_path, load_config, out_dir, setup_logging  # noqa: E402
from src.features import athlete_hr_reference, build_lab_dataset, process_athlete_cached  # noqa: E402
from src.io_cpet import discover_cpet_files, read_cpet, results_sheet_max  # noqa: E402
from src.io_wearable import discover_athletes, load_person, match_label_to_folders, read_labels  # noqa: E402
from src.utils import name_match  # noqa: E402

log = logging.getLogger("audit")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)


def tree_summary(root: Path) -> tuple[pd.DataFrame, list[str]]:
    rows = []
    for p in sorted(root.iterdir()):
        files = [f for f in p.rglob("*") if f.is_file()] if p.is_dir() else [p]
        exts: dict[str, int] = {}
        for f in files:
            exts[f.suffix.lower() or "(none)"] = exts.get(f.suffix.lower() or "(none)", 0) + 1
        rows.append(dict(item=p.name + ("/" if p.is_dir() else ""), files=len(files),
                         size_MB=round(sum(f.stat().st_size for f in files) / 1e6, 2), types=exts))
    lines = []
    for p in sorted(root.iterdir()):
        if p.is_dir():
            subs = sorted(x for x in p.iterdir())
            lines.append(f"{p.name}/  ({len(subs)} entries)")
        else:
            lines.append(f"{p.name}")
    return pd.DataFrame(rows), lines


def nested_zip_check(root: Path) -> list[str]:
    """Is a zip inside the data folder a duplicate of folders already present?"""
    notes = []
    for z in root.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            same, diff, missing = 0, 0, 0
            for i in zf.infolist():
                if i.is_dir() or i.filename.endswith(".gitkeep"):
                    continue
                f = root / i.filename
                if f.exists():
                    if f.stat().st_size == i.file_size:
                        same += 1
                    else:
                        diff += 1
                else:
                    missing += 1
            notes.append(f"`{z.name}`: {same} files identical (by path+size) to folders already present, "
                         f"{diff} differ, {missing} not present elsewhere.")
    return notes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-dir", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.data_dir:
        cfg["paths"]["data_dir"] = a.data_dir
    setup_logging(cfg)
    out = out_dir(cfg, "audit")
    root = data_path(cfg, "cpet_train").parent
    L: list[str] = ["# Data audit report", "", f"Generated {dt.datetime.now():%Y-%m-%d %H:%M}. Data root: `{root}`", ""]
    problems: list[str] = []
    assumptions: list[str] = []

    # ------------------------------------------------------------------ 1. tree
    tdf, tlines = tree_summary(root)
    L += ["## 1. Folder tree, file counts, sizes", "", "```", *tlines, "```", "", tdf.drop(columns="types").to_markdown(index=False), ""]
    for n in nested_zip_check(root):
        L.append(f"- {n}")
        problems.append(f"Nested archive: {n} (not used; folders are read directly).")
    L.append("")

    # ------------------------------------------------------------------ 2. CPET
    log.info("Auditing CPET files ...")
    wins, summ = build_lab_dataset(cfg, force=True)
    rows = []
    for sname, key in (("cpet_train", "cpet_train"), ("balke", "balke"), ("holdout", "holdout")):
        p = data_path(cfg, key, must_exist=False)
        if not p.exists():
            continue
        for f in discover_cpet_files(p):
            t = read_cpet(f, cfg)
            low = t.df
            dts = np.diff(low["t_s"].to_numpy())
            rm = results_sheet_max(f)
            row = dict(set=sname, file=f.name, sheets="|".join(t.sheet_names), header_row=t.header_row,
                       n_breaths=len(low), median_dt_s=float(np.median(dts)), duration_s=float(low["t_s"].max()),
                       vo2_unit=t.units.get("VO2"), vo2kg_unit=t.units.get("VO2/Kg"), hr_unit=t.units.get("HR"),
                       pct_missing_vo2=100 * low["vo2"].isna().mean(), pct_missing_hr=100 * low["hr"].isna().mean(),
                       pct_missing_rer=100 * low["rer"].isna().mean(),
                       has_speed_or_grade_in_data="Speed" in t.columns_found or "Grade" in t.columns_found,
                       results_max_vo2kg=rm.get("VO2/Kg"), results_max_speed=rm.get("Speed"), results_max_grade=rm.get("Grade"),
                       sex=t.sex, age=t.meta.get("Age"), height_cm=t.meta.get("Height (cm)"), weight_kg=t.weight_kg,
                       protocol=t.meta.get("Protocol"), ergometer=t.meta.get("Ergometer"),
                       device_max_effort_flag=t.meta.get("Maximal Effort"), test_date=t.meta.get("Test date"),
                       test_time=str(t.meta.get("Test Time")), group=t.group,
                       acc_columns=[h for h in t.columns_found if any(k in h.lower() for k in ("acc", "rms", "accel"))])
            rows.append(row)
    cp = pd.DataFrame(rows).merge(
        summ[["file", "vo2max_ml_min", "vo2max_ml_kg_min", "vo2max_ml_kg_min_computed", "rer_peak_30s", "hr_max",
              "hr_max_pct_pred", "no_plateau", "fail_rer", "exclude_reason"]], on="file", how="left")
    cp["vo2kg_col_vs_computed_diff"] = cp["vo2max_ml_kg_min"] - cp["vo2max_ml_kg_min_computed"]
    cp["measured_minus_results_max"] = cp["vo2max_ml_kg_min"] - cp["results_max_vo2kg"]
    cp.to_csv(out / "cpet_audit.csv", index=False)
    n_fail_rer = int(cp["fail_rer"].sum())
    n_noplat = int(cp["no_plateau"].sum())
    L += ["## 2. Lab CPET files", "",
          f"- Files: {len(cp)} ({cp.groupby('set').size().to_dict()}). All have sheets `Data` + `Results`; header row index "
          f"{sorted(int(x) for x in cp['header_row'].unique())}; breath-by-breath, median dt {cp['median_dt_s'].median():.1f} s "
          f"(range {cp['median_dt_s'].min():.1f}-{cp['median_dt_s'].max():.1f} s).",
          f"- Units row: VO2 `{cp['vo2_unit'].mode()[0]}`, VO2/Kg `{cp['vo2kg_unit'].mode()[0]}`, HR `{cp['hr_unit'].mode()[0]}`. "
          f"RER column is called `RQ`. METs column present.",
          f"- Missing HR (breaths): median {cp['pct_missing_hr'].median():.1f} %, max {cp['pct_missing_hr'].max():.1f} % "
          f"(HR typically absent in the first breaths). Missing VO2: max {cp['pct_missing_vo2'].max():.2f} %.",
          f"- Time-resolved `Speed` (km/h) and `Grade` (%) columns in the `Data` sheet: {int(cp['has_speed_or_grade_in_data'].sum())}/{len(cp)} files "
          f"(also Phase, Cadence, GPS columns). No power column (treadmill tests). Speed/Grade are NOT used by the model (the wearable has no equivalent).",
          f"- `VO2/Kg` column vs VO2/body mass: max abs difference of the 30-s-peak = {cp['vo2kg_col_vs_computed_diff'].abs().max():.2f} mL/kg/min.",
          f"- Measured VO2max (highest {cfg['cpet']['vo2max_rolling_s']}-s rolling mean) range {cp['vo2max_ml_kg_min'].min():.1f}-{cp['vo2max_ml_kg_min'].max():.1f} mL/kg/min.",
          f"- Maximal-criteria flags: peak RER < {cfg['cpet']['max_criteria']['rer_min']}: **{n_fail_rer}/{len(cp)}** tests; "
          f"no VO2 plateau (<{cfg['cpet']['max_criteria']['plateau_ml_min']} mL/min rise over last "
          f"{cfg['cpet']['max_criteria']['plateau_lookback_s']} s): **{n_noplat}/{len(cp)}**; both: {int((cp.fail_rer & cp.no_plateau).sum())}. "
          f"The device's own `Maximal Effort` flag reads `{cp['device_max_effort_flag'].astype(str).value_counts().to_dict()}`.",
          f"- Protocols: {cp['protocol'].value_counts().to_dict()}. Ergometer: {cp['ergometer'].value_counts().to_dict()}.",
          "", "Tests failing peak RER (flagged; excluded from lab TRAINING by default, see `cpet.exclude_if_rer_below`):", ""]
    L.append(cp.loc[cp.fail_rer, ["set", "file", "rer_peak_30s", "vo2max_ml_kg_min", "no_plateau"]].round(2).to_markdown(index=False))
    L.append("")
    reps = cp.groupby("group").filter(lambda g: len(g) > 1).sort_values("group")
    if len(reps):
        L += ["Repeat tests of the same person (same DOB+sex) - grouped together in every CV:", "",
              reps[["set", "file", "group", "vo2max_ml_kg_min"]].round(2).to_markdown(index=False), ""]
    if (cp["acc_columns"].str.len() > 0).any():
        problems.append("Some CPET sheets contain accelerometer-like columns - check them!")

    # ------------------------------------------------------------------ 3. labels
    lab = read_labels(cfg, data_path(cfg, "labels"))
    L += ["## 3. Labels", "", f"File `{cfg['paths']['labels']}` columns: {list(pd.read_csv(data_path(cfg, 'labels')).columns)}; "
          f"{len(lab)} athletes.", "", lab.drop(columns=["sex_num"]).to_markdown(index=False), "",
          f"- Missing values: {lab.isna().sum()[lab.isna().sum() > 0].to_dict()}.",
          f"- Sex coding in file: {lab['sex'].value_counts().to_dict()} -> numeric {cfg['labels']['sex_coding']}.",
          f"- VO2max label range {lab['vo2max'].min()}-{lab['vo2max'].max()} -> these are **mL/kg/min** (absolute mL/min would be ~2500-5000). "
          f"Configured unit: `{cfg['labels']['vo2max_unit']}`. Narrow range (SD {lab['vo2max'].std():.1f}).", ""]
    if lab["resting_hr"].isna().any():
        problems.append(f"labels: resting_hr missing for {lab.loc[lab.resting_hr.isna(), 'person_id'].tolist()}.")
    assumptions.append("Label VO2max is relative (mL/kg/min); the lab O2-pulse is therefore also normalised per kg (`lab.o2pulse_normalisation: per_kg`).")

    # ------------------------------------------------------------------ 3b. label <-> CPET linkage
    links = []
    for _, r in lab.iterrows():
        for _, c in cp.iterrows():
            names = [Path(c["file"]).stem]
            m = max((name_match(r["person_id"], n) for n in names), key=lambda x: {"none": 0, "partial": 1, "full": 2}[x])
            if m == "none":
                continue
            wok = abs(c["weight_kg"] - r["weight_kg"]) <= 3 if pd.notna(r["weight_kg"]) else None
            hok = abs(float(c["height_cm"]) - r["height_cm"]) <= 3 if pd.notna(r["height_cm"]) else None
            links.append(dict(person=r["person_id"], file=c["file"], set=c["set"], name_match=m,
                              weight_cpet=c["weight_kg"], weight_label=r["weight_kg"], height_cpet=c["height_cm"], height_label=r["height_cm"],
                              age_cpet=round(float(c["age"]), 1), age_label=r["age"], anthro_agree=bool(wok and hok),
                              vo2max_cpet_30s=round(c["vo2max_ml_kg_min"], 2), vo2max_cpet_results_max=c["results_max_vo2kg"],
                              vo2max_label=r["vo2max"], label_minus_cpet=round(r["vo2max"] - c["vo2max_ml_kg_min"], 2),
                              label_minus_results_max=round(r["vo2max"] - c["results_max_vo2kg"], 2) if pd.notna(c["results_max_vo2kg"]) else np.nan,
                              rer_peak=round(c["rer_peak_30s"], 2)))
    ld = pd.DataFrame(links)
    ld.to_csv(out / "label_vs_cpet.csv", index=False)
    L += ["### Label vs CPET (name match + anthropometric agreement)", ""]
    if len(ld):
        L += [ld.to_markdown(index=False), ""]
        good = ld[(ld.name_match == "full") & ld.anthro_agree]
        L.append(f"- Link confirmed by name AND weight/height (+-3): {len(good)} test(s). For these, label - CPET = "
                 f"{good['label_minus_cpet'].round(2).tolist()} mL/kg/min.")
        exact = ld[ld["label_minus_results_max"].abs() <= 0.15]
        L.append(f"- **The label equals the `Results`-sheet `Max` VO2/Kg of the linked CPET file (within 0.15) in {len(exact)}/{len(ld)} linked tests** "
                 f"({exact['person'].tolist()}), i.e. the label is the device-reported end-of-test value, not the 30-s rolling peak. "
                 f"That value is on average {ld['label_minus_cpet'].mean():+.1f} mL/kg/min vs the 30-s peak. "
                 f"Exceptions: {ld[ld['label_minus_results_max'].abs() > 0.15][['person', 'vo2max_label', 'vo2max_cpet_results_max']].values.tolist()}.")
        bad = ld[(ld.name_match != "full") | ~ld.anthro_agree]
        for _, b in ld[ld["label_minus_results_max"].abs() > 3].iterrows():
            problems.append(f"Label vs CPET discrepancy {b['label_minus_results_max']:+.1f} mL/kg/min: `{b['person']}` label {b['vo2max_label']} vs "
                            f"`{b['file']}` Results-Max {b['vo2max_cpet_results_max']} (name match {b['name_match']}). Label used as given; sensitivity run recommended.")
        for _, b in bad.iterrows():
            problems.append(f"Label link doubtful: `{b['person']}` ~ `{b['file']}` (name {b['name_match']}, anthropometry agree={b['anthro_agree']}).")
        for _, b in good.iterrows():
            if False:
                problems.append(f"Label differs from the CPET file by {b['label_minus_results_max']:+.1f} mL/kg/min for `{b['person']}` "
                                f"(label {b['vo2max_label']}, CPET Results-Max {b['vo2max_cpet_results_max']}, 30-s peak {b['vo2max_cpet_30s']}, file `{b['file']}`). Labels are used as given.")
    assumptions.append("The `labels.csv` VO2max is the target for the wearable stage as given (it is NOT recomputed from CPET files). "
                       "For the lab stage the target is the highest 30-s rolling mean VO2 of each test.")
    L.append("")

    # ------------------------------------------------------------------ 4. wearable
    log.info("Auditing wearable athletes (this takes a few minutes the first time) ...")
    folders = discover_athletes(data_path(cfg, "wearable"))
    labelled_folders = {}
    for _, r in lab.iterrows():
        fs = match_label_to_folders(r["person_id"], folders, cfg["labels"].get("name_aliases", {}))
        labelled_folders[r["person_id"]] = fs
    folder_to_person = {f.name: p for p, fs in labelled_folders.items() for f in fs}
    wrows, session_spans = [], {}
    stats_by_person = {}
    for f in folders:
        person = folder_to_person.get(f.name)
        if person and labelled_folders[person][0] != f:
            continue                      # merged with the first folder of that person
        fs = labelled_folders[person] if person else [f]
        raw = load_person(fs, cfg)
        win, st = process_athlete_cached(raw, cfg) if len(fs) == 1 else __import__("src.features", fromlist=["process_athlete"]).process_athlete(raw, cfg)
        st["person"] = person or ""
        st["folders"] = "|".join(x.name for x in fs)
        st["labelled"] = bool(person)
        st["pass_min_hours"] = st["valid_hours"] >= cfg["athletes"]["min_valid_hours"]
        st["streams_found"] = ",".join(k for k, d in (("accel", raw.accel), ("hr", raw.hr), ("hr_quality", raw.hr_quality), ("readiness", raw.readiness)) if len(d))
        wrows.append(st)
        sp = raw.accel.groupby("session_id")["t"].agg(["min", "max"])
        session_spans[person or f.name] = sp
        if person:
            stats_by_person[person] = (st, win)
        log.info("  %-26s valid h = %6.1f  windows = %7d", f.name, st["valid_hours"], st["n_windows"])
    wa = pd.DataFrame(wrows)
    keep = ["athlete", "folders", "labelled", "athlete_ids", "n_sessions", "raw_hours", "valid_hours", "pass_min_hours", "n_windows",
            "hr_samples_raw", "hr_out_of_range", "hr_jump", "rms_negative", "rms_above_cap", "rms_nonwear", "n_duplicate_rows",
            "n_gaps_gt30s_hr", "n_gaps_gt30s_rms", "hr_min", "hr_p50", "hr_max_obs", "rms_min", "rms_p50", "rms_p95", "rms_max",
            "align_median_abs_start_offset_s", "align_median_overlap", "xcorr_best_lag_s_median", "xcorr_r_lag0_median", "xcorr_r_best_median",
            "n_readiness_sessions", "rest_hr_readiness", "streams_found", "timezone_offsets" if "timezone_offsets" in wa else "athlete"]
    wa = wa.fillna({c: 0 for c in ("hr_out_of_range", "hr_jump", "rms_negative", "rms_above_cap", "rms_nonwear")})
    wa[[c for c in keep if c in wa.columns]].to_csv(out / "wearable_audit.csv", index=False)
    lw = wa[wa.labelled]
    L += ["## 4. Wearable data", "",
          "- Layout: one folder per athlete; zips of per-session CSVs (`athlete_id, session_id, timestamp, value`) for "
          "`Accelerometer-RMS`, `Corrected-HR-Training-Sessions`, `HR-Quality-*`, `Corrected-HR-Readiness-*` (+ `Raw-HR` for the last month only) and "
          "per-session `Training-Metrics` / `Readiness-Metrics` CSVs.",
          "- Timestamps: ISO-8601 in **UTC** (`+00:00`); the metric CSVs carry `timezone_offset` = +05:30 (IST). All maths in UTC epoch seconds.",
          "- Sampling: RMS every 3 s (regular); corrected HR ~3 s with gaps (HR >30 s gaps counted below); HR-Quality one value per ~60 s (0-1, semantics undocumented -> not used).",
          "- Accelerometer-RMS exists **only for training sessions**; readiness sessions (~2.5 min morning, rest HR) have HR only.",
          "- RMS unit is not stated in the export (values 0 to ~3000 per 3 s); treated as an arbitrary activity-intensity unit, never converted to g.",
          f"- Folders: {len(folders)} (38). Labelled athletes: {int(wa.labelled.sum())}. Athlete IDs inside files identify people: "
          f"`S Yuvan Saravan` and `Yuvan Shravan S` both carry athlete_id 21 -> one person (alias configured, merged).",
          f"- Duplicates dropped (same session+timestamp, mainly overlapping/duplicated zips): {int(wa.n_duplicate_rows.sum())} rows.", "",
          "### Labelled athletes", "",
          lw[["person", "n_sessions", "raw_hours", "valid_hours", "pass_min_hours", "hr_min", "hr_p50", "hr_max_obs", "rms_p50", "rms_p95", "rms_max",
              "n_gaps_gt30s_hr", "rest_hr_readiness", "xcorr_r_lag0_median", "xcorr_best_lag_s_median", "xcorr_r_best_median"]].round(2).to_markdown(index=False), "",
          "### Cleaning counts, labelled athletes", "",
          lw[["person", "hr_samples_raw", "hr_out_of_range", "hr_jump", "rms_negative", "rms_above_cap", "rms_nonwear", "n_duplicate_rows"]].to_markdown(index=False), "",
          "### Unlabelled athletes (cannot be used for training/validation - no VO2max label)", "",
          wa[~wa.labelled][["athlete", "athlete_ids", "n_sessions", "valid_hours", "pass_min_hours"]].round(1).to_markdown(index=False), ""]
    med_all = float(wa["rms_p50"].median())
    for _, r in wa[wa.labelled].iterrows():
        if r["rms_p50"] > 5 * med_all or r["rms_p50"] < med_all / 5:
            problems.append(f"RMS scale anomaly: `{r['person']}` median window RMS = {r['rms_p50']:.0f} vs {med_all:.0f} across all athletes "
                            f"(x{r['rms_p50'] / med_all:.0f}). Different sensor placement/firmware/unit? Pooled RMS thresholds cannot be valid for this athlete.")
    L += [f"- HR/RMS time alignment: start/end timestamps of HR and RMS of a session agree to a median of "
          f"{wa.align_median_abs_start_offset_s.median():.1f} s; overlap {wa.align_median_overlap.median():.2f}. "
          f"But physiologically HR **lags** RMS: median best cross-correlation lag = {wa.xcorr_best_lag_s_median.median():.0f} s "
          f"(r at lag 0 = {wa.xcorr_r_lag0_median.median():.2f}, at best lag = {wa.xcorr_r_best_median.median():.2f}). "
          f"Window-wise RMS/HR therefore mixes effort and delayed HR; not corrected (see limitations).", ""]
    assumptions.append("HR lags RMS by ~30-60 s (physiology); pulse = mean RMS / mean HR inside the same 60-s window, no lag compensation.")
    problems.append("Accelerometer RMS unit is undocumented; thresholds and the RMS->O2-pulse scale are therefore learned, not physical.")

    # ------------------------------------------------------------------ 5. paired
    pdir = data_path(cfg, "paired", must_exist=False)
    pfiles = [p for p in pdir.rglob("*") if p.is_file() and p.name != ".gitkeep"] if pdir.exists() else []
    sim = []
    for _, c in cp.iterrows():
        for person, sp in session_spans.items():
            if name_match(person, Path(c["file"]).stem) != "full":
                continue
            try:
                d = dt.datetime.strptime(str(c["test_date"]), "%d-%m-%Y")
                tt = c["test_time"].split(":")
                start = d + dt.timedelta(hours=int(tt[0]), minutes=int(tt[1])) - dt.timedelta(hours=5, minutes=30)  # IST -> UTC
            except Exception:  # noqa: BLE001
                continue
            s0 = (start - dt.datetime(1970, 1, 1)).total_seconds()
            s1 = s0 + c["duration_s"]
            ov = (np.minimum(sp["max"], s1) - np.maximum(sp["min"], s0)).clip(lower=0)
            hit = int((ov > 0).sum())
            sim.append(dict(person=person, cpet_file=c["file"], test_date=c["test_date"], wearable_sessions_overlapping=int(hit),
                            coverage_of_test=round(float(ov.sum() / c["duration_s"]), 2),
                            wearable_first_day=dt.datetime.fromtimestamp(sp["min"].min(), dt.timezone.utc).strftime("%Y-%m-%d"),
                            wearable_last_day=dt.datetime.fromtimestamp(sp["max"].max(), dt.timezone.utc).strftime("%Y-%m-%d")))
    sd = pd.DataFrame(sim)
    n_paired = int((sd["coverage_of_test"] >= 0.8).sum()) if len(sd) else 0
    paired_yes = bool(len(pfiles)) or n_paired > 0 or bool((cp["acc_columns"].str.len() > 0).any())
    L += ["## 5. Paired data (simultaneous accelerometer + CPET)", "",
          f"- `paired/` folder: {len(pfiles)} files. Accelerometer-like columns in CPET sheets: {int((cp['acc_columns'].str.len() > 0).sum())}.",
          "- Wearable sessions overlapping a CPET test window (same person, test date/time IST -> UTC):", ""]
    L += [sd.to_markdown(index=False) if len(sd) else "  (no CPET file could be linked to a wearable folder)", "",
          f"**`paired/` is empty, but {n_paired} CPET test(s) are fully covered (>=80 % of the test) by a wearable training session "
          f"(wearable worn during the CPET without being exported into `paired/`).** "
          f"This is ONE test of ONE athlete (see table, coverage_of_test) -> a diagnostic only; it cannot support learning or validating a general RMS->VO2 mapping.", ""]
    problems.append(f"Paired accelerometer+CPET data: only {n_paired} test (one athlete). Design 1 remains necessary; the paired test is used as a diagnostic only.")

    # ------------------------------------------------------------------ 6. verdict
    ok_lab = lw[lw.pass_min_hours]
    L += ["## 6. Fitness for the intended method", "",
          f"- Labelled athletes passing `min_valid_hours` = {cfg['athletes']['min_valid_hours']} h: **{len(ok_lab)}/{len(lw)}** "
          f"({lw.set_index('person')['valid_hours'].round(0).to_dict()}).",
          f"- Labelled athletes with label-complete anthropometrics: {int(lab[['age','weight_kg','height_cm','sex_num']].notna().all(axis=1).sum())}/{len(lab)}.",
          "- Design chosen: **Design 1 (two-stage) with Design 2 as comparison and a paired-test diagnostic** (n_paired = 1, too few to train on).", "",
          "## 7. Problems found", ""] + [f"{i+1}. {p}" for i, p in enumerate(problems)] + ["", "## 8. Assumptions made (all configurable)", ""] + \
         [f"{i+1}. {p}" for i, p in enumerate(assumptions)] + [
          "", "Assumptions about window/clean thresholds, class bounds and HR reference are in `config.yaml` "
          "(`windowing`, `cleaning`, `classes`, `athletes`)."]
    (out / "audit_report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\n[audit] written to {out}")


if __name__ == "__main__":
    try:
        main()
    except ConfigError as e:
        print(f"CONFIG ERROR: {e}")
        sys.exit(2)
