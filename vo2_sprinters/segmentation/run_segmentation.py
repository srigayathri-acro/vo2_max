"""Batch segmentation of every athlete in data/wearable -> reliable segments + calibration.

    python segmentation/run_segmentation.py
Outputs (outputs/): athlete_calibration.csv, segmentation_summary.csv, segments/<athlete>_segments.csv
Uses models/rms_to_hr.joblib for the coherence gate if it exists (train it with training/train_rms_hr.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd

import config
from common import calibration, io_wearable
from segmentation import segmenter


def main():
    labels = io_wearable.load_labels(config.LABELS_CSV)
    art = joblib.load(config.RMS_HR_MODEL) if config.RMS_HR_MODEL.exists() else None
    print("coherence gate:", "ON (rms_to_hr model found)" if art else "OFF (train training/train_rms_hr.py to enable)")
    (config.OUT_DIR / "segments").mkdir(exist_ok=True)
    cal_rows, summary = [], []
    for _, lab in labels.iterrows():
        folder = config.WEARABLE_DIR / lab["person_id"]
        sessions = io_wearable.load_athlete_sessions(folder) if folder.exists() else []
        if not sessions:
            print(f"[skip] {lab['person_id']}: no wearable sessions"); continue
        prof = io_wearable.profile_from_label(lab)
        cal = calibration.compute_calibration(sessions)
        cal_rows.append({"athlete_id": lab["person_id"], **cal})
        segs, tot, rel = [], 0.0, 0.0
        for s in sessions:
            g = segmenter.segment_session(s[["t", "hr", "rms"]], prof, cal["rms_ref"], art)
            st = segmenter.segment_table(g)
            if len(st):
                st.insert(0, "session_id", s["session_id"].iloc[0]); segs.append(st)
            dt = g["t"].diff().clip(upper=config.MAX_FILL_GAP_S).fillna(0)
            tot += dt.sum(); rel += dt[g["reliable"]].sum()
        S = pd.concat(segs) if segs else pd.DataFrame()
        S.round(2).to_csv(config.OUT_DIR / "segments" / f"{lab['person_id']}_segments.csv", index=False)
        summary.append({"athlete": lab["person_id"], "sessions": len(sessions), "recorded_min": tot / 60,
                        "reliable_min": rel / 60, "reliable_%": 100 * rel / max(tot, 1), "n_segments": len(S),
                        "median_segment_s": float(S["duration_s"].median()) if len(S) else 0.0,
                        "rms_ref": cal["rms_ref"], "hr_max_obs": cal["hr_max_obs"]})
    calibration.save_calibration(cal_rows)
    T = pd.DataFrame(summary).round(1)
    T.to_csv(config.OUT_DIR / "segmentation_summary.csv", index=False)
    print(T.to_string(index=False))


if __name__ == "__main__":
    main()
