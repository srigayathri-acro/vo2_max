"""RELIABLE-SEGMENT detector (Firstbeat-style), using HR and RMS only. Causal => works in real time.

A sample is RELIABLE when it passes ALL of these gates itself AND at least GATE_FRACTION (80 %) of the last
MIN_SEG_S (60 s) of samples passed them too:
  1. HR steady     : HR within +-3 bpm of its 60 s mean and +-2 bpm of its 30 s mean, and 45-95 % of (220-age)
  2. RMS present   : a valid movement value exists for the sample
  3. RMS steady    : movement level not changing (|RMS 30 s mean - RMS 60 s mean| <= 25 % of the 60 s mean)
  4. HR-RMS coherent (when the RMS->HR model + athlete calibration exist):
                     |measured HR - HR expected from the recent movement| <= COHERENCE_K x model error
  The first MIN_ELAPSED_S s of a session and any data gap > 15 s never count.
Thresholds live in config.py.
"""
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config
from common import features


class StreakTracker:
    """Turns per-sample gate flags into 'reliable' decisions. Same state machine offline and streaming.

    A segment is open while >= GATE_FRACTION of the last MIN_SEG_S seconds passed all gates (so ordinary HR
    noise does not fragment it). A sample is RELIABLE if a segment is open AND that sample itself passes."""

    def __init__(self):
        self.t0 = self.last_t = None
        self.win = deque()
        self.seg_no = 0
        self.in_seg = False

    def update(self, t, gate):
        if self.t0 is None:
            self.t0 = t
        if self.last_t is not None and t - self.last_t > config.MAX_FILL_GAP_S:
            self.win.clear(); self.in_seg = False
        self.last_t = t
        ok = bool(gate) and (t - self.t0) >= config.MIN_ELAPSED_S
        self.win.append((t, ok))
        while self.win and t - self.win[0][0] > config.MIN_SEG_S:
            self.win.popleft()
        span = t - self.win[0][0]
        frac = sum(1 for _, o in self.win if o) / len(self.win)
        seg_open = span >= 0.9 * config.MIN_SEG_S and frac >= config.GATE_FRACTION
        if seg_open and not self.in_seg:
            self.seg_no += 1
        self.in_seg = seg_open
        return (span if seg_open else 0.0), bool(seg_open and ok), self.seg_no


def gate_table(df, profile, rms_ref=None, rms_hr_art=None):
    """Per-sample gate flags (no run-length logic). df: t, hr, rms (sorted by t)."""
    d = df.sort_values("t").reset_index(drop=True)
    t = d["t"].astype(float).values
    f = features.build_features(d[["t", "hr"]], profile, "hr")
    hr_raw = d["hr"].astype(float).values
    hr_ok = np.isfinite(hr_raw) & (hr_raw >= config.HR_MIN) & (hr_raw <= config.HR_MAX)
    lo, hi = config.HR_PCT_RANGE
    hr_steady = (hr_ok & (f["hr_d60"].abs() <= config.HR_STEADY_60_BPM).values
                 & (f["hr_d30"].abs() <= config.HR_STEADY_30_BPM).values
                 & f["hr_pct"].between(lo, hi).values)

    rms_raw = d["rms"].astype(float).values if "rms" in d.columns else np.full(len(d), np.nan)
    rms_ok = np.isfinite(rms_raw) & (rms_raw >= 0)
    r = features.clean_rms(rms_raw, t)
    m30, m60 = features._trailing_mean(r, t, 30), features._trailing_mean(r, t, 60)
    floor = config.RMS_FLOOR_FRAC * rms_ref if rms_ref else 0.0
    rms_steady = rms_ok & (np.abs(m30 - m60) <= config.RMS_REL_TOL * m60 + floor)

    hr_hat = np.full(len(d), np.nan)
    coherent = np.ones(len(d), dtype=bool)
    if rms_hr_art is not None and rms_ref:
        X = features.build_rms_hr_features(d[["t", "rms"]], profile, rms_ref)
        ok = X[rms_hr_art["features"]].notna().all(axis=1).values
        if ok.any():
            hr_hat[ok] = rms_hr_art["model"].predict(X.loc[ok, rms_hr_art["features"]])
        coherent = np.abs(f["hr"].values - hr_hat) <= rms_hr_art["coherence_bpm"]
    return pd.DataFrame({"t": t, "hr": f["hr"].values, "rms": r, "hr_hat": hr_hat, "hr_steady": hr_steady,
                         "rms_steady": rms_steady, "coherent": coherent,
                         "gate": hr_steady & rms_steady & coherent})


def segment_session(df, profile, rms_ref=None, rms_hr_art=None):
    """Offline: adds run_s, reliable, segment_id to the gate table."""
    g = gate_table(df, profile, rms_ref, rms_hr_art)
    tr = StreakTracker()
    res = [tr.update(t, bool(x)) for t, x in zip(g["t"].values, g["gate"].values)]
    g["run_s"] = [x[0] for x in res]
    g["reliable"] = [x[1] for x in res]
    g["segment_id"] = [x[2] if x[1] else 0 for x in res]
    return g


def segment_table(g):
    """One row per reliable segment."""
    rows = []
    for sid, s in g[g["reliable"]].groupby("segment_id"):
        rows.append({"segment_id": int(sid), "start_t": s["t"].iloc[0], "end_t": s["t"].iloc[-1],
                     "duration_s": s["t"].iloc[-1] - s["t"].iloc[0], "mean_hr": s["hr"].mean(),
                     "mean_rms": s["rms"].mean(), "n": len(s)})
    return pd.DataFrame(rows)


class StreamingSegmenter:
    """Real time: update(t, hr, rms) -> flags of the newest sample. Equals segment_session() row for row."""

    def __init__(self, profile, rms_ref=None, rms_hr_art=None):
        self.profile, self.rms_ref, self.art = profile, rms_ref, rms_hr_art
        self.buf = deque()
        self.tracker = StreakTracker()

    def update(self, t, hr, rms=None):
        self.buf.append((float(t), np.nan if hr is None else float(hr), np.nan if rms is None else float(rms)))
        while self.buf and t - self.buf[0][0] > config.BUFFER_S:
            self.buf.popleft()
        g = gate_table(pd.DataFrame(self.buf, columns=["t", "hr", "rms"]), self.profile, self.rms_ref, self.art).iloc[-1]
        run, rel, seg = self.tracker.update(float(t), bool(g["gate"]))
        return {**g.to_dict(), "run_s": run, "reliable": rel, "segment_id": seg if rel else 0}
