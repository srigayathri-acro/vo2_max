"""
SEGMENT EXTRACTION AND CLEANING  (HR + accelerometer RMS)
=========================================================
Everything that turns raw wearable samples into the clean data the VO2max model uses:

    1. LOADING     raw HR and RMS samples from the wearable export folder (zip / csv)
    2. CLEANING    remove impossible / artefact samples, put HR and RMS on one 1-s grid
    3. WINDOWING   60-s mean HR and mean RMS every 10 s (HR taken 20 s later = lag correction)
    4. SEGMENTS    unbroken runs of valid windows in one session; keep the RELIABLE ones
    5. STITCHING   choose the segments of the data period, drop outlier segments, pool them

Self-contained on purpose: only numpy + pandas, all settings in SETTINGS below, no files read except
in section 1. That makes it easy to move to a phone / server for real-time use:
    * batch use (a folder of exports)      -> extract_segments(hr_stream, rms_stream)
    * real-time use (samples arrive live)  -> RealTimeSegmenter (section 6) - same rules, same numbers

Data formats used everywhere
    stream     DataFrame  session_id, time_s, value          (time_s = seconds since 1970-01-01 UTC)
    windows    DataFrame  session_id, time_s, hr, rms, segment_id, reliable
    segments   DataFrame  one row per segment (duration, HR/RMS stats, reliable, reject_reason, ...)
"""
from __future__ import annotations

import io
import zipfile
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

# =====================================================================================================
# SETTINGS - every number that changes the result. Change here, nowhere else.
# =====================================================================================================
SETTINGS = {
    # --- 2. cleaning (per sample) ---
    "hr_min_bpm": 35,              # HR outside 35-230 bpm is impossible -> removed
    "hr_max_bpm": 230,
    "hr_max_jump_fraction": 0.20,  # HR changing >20 % vs the last good sample within 10 s = optical artefact
    "hr_jump_max_gap_s": 10,
    "rms_max": 10000,              # RMS above this (or below 0) = sensor glitch
    "max_interpolated_gap_s": 9,   # holes <= 9 s are filled linearly; longer holes stay empty (no invented data)
    # --- 3. windowing ---
    "window_length_s": 60,         # 60-s means smooth beat noise and the slow HR response
    "window_step_s": 10,           # a new window every 10 s
    "min_valid_fraction": 0.70,    # window valid only if >= 70 % of its seconds have HR AND RMS
    "hr_lag_s": 20,                # HR responds ~20 s after movement (sprints!) -> pair RMS(t) with HR(t+20 s)
    # --- 4. reliable segments ---
    "min_segment_duration_s": 300, # shorter than 5 min -> HR-RMS relation not stable
    "min_hr_std_bpm": 1.0,         # flat HR = frozen / lost sensor
    "min_rms_std": 1.0,            # flat RMS = device not worn
    # --- 5. stitching ---
    "data_period_days": 120,       # use segments within +-120 d of the lab test, else the latest 120 d
    "min_hours_in_period": 15,     # if fewer hours: add the segments closest to the test until 15 h
    "reject_outlier_segments": True,
    "outlier_mad_factor": 3.5,     # segment slope > 3.5 robust SD from the median slope -> dropped
    "min_segments_for_outlier_check": 5,
}

HR_FILE_PATTERN = "Corrected-HR-Training"
RMS_FILE_PATTERN = "Accelerometer-RMS"
DAY_S = 86400


# =====================================================================================================
# 1. LOADING
# =====================================================================================================
def _csv_blobs(file_path: Path) -> list[bytes]:
    if file_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(file_path) as archive:
            return [archive.read(n) for n in archive.namelist() if n.lower().endswith(".csv")]
    return [file_path.read_bytes()] if file_path.suffix.lower() == ".csv" else []


def read_signal_stream(folders, file_pattern: str) -> pd.DataFrame:
    """All files whose name contains `file_pattern` in the given folder(s) -> one stream.
    Duplicate samples (same session, same second - e.g. the same training in two exports) are removed."""
    pieces = []
    for folder in [Path(f) for f in (folders if isinstance(folders, (list, tuple)) else [folders])]:
        if not folder.is_dir():
            raise FileNotFoundError(f"Wearable folder not found: {folder}")
        for file_path in sorted(folder.iterdir()):
            if file_pattern.lower() not in file_path.name.lower():
                continue
            for blob in _csv_blobs(file_path):
                table = pd.read_csv(io.BytesIO(blob))
                if table.empty:
                    continue
                missing = {"session_id", "timestamp", "value"} - set(table.columns)
                if missing:
                    raise ValueError(f"{file_path.name}: missing columns {sorted(missing)}")
                pieces.append(table[["session_id", "timestamp", "value"]])
    if not pieces:
        raise FileNotFoundError(f"No '{file_pattern}' files in {folders}")
    stream = pd.concat(pieces, ignore_index=True)
    stamps = pd.to_datetime(stream["timestamp"], utc=True, errors="coerce", format="mixed")
    stream["time_s"] = (stamps - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)
    stream["value"] = pd.to_numeric(stream["value"], errors="coerce")
    stream = stream.dropna(subset=["time_s"]).drop_duplicates(["session_id", "time_s"])
    return stream.sort_values(["session_id", "time_s"])[["session_id", "time_s", "value"]].reset_index(drop=True)


def load_wearable_folder(folders):
    """-> (hr_stream, rms_stream) from one folder or a list of folders."""
    return read_signal_stream(folders, HR_FILE_PATTERN), read_signal_stream(folders, RMS_FILE_PATTERN)


def keep_sessions_overlapping(hr, rms, start_s, end_s):
    """Shared folder (several athletes' lab tests): keep only sessions overlapping [start_s, end_s]."""
    span = hr.groupby("session_id")["time_s"].agg(["min", "max"])
    ids = span[(span["max"] >= start_s) & (span["min"] <= end_s)].index
    return hr[hr.session_id.isin(ids)], rms[rms.session_id.isin(ids)]


# =====================================================================================================
# 2. CLEANING
# =====================================================================================================
def remove_hr_artefacts(time_s, hr_bpm, s=SETTINGS, last_good=(np.nan, -np.inf)):
    """HR samples -> cleaned copy (artefacts = NaN) and the last good (value, time).
    `last_good` lets the real-time segmenter continue the jump check across incoming chunks.
    Rule 1: outside [hr_min_bpm, hr_max_bpm].
    Rule 2: > hr_max_jump_fraction change vs the last GOOD sample seen within hr_jump_max_gap_s."""
    out = np.asarray(hr_bpm, float).copy()
    out[(out < s["hr_min_bpm"]) | (out > s["hr_max_bpm"])] = np.nan
    last_value, last_time = last_good
    for i, value in enumerate(out):
        if np.isnan(value):
            continue
        if (not np.isnan(last_value) and time_s[i] - last_time <= s["hr_jump_max_gap_s"]
                and abs(value - last_value) / last_value > s["hr_max_jump_fraction"]):
            out[i] = np.nan                       # jump -> reject; keep comparing with the last good value
            continue
        last_value, last_time = value, time_s[i]
    return out, (last_value, last_time)


def remove_rms_artefacts(rms, s=SETTINGS):
    out = np.asarray(rms, float).copy()
    out[(out < 0) | (out > s["rms_max"])] = np.nan
    return out


def to_one_second_grid(time_s, values, grid_start_s, n_seconds, max_gap_s):
    """Mean of the samples in each 1-s bin, then fill holes <= max_gap_s seconds by straight lines."""
    sums, counts = np.zeros(n_seconds), np.zeros(n_seconds)
    ok = ~np.isnan(values)
    idx = np.floor(np.asarray(time_s)[ok] - grid_start_s).astype(int)
    inside = (idx >= 0) & (idx < n_seconds)
    np.add.at(sums, idx[inside], values[ok][inside])
    np.add.at(counts, idx[inside], 1)
    grid = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return pd.Series(grid).interpolate(limit=max_gap_s, limit_area="inside").to_numpy()


def clean_session(hr_time, hr_values, rms_time, rms_values, s=SETTINGS) -> pd.DataFrame:
    """One session of raw samples -> DataFrame(time_s, hr, rms) on a 1-s grid, artefacts = NaN."""
    hr_time, rms_time = np.asarray(hr_time, float), np.asarray(rms_time, float)
    hr_clean, _ = remove_hr_artefacts(hr_time, hr_values, s)
    rms_clean = remove_rms_artefacts(rms_values, s)
    start = min(hr_time.min(), rms_time.min())
    n = int(max(hr_time.max(), rms_time.max()) - start) + 1
    gap = int(s["max_interpolated_gap_s"])
    return pd.DataFrame({"time_s": start + np.arange(n),
                         "hr": to_one_second_grid(hr_time, hr_clean, start, n, gap),
                         "rms": to_one_second_grid(rms_time, rms_clean, start, n, gap)})


# =====================================================================================================
# 3. WINDOWING
# =====================================================================================================
def _window_means(values, window_len, step):
    """Mean (ignoring NaN) and fraction of valid seconds for windows starting every `step` s."""
    ok = ~np.isnan(values)
    cum_sum = np.concatenate([[0.0], np.cumsum(np.where(ok, values, 0.0))])
    cum_cnt = np.concatenate([[0.0], np.cumsum(ok.astype(float))])
    starts = np.arange(0, len(values) - window_len + 1, step)
    n_valid = cum_cnt[starts + window_len] - cum_cnt[starts]
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(n_valid > 0, (cum_sum[starts + window_len] - cum_sum[starts]) / n_valid, np.nan)
    return starts, means, n_valid / window_len


def grid_to_windows(per_second: pd.DataFrame, s=SETTINGS) -> pd.DataFrame:
    """1-s grid -> valid windows (time_s, hr, rms). RMS window starting at t is paired with the HR window
    starting at t + hr_lag_s: in a sprint HR keeps rising ~20 s after the movement, so without the shift
    the hardest windows would get a too-low HR."""
    W, step, lag = int(s["window_length_s"]), int(s["window_step_s"]), int(s["hr_lag_s"])
    if len(per_second) < W + lag:
        return pd.DataFrame(columns=["time_s", "hr", "rms"])
    starts, rms_mean, rms_frac = _window_means(per_second.rms.to_numpy(), W, step)
    _, hr_all, hr_frac_all = _window_means(per_second.hr.to_numpy(), W, 1)   # HR window for every start second
    keep_len = starts + lag < len(hr_all)
    starts, rms_mean, rms_frac = starts[keep_len], rms_mean[keep_len], rms_frac[keep_len]
    hr_mean, hr_frac = hr_all[starts + lag], hr_frac_all[starts + lag]
    valid = ((hr_frac >= s["min_valid_fraction"]) & (rms_frac >= s["min_valid_fraction"])
             & np.isfinite(hr_mean) & np.isfinite(rms_mean))
    return pd.DataFrame({"time_s": per_second.time_s.to_numpy()[starts][valid],
                         "hr": hr_mean[valid], "rms": rms_mean[valid]})


def make_windows(hr_stream, rms_stream, s=SETTINGS) -> pd.DataFrame:
    """STEPS 2+3 for all sessions -> windows(session_id, time_s, hr, rms)."""
    pieces = []
    for session_id, hr_session in hr_stream.groupby("session_id"):
        rms_session = rms_stream[rms_stream.session_id == session_id]
        if len(hr_session) < 20 or len(rms_session) < 20:
            continue
        grid = clean_session(hr_session.time_s, hr_session.value, rms_session.time_s, rms_session.value, s)
        pieces.append(grid_to_windows(grid, s).assign(session_id=session_id))
    if not pieces:
        return pd.DataFrame(columns=["session_id", "time_s", "hr", "rms"])
    return pd.concat(pieces, ignore_index=True).sort_values(["session_id", "time_s"]).reset_index(drop=True)


# =====================================================================================================
# 4. SEGMENTS
# =====================================================================================================
def reliability_reason(duration_s, hr_std, rms_std, s=SETTINGS) -> str:
    """'' if the segment is reliable, otherwise the first failed check."""
    if duration_s < s["min_segment_duration_s"]:
        return "too short"
    if not hr_std >= s["min_hr_std_bpm"]:
        return "flat HR (sensor)"
    if not rms_std >= s["min_rms_std"]:
        return "flat RMS (not worn)"
    return ""


def extract_segments(hr_stream, rms_stream, s=SETTINGS):
    """STEPS 2-4. A segment = consecutive valid windows exactly one step apart in one session.
    Returns (windows with segment_id + reliable, segments table)."""
    windows = make_windows(hr_stream, rms_stream, s)
    if windows.empty:
        return windows.assign(segment_id=[], reliable=[]), pd.DataFrame()
    new_segment = windows.session_id.ne(windows.session_id.shift()) | windows.time_s.diff().ne(s["window_step_s"])
    windows["segment_id"] = new_segment.cumsum() - 1

    seg = windows.groupby("segment_id").agg(
        session_id=("session_id", "first"), start_s=("time_s", "min"), last_start_s=("time_s", "max"),
        n_windows=("hr", "size"), hr_mean=("hr", "mean"), hr_std=("hr", "std"), hr_max=("hr", "max"),
        rms_mean=("rms", "mean"), rms_std=("rms", "std")).reset_index()
    seg["end_s"] = seg.pop("last_start_s") + s["window_length_s"]
    seg["duration_min"] = (seg.end_s - seg.start_s) / 60
    seg["date"] = pd.to_datetime(seg.start_s, unit="s").dt.date
    seg["reject_reason"] = [reliability_reason(d * 60, h, r, s)
                            for d, h, r in zip(seg.duration_min, seg.hr_std.fillna(0), seg.rms_std.fillna(0))]
    seg["reliable"] = seg.reject_reason == ""
    windows = windows.merge(seg[["segment_id", "reliable"]], on="segment_id")
    return windows, seg


# =====================================================================================================
# 5. STITCHING
#    Stitch = POOL the 60-s windows of the chosen segments into one table. Raw signals are never glued
#    end to end (that would create fake HR jumps and windows mixing two days). Segments are not shifted
#    or rescaled (day-to-day offsets change the intercept, not the slope). Longer segments weigh more
#    automatically because they contribute more windows.
# =====================================================================================================
def choose_data_period(seg, athlete_type, test_time_s, s=SETTINGS):
    """Boolean mask over reliable segments `seg` + a text describing the chosen period."""
    step, days, min_h = s["window_step_s"], s["data_period_days"], s["min_hours_in_period"]
    if athlete_type == "ramp_test":
        return np.ones(len(seg), bool), "all (ramp-test sessions)"
    if test_time_s is None or not np.isfinite(test_time_s):
        return (seg.start_s >= seg.start_s.max() - days * DAY_S).to_numpy(), f"latest {days} d"
    distance = (seg.start_s - test_time_s).abs().to_numpy()
    mask = distance <= days * DAY_S
    if seg.n_windows[mask].sum() * step / 3600 >= min_h:
        return mask, f"+-{days} d of test date"
    mask, hours = np.zeros(len(seg), bool), 0.0
    for i in np.argsort(distance):                 # closest segments first until min_h hours
        mask[i] = True
        hours += seg.n_windows.iloc[i] * step / 3600
        if hours >= min_h:
            break
    return mask, f"closest {min_h} h to test date"


def flag_outlier_segments(slopes, s=SETTINGS) -> np.ndarray:
    """True where a segment's own slope is > outlier_mad_factor robust SDs from the median slope.
    Segments without a slope (NaN, too short to fit) are never flagged."""
    slopes = np.asarray(slopes, float)
    out, has = np.zeros(len(slopes), bool), np.isfinite(slopes)
    if not s["reject_outlier_segments"] or has.sum() < s["min_segments_for_outlier_check"]:
        return out
    median = np.median(slopes[has])
    robust_sd = 1.4826 * np.median(np.abs(slopes[has] - median))
    if robust_sd > 0:
        out[has] = np.abs(slopes[has] - median) > s["outlier_mad_factor"] * robust_sd
    return out


def stitch_segments(windows, seg, athlete_type="free_training", test_time_s=None, s=SETTINGS):
    """`seg` must contain a per-segment `slope` column (hr_rms_relationship.fit_each_segment).
    Returns (stitched windows, seg with in_period / slope_outlier / used, period text)."""
    seg = seg.copy()
    seg["in_period"], seg["slope_outlier"], seg["used"] = False, False, False
    reliable = seg[seg.reliable]
    if reliable.empty:
        return windows.iloc[0:0].assign(stitched_time_min=[]), seg, "no reliable segments"
    mask, period = choose_data_period(reliable, athlete_type, test_time_s, s)
    seg.loc[reliable.index[mask], "in_period"] = True
    cand = seg[seg.in_period]
    seg.loc[cand.index[flag_outlier_segments(cand.slope, s)], "slope_outlier"] = True
    seg["used"] = seg.in_period & ~seg.slope_outlier
    stitched = windows[windows.segment_id.isin(seg.segment_id[seg.used])].sort_values("time_s").reset_index(drop=True)
    stitched["stitched_time_min"] = np.arange(len(stitched)) * s["window_step_s"] / 60   # for plotting only
    return stitched, seg, period


# =====================================================================================================
# 6. REAL-TIME SEGMENTER - same rules as above, for samples arriving live from the device
# =====================================================================================================
class RealTimeSegmenter:
    """Feed raw samples as they arrive; get finished windows and finished segments back.

        seg = RealTimeSegmenter()
        for chunk in device:                                   # e.g. every few seconds
            new_windows, finished_segments = seg.push(hr_t, hr_v, rms_t, rms_v)
        _, last_segments = seg.end_session()                    # when the training stops

    * Keeps only a short rolling buffer (window + lag + a margin), so memory stays constant.
    * Uses exactly the same cleaning / windowing / reliability functions as the batch code.
    * A segment is closed when a window is missing (dropout) or end_session() is called; it is then
      checked for reliability and returned with its windows. Pass reliable segments' windows to
      hr_rms_relationship.fit_hr_vs_rms to update the slope (and VO2max) after every training.
    """

    def __init__(self, s=SETTINGS):
        self.s = s
        self.buffer_s = int(s["window_length_s"] + s["hr_lag_s"] + s["max_interpolated_gap_s"] + s["window_step_s"])
        self.end_session()

    def end_session(self):
        """Close the current session (and its open segment). Returns ([], finished segments)."""
        finished = self._close_segment() if hasattr(self, "open_windows") else []
        self.hr_samples, self.rms_samples = deque(), deque()
        self.last_good_hr = (np.nan, -np.inf)
        self.next_window_start = None
        self.open_windows = []
        return [], finished

    def push(self, hr_time, hr_values, rms_time, rms_values):
        """Add samples (arrays of epoch seconds and values). Returns (new windows, finished segments)."""
        hr_time = np.asarray(hr_time, float)
        hr_clean, self.last_good_hr = remove_hr_artefacts(hr_time, hr_values, self.s, self.last_good_hr)
        self.hr_samples.extend(zip(hr_time, hr_clean))
        self.rms_samples.extend(zip(np.asarray(rms_time, float), remove_rms_artefacts(rms_values, self.s)))
        if not self.hr_samples or not self.rms_samples:
            return [], []
        latest = min(self.hr_samples[-1][0], self.rms_samples[-1][0])
        if self.next_window_start is None:
            # same grid origin as the batch code (first sample of either signal)
            self.next_window_start = min(self.hr_samples[0][0], self.rms_samples[0][0])

        W, step, lag = self.s["window_length_s"], self.s["window_step_s"], self.s["hr_lag_s"]
        new_windows, finished = [], []
        # a window starting at t is complete once HR up to t + lag + W (+ fill margin) has arrived
        while self.next_window_start + lag + W + self.s["max_interpolated_gap_s"] <= latest:
            window = self._compute_window(self.next_window_start)
            if window is None:
                finished += self._close_segment()           # missing window = dropout -> segment ends
            else:
                self.open_windows.append(window)
                new_windows.append(window)
            self.next_window_start += step
        self._trim_buffers()
        return new_windows, finished

    def _compute_window(self, start):
        lo = start - self.s["max_interpolated_gap_s"]
        hi = start + self.s["hr_lag_s"] + self.s["window_length_s"] + self.s["max_interpolated_gap_s"]
        hr = np.array([x for x in self.hr_samples if lo <= x[0] < hi]).reshape(-1, 2)
        rms = np.array([x for x in self.rms_samples if lo <= x[0] < hi]).reshape(-1, 2)
        if len(hr) == 0 or len(rms) == 0:
            return None
        n, gap = int(hi - lo), int(self.s["max_interpolated_gap_s"])
        W, lag = int(self.s["window_length_s"]), int(self.s["hr_lag_s"])
        hr_grid = to_one_second_grid(hr[:, 0], hr[:, 1], lo, n, gap)
        rms_grid = to_one_second_grid(rms[:, 0], rms[:, 1], lo, n, gap)
        # second `gap` of the buffer grid = window start; RMS window [start, start+W), HR window lagged by `lag`
        rms_win, hr_win = rms_grid[gap:gap + W], hr_grid[gap + lag:gap + lag + W]
        rms_ok, hr_ok = np.isfinite(rms_win), np.isfinite(hr_win)
        if rms_ok.mean() < self.s["min_valid_fraction"] or hr_ok.mean() < self.s["min_valid_fraction"]:
            return None
        return dict(time_s=float(start), hr=float(hr_win[hr_ok].mean()), rms=float(rms_win[rms_ok].mean()))

    def _close_segment(self):
        if not self.open_windows:
            return []
        w = pd.DataFrame(self.open_windows)
        self.open_windows = []
        duration_s = w.time_s.iloc[-1] - w.time_s.iloc[0] + self.s["window_length_s"]
        reason = reliability_reason(duration_s, w.hr.std() if len(w) > 1 else 0, w.rms.std() if len(w) > 1 else 0, self.s)
        return [dict(start_s=w.time_s.iloc[0], duration_min=duration_s / 60, n_windows=len(w),
                     reliable=reason == "", reject_reason=reason, windows=w)]

    def _trim_buffers(self):
        oldest_needed = self.next_window_start - self.s["max_interpolated_gap_s"] - 1
        for buf in (self.hr_samples, self.rms_samples):
            while buf and buf[0][0] < oldest_needed:
                buf.popleft()
