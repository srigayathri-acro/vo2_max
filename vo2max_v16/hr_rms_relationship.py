"""
HR-RMS RELATIONSHIP  (slope fitting + plots)
============================================
For each 60-s window: RMS = how hard the athlete moves, HR = how hard the heart works.
Across many windows HR rises roughly linearly with movement:

        HR = a + slope x RMS          a = HR at zero movement,  slope = extra beats per unit of movement

A fitter athlete pumps more blood per beat -> the same movement costs fewer beats -> SMALLER slope
-> HIGHER VO2max (the equation in predict.py has a negative slope coefficient).

Windows used: RMS > 50 (below that the athlete is standing; HR reflects posture/stress, not work).
Sprints (RMS >= 700) ARE used - their HR is lag-corrected in segment_extraction_and_cleaning.py.
Extra numbers reported:  slope_moderate (50-700)   slope_sprint (>= 700, HR near ceiling)

Main entry: analyse_athlete(hr_stream, rms_stream, ...) -> slope + all segment/stitching information.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import segment_extraction_and_cleaning as sec

FIT_SETTINGS = {
    "rms_lower": 50,                   # windows with RMS <= 50 are not used
    "rms_upper": None,                 # None = no upper limit (sprints included); 700 = original v16
    "sprint_rms_threshold": 700,       # RMS >= 700 counts as sprint
    "min_fit_windows_pooled": 30,      # >= 5 min of windows to fit an athlete
    "min_fit_windows_per_segment": 18, # >= 3 min of windows to fit one segment
}


# ------------------------------------------------------------------------------------------------
# slope fitting
# ------------------------------------------------------------------------------------------------
def fit_hr_vs_rms(windows: pd.DataFrame, min_windows: int, lower=None, upper="default") -> dict:
    """Least-squares line HR = a + slope x RMS over windows with lower < RMS < upper."""
    lower = FIT_SETTINGS["rms_lower"] if lower is None else lower
    upper = FIT_SETTINGS["rms_upper"] if upper == "default" else upper
    mask = windows.rms > lower
    if upper is not None:
        mask &= windows.rms < upper
    used = windows[mask]
    out = dict(slope=np.nan, intercept_a=np.nan, r=np.nan, n_fit_windows=int(len(used)))
    if len(used) < min_windows or used.rms.std() == 0:
        return out
    slope, a = np.polyfit(used.rms.to_numpy(float), used.hr.to_numpy(float), 1)
    out.update(slope=float(slope), intercept_a=float(a), r=float(np.corrcoef(used.rms, used.hr)[0, 1]))
    return out


def fit_each_segment(windows: pd.DataFrame) -> pd.DataFrame:
    """Own slope of every segment (used to reject outlier segments and for the per-segment plot)."""
    n = FIT_SETTINGS["min_fit_windows_per_segment"]
    rows = [dict(segment_id=i, **fit_hr_vs_rms(w, n)) for i, w in windows.groupby("segment_id")]
    return pd.DataFrame(rows, columns=["segment_id", "slope", "intercept_a", "r", "n_fit_windows"])


def fit_intensity_zones(windows: pd.DataFrame) -> dict:
    sprint = FIT_SETTINGS["sprint_rms_threshold"]
    moderate = fit_hr_vs_rms(windows, FIT_SETTINGS["min_fit_windows_pooled"], FIT_SETTINGS["rms_lower"], sprint)
    fast = fit_hr_vs_rms(windows, FIT_SETTINGS["min_fit_windows_per_segment"], sprint, None)
    return dict(slope_moderate=moderate["slope"], slope_sprint=fast["slope"], n_sprint_windows=fast["n_fit_windows"])


# ------------------------------------------------------------------------------------------------
# full analysis of one athlete: segments -> per-segment slopes -> stitching -> pooled slope
# ------------------------------------------------------------------------------------------------
def analyse_athlete(hr_stream, rms_stream, athlete_type="free_training", test_time_s=None) -> dict:
    windows, segments = sec.extract_segments(hr_stream, rms_stream)
    if segments.empty:
        raise ValueError("no valid 60-s windows in this wearable data")
    segments = segments.merge(fit_each_segment(windows[windows.reliable]), on="segment_id", how="left")
    stitched, segments, period = sec.stitch_segments(windows, segments, athlete_type, test_time_s)
    pooled = fit_hr_vs_rms(stitched, FIT_SETTINGS["min_fit_windows_pooled"])
    used = segments[segments.used]
    summary = dict(
        data_period=period, n_sessions=int(hr_stream.session_id.nunique()),
        n_segments_total=len(segments), n_segments_reliable=int(segments.reliable.sum()),
        n_segments_outlier=int(segments.slope_outlier.sum()), n_segments_used=len(used),
        hours_used=len(stitched) * sec.SETTINGS["window_step_s"] / 3600,
        first_date=str(used.date.min()) if len(used) else "", last_date=str(used.date.max()) if len(used) else "",
        slope=pooled["slope"], intercept_a=pooled["intercept_a"], hr_rms_r=pooled["r"],
        n_fit_windows=pooled["n_fit_windows"], **fit_intensity_zones(stitched))
    return dict(summary=summary, stitched=stitched, segments=segments, pooled_fit=pooled)


# ------------------------------------------------------------------------------------------------
# plot
# ------------------------------------------------------------------------------------------------
BLUE, ORANGE, GREY, INK = "#2a6fdb", "#d9822b", "#b8b8b8", "#333333"


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(alpha=0.25, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_athlete(name, analysis, result, out_path):
    """4 panels: stitched HR | stitched RMS | HR vs RMS with fitted line | VO2max of every segment.
    `analysis` from analyse_athlete; `result` needs predicted_vo2max (and optionally actual_vo2max);
    analysis['segments'] needs a segment_vo2max column (added in predict.py)."""
    st, seg, fit = analysis["stitched"], analysis["segments"], analysis["pooled_fit"]
    summ, lo = analysis["summary"], FIT_SETTINGS["rms_lower"]
    hi = FIT_SETTINGS["rms_upper"] or (float(st.rms.max()) + 1 if len(st) else 1000.0)
    sprint = FIT_SETTINGS["sprint_rms_threshold"]

    fig = plt.figure(figsize=(13, 10), constrained_layout=True)
    g = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.5])
    ax_hr, ax_rms = fig.add_subplot(g[0, :]), fig.add_subplot(g[1, :])
    ax_sc, ax_seg = fig.add_subplot(g[2, 0]), fig.add_subplot(g[2, 1])

    # x position = stitched time + a small blank space after every segment, so each break is visible
    starts_new = st.segment_id.ne(st.segment_id.shift())
    blank_min = max(st.stitched_time_min.max(), 1) * 0.004
    x_pos = st.stitched_time_min + (starts_new.cumsum() - 1) * blank_min
    for ax, col, lab in ((ax_hr, "hr", "HR (bpm)"), (ax_rms, "rms", "RMS")):
        # each segment is its own line: nothing is drawn across a break (the segments are NOT continuous)
        for _, idx in st.groupby("segment_id", sort=False).groups.items():
            ax.plot(x_pos[idx], st.loc[idx, col], color=BLUE, linewidth=0.6)
        ax.set_ylabel(lab)
    ax_rms.axhspan(lo, hi, color=BLUE, alpha=0.06)
    ax_rms.axhline(sprint, color=ORANGE, linestyle=":", linewidth=1)
    ax_rms.set_xlabel("segments in date order (training minutes + a small blank space at every break; "
                      "real gaps of hours/days are not to scale)")
    _style(ax_hr, f"{name}: {summ['n_segments_used']} stitched reliable segments, {summ['hours_used']:.1f} h "
                  f"({summ['data_period']})")
    _style(ax_rms, f"Movement (shaded = fit range > {lo}, dotted = sprint zone >= {sprint})")

    inr = (st.rms > lo) & (st.rms < hi)
    ax_sc.scatter(st.rms[~inr], st.hr[~inr], s=3, color=GREY, label="not used (RMS <= 50)", rasterized=True)
    ax_sc.scatter(st.rms[inr], st.hr[inr], s=3, alpha=0.35, color=BLUE, label="used for fit", rasterized=True)
    if np.isfinite(fit["slope"]):
        x = np.array([lo, hi])
        ax_sc.plot(x, fit["intercept_a"] + fit["slope"] * x, color=INK, linewidth=2,
                   label=f"HR = {fit['intercept_a']:.1f} + {fit['slope']:.4f} x RMS")
    ax_sc.axvline(sprint, color=ORANGE, linestyle=":", linewidth=1.2,
                  label=f"sprint zone, sprint slope {summ['slope_sprint']:.4f}")
    ax_sc.set_xlabel("RMS (60-s mean)"); ax_sc.set_ylabel("HR (bpm, 60-s mean, +20 s lag)")
    ax_sc.legend(fontsize=8, markerscale=3, frameon=False)
    _style(ax_sc, f"HR vs RMS, all stitched segments (r = {fit['r']:.2f}, n = {fit['n_fit_windows']})")

    s = seg[seg.in_period & seg.segment_vo2max.notna()]
    d, size = pd.to_datetime(s.start_s, unit="s"), 8 + 2 * s.duration_min.clip(upper=90)
    k, o = ~s.slope_outlier, s.slope_outlier
    ax_seg.scatter(d[k], s.segment_vo2max[k], s=size[k], color=BLUE, alpha=0.6, label="segment (used)")
    if o.any():
        ax_seg.scatter(d[o], s.segment_vo2max[o], s=size[o], color=ORANGE, marker="x", label="outlier segment (dropped)")
    ax_seg.axhline(result["predicted_vo2max"], color=INK, linewidth=2,
                   label=f"VO2max estimate {result['predicted_vo2max']:.1f}")
    if np.isfinite(result.get("actual_vo2max", np.nan)):
        ax_seg.axhline(result["actual_vo2max"], color=INK, linestyle="--", linewidth=1,
                       label=f"CPET {result['actual_vo2max']:.1f}")
    ax_seg.set_ylabel("VO2max (ml/kg/min)")
    ax_seg.legend(fontsize=8, frameon=False)
    ax_seg.tick_params(axis="x", labelrotation=30)
    _style(ax_seg, "VO2max from each segment's own slope (dot size = duration)")
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
