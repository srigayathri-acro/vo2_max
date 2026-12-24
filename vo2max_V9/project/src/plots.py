"""All figures (matplotlib, Agg backend). Every function saves a PNG and returns its path."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .classes import assign_by_bounds  # noqa: E402
from .metrics import regression_metrics  # noqa: E402

COLORS = ["#4c9be8", "#f0a030", "#d9473f"]


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def scatter_pred_vs_measured(res: pd.DataFrame, cols: dict[str, str], path, target: str = "target") -> Path:
    n = len(cols)
    fig, axs = plt.subplots(1, n, figsize=(4.2 * n, 4.2), squeeze=False)
    lo, hi = res[target].min() - 8, res[target].max() + 8
    for ax, (name, c) in zip(axs[0], cols.items()):
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.scatter(res[target], res[c], c="#4c9be8", edgecolor="k")
        for _, r in res.iterrows():
            ax.annotate(r["person"].split()[0], (r[target], r[c]), fontsize=6, xytext=(2, 2), textcoords="offset points")
        m = regression_metrics(res[target], res[c])
        ax.set_title(f"{name}\nRMSE {m['rmse']:.1f}, r {m['pearson_r']:.2f}", fontsize=9)
        ax.set_xlabel("Measured VO2max (label)")
        ax.set_ylabel("LOSO predicted")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
    return _save(fig, path)


def bland_altman(res: pd.DataFrame, cols: dict[str, str], path, target: str = "target") -> Path:
    n = len(cols)
    fig, axs = plt.subplots(1, n, figsize=(4.2 * n, 4), squeeze=False)
    for ax, (name, c) in zip(axs[0], cols.items()):
        mean = (res[target] + res[c]) / 2
        diff = res[c] - res[target]
        m = regression_metrics(res[target], res[c])
        ax.scatter(mean, diff, c="#f0a030", edgecolor="k")
        for v, ls in ((m["bias"], "-"), (m["loa_low"], "--"), (m["loa_high"], "--")):
            ax.axhline(v, color="k", ls=ls, lw=1)
        ax.set_title(f"{name}\nbias {m['bias']:.1f}, LoA {m['loa_low']:.1f}..{m['loa_high']:.1f}", fontsize=9)
        ax.set_xlabel("Mean of measured and predicted")
        ax.set_ylabel("Predicted - measured")
    return _save(fig, path)


def per_class_pulse_vs_vo2(pts_ath: pd.DataFrame, lab_pts: pd.DataFrame, names: list[str], path) -> Path:
    """Row 1: lab (O2-pulse per kg vs test VO2max, one point per test). Row 2: wearable (RMS/HR vs label, one point per athlete)."""
    k = len(names)
    fig, axs = plt.subplots(2, k, figsize=(4 * k, 7.5), squeeze=False)
    for i, nm in enumerate(names):
        a = axs[0][i]
        d = lab_pts[lab_pts["cls"] == i]
        a.scatter(d["o2pulse_kg"] if "o2pulse_kg" in d else d["o2pulse_abs"], d["y"], c=COLORS[i], edgecolor="k", s=25)
        a.set_title(f"LAB {nm} (n={len(d)})", fontsize=9)
        a.set_xlabel("O2-pulse (mL/kg/beat)")
        a.set_ylabel("Test VO2max")
        b = axs[1][i]
        w = pts_ath[pts_ath["cls"] == i]
        b.scatter(w["x"], w["y"], c=COLORS[i], edgecolor="k")
        for _, r in w.iterrows():
            b.annotate(r["person"].split()[0], (r["x"], r["y"]), fontsize=6)
        if len(w) > 2 and w["x"].std() > 0:
            z = np.polyfit(w["x"], w["y"], 1)
            xs = np.linspace(w["x"].min(), w["x"].max(), 20)
            b.plot(xs, np.polyval(z, xs), "k-", lw=1)
        b.set_title(f"WEARABLE {nm} (n={len(w)})", fontsize=9)
        b.set_xlabel("RMS / HR (class mean)")
        b.set_ylabel("Label VO2max")
    return _save(fig, path)


def class_distribution(ath, thr, names: list[str], path) -> Path:
    shares = []
    for a in ath:
        c = assign_by_bounds(a.windows["rms"].to_numpy(), thr)
        shares.append([np.mean(c == k) for k in range(len(names))])
    shares = np.array(shares)
    fig, ax = plt.subplots(figsize=(9, 4))
    bottom = np.zeros(len(ath))
    for k, nm in enumerate(names):
        ax.bar([a.person for a in ath], shares[:, k], bottom=bottom, color=COLORS[k], label=nm)
        bottom += shares[:, k]
    ax.set_ylabel("Share of valid windows")
    ax.legend(ncol=3, fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", fontsize=8)
    ax.set_title(f"Class distribution (RMS thresholds {', '.join(f'{t:.0f}' for t in thr)}; fitted on all athletes, descriptive)", fontsize=9)
    return _save(fig, path)


def example_timeseries(a, thr, names: list[str], path) -> Path:
    """Longest training session of an athlete: HR and RMS coloured by class."""
    w = a.windows
    sid = w.groupby("session_id").size().idxmax()
    s = w[w["session_id"] == sid]
    t = (s["t_start"] - s["t_start"].iloc[0]) / 60
    cls = assign_by_bounds(s["rms"].to_numpy(), thr)
    fig, axs = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    for k, nm in enumerate(names):
        m = cls == k
        axs[0].scatter(t[m], s["hr"][m], s=4, c=COLORS[k], label=nm)
        axs[1].scatter(t[m], s["rms"][m], s=4, c=COLORS[k])
    axs[0].set_ylabel("HR (bpm)")
    axs[1].set_ylabel("RMS (a.u.)")
    axs[1].set_yscale("symlog", linthresh=10)
    for x in thr:
        axs[1].axhline(x, color="k", ls=":", lw=0.8)
    axs[1].set_xlabel("Minutes since session start")
    axs[0].legend(markerscale=3, ncol=3, fontsize=8)
    axs[0].set_title(f"{a.person}: session with class labels (60-s windows)", fontsize=9)
    return _save(fig, path)


def lab_scatter(df: pd.DataFrame, path, title: str = "Lab stage: measured vs predicted VO2max") -> Path:
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    lo, hi = df["measured"].min() - 3, df["measured"].max() + 3
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.scatter(df["measured"], df["pred_class"], c="#4c9be8", edgecolor="k", s=25)
    m = regression_metrics(df["measured"], df["pred_class"])
    ax.set_title(f"{title}\nRMSE {m['rmse']:.1f}, r {m['pearson_r']:.2f}, n={m['n']}", fontsize=9)
    ax.set_xlabel("Measured VO2max (mL/kg/min)")
    ax.set_ylabel("Predicted")
    return _save(fig, path)


def paired_plot(df: pd.DataFrame, path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(df["t_min"], df["vo2_kg"], "k-", label="VO2 (mL/kg/min)")
    ax.set_ylabel("VO2 (mL/kg/min)")
    ax2 = ax.twinx()
    ax2.plot(df["t_min"], df["rms"], "r-", label="RMS")
    ax2.set_ylabel("RMS (a.u.)", color="r")
    ax.set_xlabel("Minutes into CPET")
    ax.set_title(title, fontsize=9)
    return _save(fig, path)
