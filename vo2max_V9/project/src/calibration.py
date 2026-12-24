"""Two-stage model (Design 1), direct wearable model (Design 2) and the 1-2 parameter RMS/HR -> O2-pulse calibration."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .classes import assign_by_bounds, derive_rms_thresholds, learn_hrr_bounds
from .features import AthleteData, class_point_table
from .models import PerClassLinear

log = logging.getLogger(__name__)


# ============================================================================ lab stage
@dataclass
class LabStage:
    """Per-class equations  VO2max = a_k + b_k * O2pulse_k  learned from lab CPET (METs classes)."""
    eq: PerClassLinear
    points: pd.DataFrame
    hrr_bounds: tuple[float, ...]
    hrr_score: float
    norm: str
    test_ids: list[str]
    x_col: str
    y_col: str


def lab_training_tests(lab_summ: pd.DataFrame, exclude_tests: set[str] | None = None) -> pd.DataFrame:
    s = lab_summ[lab_summ["set"].isin(["cpet_train", "balke"])]
    s = s[s["exclude_reason"].fillna("") == ""]
    if exclude_tests:
        s = s[~s["test_id"].isin(exclude_tests)]
    return s


def fit_lab_stage(lab_win: pd.DataFrame, lab_summ: pd.DataFrame, cfg: dict, exclude_tests: set[str] | None = None,
                  test_ids: list[str] | None = None) -> LabStage:
    """Fit the lab equations on training tests (excluding `exclude_tests` and failed-maximal tests)."""
    c, lc = cfg["classes"], cfg["lab"]
    s = lab_training_tests(lab_summ, exclude_tests)
    if test_ids is not None:
        s = s[s["test_id"].isin(test_ids)]
    absolute = lc["o2pulse_normalisation"] == "absolute"
    x_col, w_col = ("o2pulse_abs", "vo2max_abs") if absolute else ("o2pulse_kg", "vo2max_kg")
    d = lab_win[lab_win["test_id"].isin(s["test_id"])].copy()
    d["cls"] = assign_by_bounds(d["mets"].to_numpy(), c["mets_bounds"])
    pts = class_point_table(d, "test_id", "cls", [x_col], lc["min_windows_per_class"])
    ymap = s.set_index("test_id")["vo2max_ml_min" if absolute else "vo2max_ml_kg_min"]
    pts["y"] = pts["test_id"].map(ymap)
    mc = cfg["model"]
    eq = PerClassLinear(mc["per_class_method"], mc["ridge_alpha"]).fit(pts, "cls", x_col, "y")
    if c["hrr_bounds_method"] == "learn_from_lab":
        hb, hs = learn_hrr_bounds(d, c["mets_bounds"])
    else:
        hb, hs = tuple(c["hrr_bounds_fixed"]), float("nan")
    return LabStage(eq=eq, points=pts, hrr_bounds=hb, hrr_score=hs, norm=lc["o2pulse_normalisation"],
                    test_ids=sorted(s["test_id"]), x_col=x_col, y_col="y")


# ============================================================================ helpers
def athlete_class_table(windows: pd.DataFrame, thr: tuple[float, ...], min_windows: int) -> pd.DataFrame:
    """Per class of one athlete: mean pulse (RMS/HR), n windows, share of time."""
    cls = assign_by_bounds(windows["rms"].to_numpy(), thr)
    d = pd.DataFrame({"cls": cls, "pulse": windows["pulse"].to_numpy()})
    g = d.groupby("cls")["pulse"].agg(["mean", "size"]).rename(columns={"mean": "x", "size": "n"}).reset_index()
    g["share"] = g["n"] / g["n"].sum()
    return g[g["n"] >= min_windows].reset_index(drop=True)


def aggregate(by_class: dict[int, float], n_by_class: dict[int, int]) -> tuple[float, float]:
    """(class-mean, time-weighted mean) of per-class predictions."""
    ks = [k for k, v in by_class.items() if np.isfinite(v)]
    if not ks:
        return np.nan, np.nan
    cm = float(np.mean([by_class[k] for k in ks]))
    tw = float(np.sum([by_class[k] * n_by_class[k] for k in ks]) / np.sum([n_by_class[k] for k in ks]))
    return cm, tw


def solve_calibration(A: np.ndarray, B: np.ndarray, y: np.ndarray, n_params: int) -> tuple[float, float]:
    """Closed-form least squares for  y = A + d + c*B  (n_params=1 -> d=0)."""
    A, B, y = (np.asarray(v, float) for v in (A, B, y))
    ok = np.isfinite(A) & np.isfinite(B) & np.isfinite(y)
    A, B, y = A[ok], B[ok], y[ok]
    if len(y) < 3 or np.sum(B ** 2) == 0:
        return float("nan"), 0.0
    t = y - A
    if n_params == 1:
        return float(np.sum(B * t) / np.sum(B ** 2)), 0.0
    Bm, tm = B.mean(), t.mean()
    sbb = np.sum((B - Bm) ** 2)
    if sbb == 0:
        return float("nan"), 0.0
    c = float(np.sum((B - Bm) * (t - tm)) / sbb)
    return c, float(tm - c * Bm)


P_GRID = np.round(np.arange(0.1, 1.001, 0.05), 3)


def solve_power_calibration(A: np.ndarray, Bfun, y: np.ndarray) -> tuple[float, float]:
    """2-parameter mapping O2pulse_hat = c * pulse**p. For each p on a grid c is closed-form; returns (c, p) with min SSE.

    Bfun(p) -> array of per-athlete sum_k w_k * b_k * x_ik**p (already scaled to label units).
    """
    A, y = np.asarray(A, float), np.asarray(y, float)
    best = (float("nan"), float("nan"), np.inf)
    for p in P_GRID:
        B = np.asarray(Bfun(p), float)
        if len(y) < 3 or np.sum(B ** 2) == 0:
            continue
        c = float(np.sum(B * (y - A)) / np.sum(B ** 2))
        sse = float(np.sum((y - A - c * B) ** 2))
        if sse < best[2]:
            best = (c, float(p), sse)
    return best[0], best[1]


# ============================================================================ design 1
@dataclass
class Design1Model:
    lab: LabStage
    thr: tuple[float, ...]
    thr_info: dict
    calib: dict = field(default_factory=dict)       # (agg, n_params) -> (c, d)
    n_train: int = 0
    cfg: dict = field(default_factory=dict)

    def _scale(self, weight_kg: float | None) -> float:
        return 1.0 / weight_kg if self.lab.norm == "absolute" else 1.0

    def _class_terms(self, windows: pd.DataFrame, weight_kg: float | None) -> pd.DataFrame:
        """Per usable class: intercept a_k and slope-term b_k*x (before calibration), n, share."""
        t = athlete_class_table(windows, self.thr, self.cfg["classes"]["min_windows_per_class"])
        s = self._scale(weight_kg)
        rows = []
        for _, r in t.iterrows():
            k = int(r["cls"])
            if self.lab.eq.usable(k):
                f = self.lab.eq.fits[k]
                rows.append(dict(cls=k, a=f.a * s, bx=f.b * r["x"] * s, n=int(r["n"]), share=r["share"], x=r["x"]))
        return pd.DataFrame(rows, columns=["cls", "a", "bx", "n", "share", "x"])

    def fit_calibration(self, train: list[AthleteData]) -> "Design1Model":
        """Fit the calibration for each aggregation and variant (1 = scale c; 2 = c + offset d; 'pw' = c * pulse**p)
        from the TRAINING athletes' labels only. calib[(agg, variant)] = (c, d, p)."""
        for agg in ("class_mean", "time_weighted"):
            tabs, y = [], []
            for a in train:
                ct = self._class_terms(a.windows, a.weight_kg)
                if ct.empty:
                    continue
                w = np.ones(len(ct)) / len(ct) if agg == "class_mean" else ct["n"].to_numpy() / ct["n"].sum()
                tabs.append((w, ct))
                y.append(a.label)
            A = np.array([float(np.sum(w * ct["a"])) for w, ct in tabs])
            B = np.array([float(np.sum(w * ct["bx"])) for w, ct in tabs])
            y = np.array(y)
            for npar in (1, 2):
                c, d = solve_calibration(A, B, y, npar)
                self.calib[(agg, npar)] = (c, d, 1.0)
            # power variant: bx(p) = b_k * s * x**p  ==  bx * x**(p-1)
            def Bfun(p, tabs=tabs):
                return [float(np.sum(w * ct["bx"] * ct["x"] ** (p - 1.0))) for w, ct in tabs]
            c, p = solve_power_calibration(A, Bfun, y)
            self.calib[(agg, "pw")] = (c, 0.0, p)
        self.n_train = len(train)
        return self

    def predict(self, windows: pd.DataFrame, weight_kg: float | None = None) -> dict:
        """Athlete-level predictions for every (aggregation, variant) + per-class values (variant given by model.calibration_params)."""
        ct = self._class_terms(windows, weight_kg)
        out: dict = {"n_by_class": {int(r.cls): int(r.n) for r in ct.itertuples()},
                     "share": {int(r.cls): float(r.share) for r in ct.itertuples()}, "by_class": {}}
        variants = (1, 2, "pw")
        if ct.empty:
            for agg in ("class_mean", "time_weighted"):
                for v in variants:
                    out[f"{agg}_p{v}"] = np.nan
            return out
        for agg in ("class_mean", "time_weighted"):
            w = np.ones(len(ct)) / len(ct) if agg == "class_mean" else ct["n"].to_numpy() / ct["n"].sum()
            for v in variants:
                c, d, p = self.calib[(agg, v)]
                bx = ct["bx"] * ct["x"] ** (p - 1.0)
                out[f"{agg}_p{v}"] = float(np.sum(w * ct["a"]) + d + c * np.sum(w * bx)) if np.isfinite(c) else np.nan
        v = self.cfg["model"]["calibration_params"]
        c, d, p = self.calib[("class_mean", v)]
        for r in ct.itertuples():
            out["by_class"][int(r.cls)] = float(r.a + d + c * r.bx * r.x ** (p - 1.0)) if np.isfinite(c) else np.nan
        return out

    def window_predict(self, windows: pd.DataFrame, weight_kg: float | None, agg: str, npar: int) -> np.ndarray:
        """Per-window VO2max estimate from the equation of each window's class (NaN if class unusable)."""
        c, d, p = self.calib[(agg, npar)]
        cls = assign_by_bounds(windows["rms"].to_numpy(), self.thr)
        s = self._scale(weight_kg)
        pred = np.full(len(windows), np.nan)
        for k, f in self.lab.eq.fits.items():
            m = cls == k
            if f.ok and m.any():
                pred[m] = (f.a + f.b * c * windows["pulse"].to_numpy()[m] ** p) * s + d
        return pred

    def params(self) -> dict:
        return dict(thresholds=list(self.thr), thr_info=self.thr_info, hrr_bounds=list(self.lab.hrr_bounds),
                    lab_equations=self.lab.eq.to_dict(), lab_norm=self.lab.norm, n_lab_tests=len(self.lab.test_ids),
                    calibration={f"{k[0]}|p{k[1]}": dict(c=v[0], d=v[1], p=v[2]) for k, v in self.calib.items()}, n_train_athletes=self.n_train)


def fit_design1(train: list[AthleteData], lab_win: pd.DataFrame, lab_summ: pd.DataFrame, cfg: dict,
                rng: np.random.Generator, exclude_tests: set[str] | None = None) -> Design1Model:
    """Everything is learned from `train` athletes and non-excluded lab tests only."""
    lab = fit_lab_stage(lab_win, lab_summ, cfg, exclude_tests)
    tw = pd.concat([a.windows[["rms", "hrr_frac"]] for a in train], ignore_index=True)
    thr, info = derive_rms_thresholds(tw, lab.hrr_bounds, cfg, rng)
    m = Design1Model(lab=lab, thr=thr, thr_info=info, cfg=cfg)
    return m.fit_calibration(train)


# ============================================================================ design 2
@dataclass
class Design2Model:
    thr: tuple[float, ...]
    thr_info: dict
    eq: PerClassLinear
    points: pd.DataFrame
    cfg: dict

    def predict(self, windows: pd.DataFrame) -> dict:
        t = athlete_class_table(windows, self.thr, self.cfg["classes"]["min_windows_per_class"])
        by, n, share = {}, {}, {}
        for r in t.itertuples():
            k = int(r.cls)
            if self.eq.usable(k):
                by[k] = float(self.eq.predict(np.array([r.x]), k)[0])
                n[k], share[k] = int(r.n), float(r.share)
        cm, tw = aggregate(by, n)
        return dict(class_mean=cm, time_weighted=tw, by_class=by, n_by_class=n, share=share)

    def window_predict(self, windows: pd.DataFrame) -> np.ndarray:
        cls = assign_by_bounds(windows["rms"].to_numpy(), self.thr)
        pred = np.full(len(windows), np.nan)
        for k in self.eq.fits:
            m = cls == k
            if self.eq.usable(k) and m.any():
                pred[m] = self.eq.predict(windows["pulse"].to_numpy()[m], k)
        return pred

    def params(self) -> dict:
        return dict(thresholds=list(self.thr), thr_info=self.thr_info, equations=self.eq.to_dict())


def fit_design2(train: list[AthleteData], hrr_bounds: tuple[float, ...], cfg: dict, rng: np.random.Generator,
                thr: tuple[float, ...] | None = None, thr_info: dict | None = None) -> Design2Model:
    """Per-class VO2max = a + b * (RMS/HR) learned directly on the training athletes."""
    if thr is None:
        tw = pd.concat([a.windows[["rms", "hrr_frac"]] for a in train], ignore_index=True)
        thr, thr_info = derive_rms_thresholds(tw, hrr_bounds, cfg, rng)
    rows = []
    for a in train:
        t = athlete_class_table(a.windows, thr, cfg["classes"]["min_windows_per_class"])
        for r in t.itertuples():
            rows.append(dict(person=a.person, cls=int(r.cls), x=r.x, y=a.label, n=int(r.n)))
    pts = pd.DataFrame(rows, columns=["person", "cls", "x", "y", "n"])
    mc = cfg["model"]
    eq = PerClassLinear(mc["per_class_method"], mc["ridge_alpha"]).fit(pts, "cls", "x", "y")
    return Design2Model(thr=thr, thr_info=thr_info or {}, eq=eq, points=pts, cfg=cfg)


# ============================================================================ (de)serialisation
def design1_from_params(p: dict, cfg: dict) -> Design1Model:
    """Rebuild a saved Design 1 model (models/wearable_model.json)."""
    eq = PerClassLinear.from_dict(p["lab_equations"], cfg["model"]["per_class_method"])
    lab = LabStage(eq=eq, points=pd.DataFrame(), hrr_bounds=tuple(p["hrr_bounds"]), hrr_score=float("nan"), norm=p["lab_norm"],
                   test_ids=[], x_col="o2pulse_abs" if p["lab_norm"] == "absolute" else "o2pulse_kg", y_col="y")
    m = Design1Model(lab=lab, thr=tuple(p["thresholds"]), thr_info=p.get("thr_info", {}), cfg=cfg, n_train=p.get("n_train_athletes", 0))
    for k, v in p["calibration"].items():
        agg, var = k.split("|p")
        m.calib[(agg, int(var) if var.isdigit() else var)] = (v["c"], v["d"], v["p"])
    return m


def design2_from_params(p: dict, cfg: dict) -> Design2Model:
    return Design2Model(thr=tuple(p["thresholds"]), thr_info=p.get("thr_info", {}),
                        eq=PerClassLinear.from_dict(p["equations"], cfg["model"]["per_class_method"]), points=pd.DataFrame(), cfg=cfg)


# ============================================================================ paired-data diagnostic
def paired_diagnostic(cfg: dict, lab_summ: pd.DataFrame) -> tuple[list[dict], list[pd.DataFrame]]:
    """Find CPET tests that were recorded while the athlete wore the wearable (>=80 % of the test covered) and relate RMS to VO2.

    This is a DIAGNOSTIC (n tests is tiny); nothing here feeds the trained models. Returns (summary dicts, aligned 10-s tables).
    """
    import datetime as dt

    from scipy import stats as st

    from .config import data_path
    from .io_cpet import read_cpet, to_1s_grid, vo2_kg_series
    from .io_wearable import discover_athletes, load_athlete
    from .utils import name_match

    folders = discover_athletes(data_path(cfg, "wearable"))
    raw_cache: dict = {}
    summaries, tables = [], []
    for _, r in lab_summ.iterrows():
        if "file" not in r or not isinstance(r["file"], str):
            continue
        for f in folders:
            if name_match(f.name, r["test_id"]) != "full":
                continue
            folder = {"cpet_train": "cpet_train", "balke": "balke", "holdout": "holdout"}[r["set"]]
            test = read_cpet(data_path(cfg, folder) / r["file"], cfg)
            try:
                d = dt.datetime.strptime(str(test.meta["Test date"]), "%d-%m-%Y")
                tt = test.meta["Test Time"]
                start = d + dt.timedelta(hours=tt.hour, minutes=tt.minute, seconds=tt.second) - dt.timedelta(hours=5, minutes=30)
            except Exception:  # noqa: BLE001
                continue
            s0 = (start - dt.datetime(1970, 1, 1)).total_seconds()
            dur = float(test.df["t_s"].max())
            if f.name not in raw_cache:
                raw_cache[f.name] = load_athlete(f, cfg)
            raw = raw_cache[f.name]
            a = raw.accel[(raw.accel["t"] >= s0) & (raw.accel["t"] <= s0 + dur)]
            h = raw.hr[(raw.hr["t"] >= s0) & (raw.hr["t"] <= s0 + dur)]
            cov = min(len(a) * 3.0, dur) / dur if dur else 0.0
            if cov < 0.8 or len(h) < 50:
                continue
            df = test.df.copy()
            df["vo2_kg_use"] = vo2_kg_series(test, cfg)
            g = to_1s_grid(df, ["vo2_kg_use", "hr"])
            g["bin"] = (g["t_s"] // 10) * 10
            lab10 = g.groupby("bin")[["vo2_kg_use", "hr"]].mean().rename(columns={"hr": "hr_lab"})
            a10 = a.assign(bin=((a["t"] - s0) // 10) * 10).groupby("bin")["value"].mean().rename("rms")
            h10 = h.assign(bin=((h["t"] - s0) // 10) * 10).groupby("bin")["value"].mean().rename("hr_wear")
            j = pd.concat([lab10, a10, h10], axis=1).dropna()
            j = j[j["hr_wear"] > 0]
            j["vo2_kg"] = j["vo2_kg_use"]
            j["t_min"] = j.index / 60.0
            j["pulse"] = j["rms"] / j["hr_wear"]
            j["o2pulse_kg"] = j["vo2_kg"] / j["hr_wear"]
            j["mets"] = j["vo2_kg"] / 3.5
            pr = st.pearsonr(j["rms"], j["vo2_kg"])[0]
            sp = st.spearmanr(j["rms"], j["vo2_kg"])[0]
            pp = st.pearsonr(j["pulse"], j["o2pulse_kg"])[0]
            c0 = float((j["pulse"] * j["o2pulse_kg"]).sum() / (j["pulse"] ** 2).sum())
            fit = c0 * j["pulse"]
            r2 = 1 - ((j["o2pulse_kg"] - fit) ** 2).sum() / ((j["o2pulse_kg"] - j["o2pulse_kg"].mean()) ** 2).sum()
            hi = j[j["mets"] >= 9]
            summaries.append(dict(person=f.name, test=r["test_id"], coverage=cov, n_bins=len(j), pearson_rms_vo2=pr, spearman_rms_vo2=sp,
                                  pearson_pulse_o2pulse=pp, c_through_origin=c0, r2_through_origin=float(r2),
                                  rms_median_below_9mets=float(j[j["mets"] < 9]["rms"].median()),
                                  rms_median_at_or_above_9mets=float(hi["rms"].median()) if len(hi) else np.nan,
                                  rms_cv_at_or_above_9mets=float(hi["rms"].std() / hi["rms"].mean()) if len(hi) > 3 else np.nan,
                                  vo2_range_at_or_above_9mets=f"{hi['vo2_kg'].min():.0f}-{hi['vo2_kg'].max():.0f}" if len(hi) else ""))
            tables.append(j.reset_index().assign(person=f.name, test=r["test_id"]))
    return summaries, tables
