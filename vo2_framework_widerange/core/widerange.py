"""WIDE-RANGE VO2 / VO2max model.   Input: heart rate + age, sex, height, weight.   Output: VO2(t) and VO2max.

Why this exists
---------------
The sprint model was trained on 11 sprinters (VO2max 44-67).  Pooling the 56 Balke-protocol tests that sit in
data/sprint/'Balke protocol datasets' (VO2max 23-62, men AND women, 17-44 y) plus optional public data gives a model
that sees the whole fitness range.  See README_WIDERANGE.md for the numbers and for what limits the accuracy.

Pipeline
--------
 1. VO2(t)   features from the HR trace (+ resting-HR / %HR-reserve / BMI) -> ExtraTrees  -> VO2 ml/kg/min
 2. VO2max   ridge on age, sex, BMI  (HR-derived person features are tried automatically and adopted only if they
             lower grouped-CV RMSE by >= 5 %)
 3. ANCHOR   optional: if the person's measured VO2max is known, a second model (target = VO2 / VO2max) is used.
             This removes the biggest error source (between-person fitness differences).
Protocol: grouped CV on the development persons (never splits one person) -> fit on all development persons -> ONE
look at the untouched test persons -> final refit on everything (the shipped model).
"""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import config
from core import io_utils as io
from core.features import FEATURES as OLD_FEATURES
from core.features import HR_FEATURES, PROFILE_COLS, session_features, tanaka_hrmax, to_grid
from core.metrics import regression_metrics

NAME = "widerange"
EXTRA_FEATURES = ["bmi", "hr_rest", "hr_max_ref", "hrr_frac", "hr_above_rest", "hr_x_rest"]
WIDE_FEATURES = HR_FEATURES + ["hr_frac"] + PROFILE_COLS + EXTRA_FEATURES
BANDS = [(0, 15), (15, 30), (30, 45), (45, 80)]
HOLDOUT_COHORTS = {"holdout_400m"}            # whole cohort is TEST (as in your sprint project)
ALL_DEV_COHORTS = {"cpet_train"}              # whole cohort is always development (your original sprint training folder)
STRIDE_TEST_COHORT_EVERY = 5                  # every 5th person (sorted by VO2max) of the other lab cohorts is TEST
VO2MAX_ADOPT_GAIN = 0.05                      # HR-derived VO2max features adopted only if CV RMSE improves by >= 5 %
MODEL_PATH = config.MODELS_DIR / NAME / "model.joblib"


# ====================================================================================== features
def estimate_rest_hr(hr_s15) -> float:
    """Lowest sustained HR of the analysed session (3rd percentile of the 15 s smoothed HR).  Same definition in the lab
    and on the wearable, because lab tests also start with the athlete standing/sitting on the treadmill."""
    v = np.asarray(hr_s15, float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, 3)) if len(v) else np.nan


def wide_features(hr, profile, hr_rest=None, hr_max=None) -> pd.DataFrame:
    """hr: 3-second grid HR (pd.Series).  profile: age, sex(1=M), weight, height.  Returns one row per grid point."""
    f = session_features(hr, profile)
    s15 = f["hr_s15"]
    rest = float(hr_rest) if hr_rest else estimate_rest_hr(s15)
    hrmax = float(hr_max) if hr_max else tanaka_hrmax(profile["age"])
    f["bmi"] = float(profile["weight"]) / (float(profile["height"]) / 100.0) ** 2
    f["hr_rest"] = rest
    f["hr_max_ref"] = hrmax
    f["hrr_frac"] = ((s15 - rest) / max(hrmax - rest, 20.0)).clip(-0.2, 1.3)
    f["hr_above_rest"] = s15 - rest
    f["hr_x_rest"] = s15 / rest
    return f[WIDE_FEATURES]


def clean_target(vo2, vo2max_label=None) -> pd.Series:
    """Breath-by-breath VO2 has spikes (up to +25 ml/kg/min in a few files).  Hampel filter (27 s window), cap at 1.08 x the
    test's own VO2max, then 15 s smoothing.  Used for TRAINING and for the main scores; scores against the raw smoothed
    target are reported as well."""
    s = pd.Series(np.asarray(vo2, float))
    med = s.rolling(9, center=True, min_periods=3).median()
    mad = (s - med).abs().rolling(9, center=True, min_periods=3).median() * 1.4826
    out = (s - med).abs() > 3.5 * np.maximum(mad, 1.5)
    s = s.mask(out, med)
    if vo2max_label is not None and np.isfinite(vo2max_label):
        s = s.clip(upper=1.08 * float(vo2max_label))
    return s.rolling(5, min_periods=1, center=True).mean()


def person_key(x) -> str:
    return f"{x.athlete}|{round(x.height)}"


def lab_frame(tests) -> pd.DataFrame:
    out = []
    for x in tests:
        g = to_grid(x.df.t, {"hr": x.df.hr, "vo2": x.df.vo2_kg})
        if len(g) < 60:
            continue
        prof = dict(age=x.age, sex=x.sex, weight=x.weight, height=x.height)
        f = wide_features(g["hr"], prof)
        f["y"] = clean_target(g["vo2"].values, x.vo2max_label).values
        f["y_raw"] = pd.Series(g["vo2"].values).rolling(5, min_periods=1, center=True).mean().values
        f["t"], f["grp"], f["file"] = g["t"].values, person_key(x), x.file
        f["cohort"] = getattr(x, "cohort", "lab")
        f["vo2max"] = x.vo2max_label
        f["hr_max_obs"] = float(np.nanpercentile(x.df.hr, 99.5))
        out.append(f)
    F = pd.concat(out, ignore_index=True)
    return F.dropna(subset=WIDE_FEATURES + ["y"]).reset_index(drop=True)


# ====================================================================================== data loading / split
def lab_sources(extra_dirs=()):
    root = config.DATA_DIR / "sprint"
    d = {"cpet_train": root / "cpet_train", "holdout_400m": root / "holdout_400m",
         "balke": root / "Balke protocol datasets"}
    for e in extra_dirs:                       # any additional folder of CPET xlsx files you add
        d[Path(e).name] = Path(e)
    wide = config.DATA_DIR / NAME / "extra_lab"
    if wide.exists():
        d["extra_lab"] = wide
    return d


def load_all_tests(public_dir=None, sex1_is=None, extra_dirs=(), verbose=True):
    tests = []
    for cohort, p in lab_sources(extra_dirs).items():
        if Path(p).exists():
            ts = io.read_cpet_folder(p)
            for x in ts:
                x.cohort = cohort
            tests += ts
            if verbose:
                print(f"[data] {cohort:14s} {len(ts):3d} lab tests from {p}")
    if public_dir and Path(public_dir).exists():
        from core import public_data
        ts = public_data.read_physionet_treadmill(public_dir, sex1_is=sex1_is, verbose=verbose)
        tests += ts
    return tests


def assign_split(tests) -> dict:
    """person -> 'test' | 'dev'.  Deterministic (no randomness): the same persons are held out every run."""
    persons = {}
    for x in tests:
        persons.setdefault(person_key(x), []).append(x)
    split = {}
    by_cohort = {}
    for k, ts in persons.items():
        by_cohort.setdefault(ts[0].cohort, []).append((k, float(np.mean([t.vo2max_label for t in ts]))))
    for cohort, lst in by_cohort.items():
        if cohort in HOLDOUT_COHORTS:
            for k, _ in lst:
                split[k] = "test"
        elif cohort in ALL_DEV_COHORTS:
            for k, _ in lst:
                split[k] = "dev"
        elif cohort.startswith("public"):
            for k, _ in lst:                                        # ~10 % of public persons, by hash
                split[k] = "test" if int(hashlib.md5(k.encode()).hexdigest(), 16) % 10 == 0 else "dev"
        else:
            for i, (k, _) in enumerate(sorted(lst, key=lambda z: z[1])):
                split[k] = "test" if i % STRIDE_TEST_COHORT_EVERY == 2 else "dev"
    return split


# ====================================================================================== models + CV
def make_estimator(name, n_trees=300):
    if name == "et":
        return ExtraTreesRegressor(n_trees, min_samples_leaf=20, max_features=0.6, n_jobs=-1, random_state=config.RANDOM_STATE)
    if name == "hgb":
        return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=250, min_samples_leaf=40,
                                             l2_regularization=1.0, random_state=config.RANDOM_STATE)
    if name == "ridge_hr":
        from sklearn.compose import ColumnTransformer
        sel = ColumnTransformer([("c", "passthrough", ["hrr_frac", "hr_slope", "bmi", "sex", "age"])], remainder="drop")
        return make_pipeline(sel, StandardScaler(), PolynomialFeatures(2), RidgeCV(np.logspace(-1, 4, 12)))
    raise ValueError(name)


def fold_ids(groups, k, seed=0):
    g = np.array(sorted(pd.unique(groups)))
    np.random.RandomState(seed).shuffle(g)
    m = {p: i % k for i, p in enumerate(g)}
    return np.array([m[p] for p in groups])


def thin(F, max_tests=150, stride=3):
    """Speed: with > max_tests tests (public data) fit on every `stride`-th 3 s point (neighbouring points are redundant)."""
    return F.iloc[::stride] if F["file"].nunique() > max_tests else F


def weights(F, own_weight):
    if own_weight == 1.0 or not F["cohort"].str.startswith("public").any():
        return None
    return np.where(F["cohort"].str.startswith("public"), 1.0, own_weight)


def cv_predict(F, name, cols, target="y", k=10, n_trees=120, own_weight=1.0, scale_by=None):
    fid = fold_ids(F["grp"].values, k)
    pred = np.zeros(len(F))
    for i in range(k):
        tr, te = fid != i, fid == i
        Ftr = thin(F[tr])
        y = Ftr[target] / Ftr[scale_by] if scale_by else Ftr[target]
        m = make_estimator(name, n_trees)
        w = weights(Ftr, own_weight)
        if w is not None and name == "et":
            m.fit(Ftr[cols], y, sample_weight=w)
        else:
            m.fit(Ftr[cols], y)
        p = m.predict(F.loc[te, cols])
        pred[te] = p * F.loc[te, scale_by].values if scale_by else p
    return pred


def band_table(y, p):
    out = {}
    y, p = np.asarray(y), np.asarray(p)
    for lo, hi in BANDS:
        m = (y >= lo) & (y < hi)
        if m.sum() > 20:
            e = p[m] - y[m]
            out[f"{lo}-{hi}"] = dict(n=int(m.sum()), RMSE=round(float(np.sqrt((e ** 2).mean())), 2), bias=round(float(e.mean()), 2))
    return out


def score(F, p, label=""):
    d = {"vs_clean_target": regression_metrics(F["y"], p), "vs_raw_target": regression_metrics(F["y_raw"], p),
         "by_VO2_band": band_table(F["y"], p)}
    if "cohort" in F:
        d["by_cohort"] = {c: regression_metrics(F.loc[F["cohort"] == c, "y"], p[(F["cohort"] == c).values])
                          for c in F["cohort"].unique() if (F["cohort"] == c).sum() > 200}
    return d


# ====================================================================================== VO2max stage
VO2MAX_SETS = {"profile": ["age", "sex", "bmi"], "profile+rest": ["age", "sex", "bmi", "hr_rest"],
               "profile+curve": ["age", "sex", "bmi", "e3"]}


def person_table(F, curve_pred):
    G = F.assign(pred=curve_pred)
    P = G.groupby("file").agg(grp=("grp", "first"), cohort=("cohort", "first"), vo2max=("vo2max", "first"),
                              age=("age", "first"), sex=("sex", "first"), bmi=("bmi", "first"),
                              hr_rest=("hr_rest", "first"), hr_max_ref=("hr_max_ref", "first"),
                              peak_frac=("hr_s15", lambda s: float(s.quantile(0.995))),
                              e3=("pred", lambda s: float(s.rolling(10, min_periods=5).mean().max()))).reset_index()
    P["peak_frac"] = P["peak_frac"] / P["hr_max_ref"]
    return P


def _ridge():
    return make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 20)))


def vo2max_cv(P, cols, k=12):
    fid = fold_ids(P["grp"].values, k, seed=1)
    pr = np.zeros(len(P))
    for i in range(k):
        tr, te = fid != i, fid == i
        pr[te] = _ridge().fit(P.loc[tr, cols], P.loc[tr, "vo2max"]).predict(P.loc[te, cols])
    return pr


def select_vo2max_model(P):
    rep, rm = {}, {}
    for name, cols in VO2MAX_SETS.items():
        p = vo2max_cv(P, cols)
        rep[name] = regression_metrics(P["vo2max"], p)
        rm[name] = rep[name]["RMSE"]
    chosen = "profile"
    best = min((n for n in rm if n != "profile"), key=lambda n: rm[n])
    if rm[best] <= (1 - VO2MAX_ADOPT_GAIN) * rm["profile"]:
        chosen = best
    rep["mean_only_RMSE"] = round(float(P["vo2max"].std()), 2)
    return chosen, rep


# ====================================================================================== the model object
class WideModel:
    def __init__(self):
        self.model = None            # VO2(t) ml/kg/min
        self.anchor_model = None     # VO2(t)/VO2max   (used when the person's VO2max is known)
        self.vo2max_models = {}      # name -> fitted ridge
        self.vo2max_choice = "profile"
        self.vo2max_band = 7.5
        self.report = {}
        self.vo2_floor = 2.0

    # ---------------------------------------------------------------- prediction
    def _grid_predict(self, t, hr, profile, hr_rest, hr_max, vo2max_known):
        g = to_grid(t, {"hr": hr})
        feats = wide_features(g["hr"], profile, hr_rest, hr_max)
        ok = feats.notna().all(axis=1).values
        raw = np.full(len(feats), np.nan)
        if ok.any():
            if vo2max_known and self.anchor_model is not None:
                raw[ok] = self.anchor_model.predict(feats[ok]) * float(vo2max_known)
            else:
                raw[ok] = self.model.predict(feats[ok])
        vo2 = pd.Series(raw).rolling(5, min_periods=1, center=True).mean().clip(lower=self.vo2_floor).values
        return g, feats, vo2

    def predict_vo2max(self, profile, curve=None, peak_frac=None, hr_rest=None):
        """VO2max estimate (ml/kg/min) without any exercise test, from age/sex/BMI (+ HR-derived features if adopted)."""
        bmi = float(profile["weight"]) / (float(profile["height"]) / 100.0) ** 2
        row = dict(age=float(profile["age"]), sex=float(profile["sex"]), bmi=bmi, hr_rest=hr_rest, e3=curve)
        name = self.vo2max_choice
        if name == "profile+curve" and not (curve is not None and peak_frac is not None and peak_frac >= 0.92):
            name = "profile"                      # curve peak only meaningful when the data contain a near-maximal effort
        if name == "profile+rest" and not hr_rest:
            name = "profile"
        cols = VO2MAX_SETS[name]
        X = pd.DataFrame([{c: row[c] for c in cols}])
        return float(self.vo2max_models[name].predict(X)[0]), name

    def predict_sessions(self, sessions, profile, hr_max=None, rest_hr=None, vo2max_known=None):
        """sessions: list of DataFrames with columns timestamp (datetime64), hr.  Returns (tables, summary dict)."""
        profile = dict(profile)
        profile["sex"] = 1 if str(profile["sex"]).strip().upper()[:1] in ("M", "1") else 0
        tables, curves, peaks = [], [], []
        for s in sessions:
            t = (s["timestamp"] - s["timestamp"].iloc[0]).dt.total_seconds().values
            g, feats, vo2 = self._grid_predict(t, s["hr"].values, profile, rest_hr, hr_max, vo2max_known)
            tab = pd.DataFrame({"timestamp": s["timestamp"].iloc[0] + pd.to_timedelta(g["t"], unit="s"),
                                "hr_bpm": g["hr"].round(1), "vo2_ml_kg_min": np.round(vo2, 2),
                                "vo2_l_min": np.round(vo2 * profile["weight"] / 1000.0, 3)})
            tables.append(tab)
            curves.append(vo2[np.isfinite(vo2)])
            peaks.append(float(np.nanpercentile(g["hr"], 99.5)) / float(feats["hr_max_ref"].iloc[0]))
        full = np.concatenate([c for c in curves if len(c)]) if curves else np.array([])
        e3 = max(float(pd.Series(c).rolling(10, min_periods=5).mean().max()) for c in curves if len(c) > 5)
        hr_rest_used = rest_hr or float(np.nanmedian([estimate_rest_hr(
            pd.Series(t_["hr_bpm"]).rolling(5, min_periods=1).mean()) for t_ in tables]))
        if vo2max_known:
            vo2max, how, band = float(vo2max_known), "measured value supplied (anchored mode)", 0.0
        else:
            vo2max, name = self.predict_vo2max(profile, e3, max(peaks), hr_rest_used)
            how, band = f"model: {name}", self.vo2max_band
        for tab in tables:
            tab["pct_of_vo2max"] = np.round(100 * tab["vo2_ml_kg_min"] / vo2max, 1)
        summ = dict(vo2max_est_ml_kg_min=round(vo2max, 1), vo2max_low=round(vo2max - band, 1), vo2max_high=round(vo2max + band, 1),
                    vo2max_source=how, peak_vo2_30s_in_data=round(e3, 1), mean_vo2=round(float(np.mean(full)), 1),
                    hr_rest_used=round(hr_rest_used, 1), peak_hr_fraction_of_hrmax=round(max(peaks), 2),
                    hr_max_ref=round(float(hr_max or tanaka_hrmax(profile["age"])), 1),
                    vo2_curve_mode="anchored (VO2/VO2max model)" if (vo2max_known and self.anchor_model is not None) else "HR + profile model")
        return tables, summ

    # ---------------------------------------------------------------- IO helpers
    def predict_athlete(self, name, sessions, profile, out_root=None, plots=False, **kw):
        out_dir = Path(out_root or config.OUTPUT_DIR) / re_safe(name)
        out_dir.mkdir(parents=True, exist_ok=True)
        tables, summ = self.predict_sessions(sessions, profile, **kw)
        for s, tab in zip(sessions, tables):
            sid = pd.Timestamp(s["timestamp"].iloc[0]).strftime("%Y%m%d_%H%M")
            tab.to_csv(out_dir / f"{re_safe(name)}_{sid}_vo2_predictions.csv", index=False)
            if plots:
                _plot_session(tab, out_dir / f"{re_safe(name)}_{sid}.png", name)
        full = pd.concat(tables)
        row = dict(athlete=name, n_sessions=len(sessions), hours_recorded=round(len(full) * config.GRID_S / 3600, 2), **summ)
        pd.DataFrame([row]).to_csv(out_dir / f"{re_safe(name)}_summary.csv", index=False)
        return row, out_dir

    def evaluate_lab_tests(self, tests, use_measured_vo2max=False):
        """Score on NEW labelled lab/CPET data (same readers as training)."""
        F = lab_frame(tests)
        F["pred"] = self.model.predict(F[WIDE_FEATURES])
        res = {"vo2_curve": score(F, F["pred"].values)}
        if self.anchor_model is not None:
            F["pred_anchor"] = self.anchor_model.predict(F[WIDE_FEATURES]) * F["vo2max"]
            res["vo2_curve_if_vo2max_known"] = score(F, F["pred_anchor"].values)
        rows = []
        for f, g in F.groupby("file", sort=False):
            x = next(t for t in tests if t.file == f)
            est, _ = self.predict_vo2max(dict(age=x.age, sex=x.sex, weight=x.weight, height=x.height))
            rows.append(dict(athlete=x.athlete, file=f, vo2max_true=x.vo2max_label, vo2max_est=round(est, 1)))
        T = pd.DataFrame(rows)
        res["vo2max"] = regression_metrics(T["vo2max_true"], T["vo2max_est"])
        return res, F, T

    def save(self, path=MODEL_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)


def re_safe(s):
    import re
    return re.sub(r"[^\w\-. ]+", "_", str(s)).strip().replace(" ", "_")


def load_wide_model(path=MODEL_PATH) -> WideModel:
    if not Path(path).exists():
        raise SystemExit(f"No wide-range model at {path}. Run:  python main.py wide-train")
    return joblib.load(path)


def _plot_session(tab, path, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax[0].plot(tab["timestamp"], tab["hr_bpm"], color="k", lw=0.8)
    ax[0].set_ylabel("HR (bpm)")
    ax[0].set_title(f"{name} - {tab['timestamp'].iloc[0]:%Y-%m-%d %H:%M}")
    ax[1].plot(tab["timestamp"], tab["vo2_ml_kg_min"], color="#c0392b", lw=1)
    ax[1].set_ylabel("VO2 (ml/kg/min)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ====================================================================================== HR-only input reader
_AL = {"timestamp": ["timestamp", "time", "datetime", "date_time", "t"],
       "hr": ["hr", "heart_rate", "heartrate", "bpm", "value_hr", "value"],
       "session_id": ["session_id", "session"]}


def read_hr_csv(path) -> list:
    """csv with timestamp (datetime OR seconds from start) and hr  [+ optional session_id]  ->  list of session DataFrames."""
    d = pd.read_csv(path)
    low = {c.lower().strip(): c for c in d.columns}
    pick = lambda k: next((low[a] for a in _AL[k] if a in low), None)
    ct, ch, cs = pick("timestamp"), pick("hr"), pick("session_id")
    if not ct or not ch:
        raise ValueError(f"{path}: need a timestamp column and an hr column. Found: {list(d.columns)}")
    ts = d[ct]
    ts = (pd.Timestamp("2000-01-01", tz="UTC") + pd.to_timedelta(ts, unit="s")) if pd.api.types.is_numeric_dtype(ts) \
        else pd.to_datetime(ts, utc=True)
    out = pd.DataFrame({"timestamp": ts, "hr": pd.to_numeric(d[ch], errors="coerce"),
                        "session_id": d[cs] if cs else Path(path).stem}).dropna(subset=["hr"])
    out = out[(out.hr > 30) & (out.hr < 230)]
    return [g.sort_values("timestamp").reset_index(drop=True)[["timestamp", "hr"]]
            for _, g in out.groupby("session_id") if len(g) > 20]


# ====================================================================================== TRAIN
def train(public_dir=None, sex1_is=None, n_trees=300, cv_trees=120, own_weight=None, final_refit=True,
          extra_dirs=(), out_dir=None, verbose=True):
    log = print if verbose else (lambda *a, **k: None)
    out_dir = Path(out_dir or MODEL_PATH.parent)
    rep_dir = out_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    tests = load_all_tests(public_dir, sex1_is, extra_dirs, verbose)
    if len(tests) < 20:
        raise SystemExit("Fewer than 20 lab tests found - check the data/ folder layout (see README_WIDERANGE.md).")
    has_pub = any(getattr(t, "cohort", "").startswith("public") for t in tests)
    own_weight = own_weight if own_weight is not None else (3.0 if has_pub else 1.0)
    split = assign_split(tests)
    F = lab_frame(tests)
    F["split"] = F["grp"].map(split)
    dev, tst = F[F["split"] == "dev"].reset_index(drop=True), F[F["split"] == "test"].reset_index(drop=True)
    log(f"[split] tests: {F['file'].nunique()}  persons: {F['grp'].nunique()}   dev persons {dev['grp'].nunique()} / "
        f"test persons {tst['grp'].nunique()}   VO2max range dev {dev['vo2max'].min():.0f}-{dev['vo2max'].max():.0f}, "
        f"test {tst['vo2max'].min():.0f}-{tst['vo2max'].max():.0f}")
    rep = {"n_tests": int(F["file"].nunique()), "n_persons": int(F["grp"].nunique()), "public_data_used": has_pub,
           "own_data_weight": own_weight,
           "dev": dict(persons=int(dev["grp"].nunique()), tests=int(dev["file"].nunique())),
           "test": dict(persons=int(tst["grp"].nunique()), tests=int(tst["file"].nunique()),
                        persons_list=sorted(tst["grp"].unique().tolist()))}

    # ---- 1) VALIDATION: grouped CV on development persons, candidate models
    cands = {"et": WIDE_FEATURES, "hgb": WIDE_FEATURES, "ridge_hr": WIDE_FEATURES}
    cv_rep, cv_preds = {}, {}
    for name, cols in cands.items():
        cv_preds[name] = cv_predict(dev, name, cols, n_trees=cv_trees, own_weight=own_weight)
        cv_rep[name] = score(dev, cv_preds[name])
        log(f"[CV] {name:9s} {cv_rep[name]['vs_clean_target']}")
    cv_preds["et_old_features"] = cv_predict(dev, "et", OLD_FEATURES, n_trees=cv_trees, own_weight=own_weight)
    cv_rep["et_old_features (baseline = sprint-project features)"] = score(dev, cv_preds["et_old_features"])
    log(f"[CV] et_old_features {cv_rep['et_old_features (baseline = sprint-project features)']['vs_clean_target']}")
    best = min(cands, key=lambda n: cv_rep[n]["vs_clean_target"]["RMSE"])
    rep["validation_grouped_CV_dev"] = cv_rep
    rep["chosen_model"] = best
    log(f"[CV] chosen: {best}")

    # ---- anchored model (VO2 / VO2max) CV
    cv_anchor = cv_predict(dev, "et", WIDE_FEATURES, target="y", scale_by="vo2max", n_trees=cv_trees, own_weight=own_weight)
    rep["validation_anchored_if_VO2max_known"] = score(dev, cv_anchor)
    log(f"[CV] anchored (VO2max known) {rep['validation_anchored_if_VO2max_known']['vs_clean_target']}")

    # ---- 2) VO2max stage selection (person level, grouped CV)
    P_dev = person_table(dev, cv_preds[best])
    choice, vm_rep = select_vo2max_model(P_dev)
    rep["vo2max_validation_dev"] = vm_rep
    rep["vo2max_choice"] = choice
    log(f"[VO2max CV] {({k: v['RMSE'] for k, v in vm_rep.items() if isinstance(v, dict)})}  mean-only SD {vm_rep['mean_only_RMSE']}  -> {choice}")

    # ---- 3) ONE look at the untouched test persons (models fitted on dev only)
    def fit_et(Fx, cols, target="y", scale_by=None, trees=n_trees):
        Fx = thin(Fx)
        m = make_estimator("et" if scale_by else best, trees)        # anchored model is always ExtraTrees
        y = Fx[target] / Fx[scale_by] if scale_by else Fx[target]
        w = weights(Fx, own_weight)
        if w is not None and isinstance(m, ExtraTreesRegressor):
            m.fit(Fx[cols], y, sample_weight=w)
        else:
            m.fit(Fx[cols], y)
        return m

    m_dev = fit_et(dev, WIDE_FEATURES)
    a_dev = fit_et(dev, WIDE_FEATURES, scale_by="vo2max")
    old_dev = make_estimator("et", n_trees).fit(thin(dev)[OLD_FEATURES], thin(dev)["y"])
    sprint_only = dev[dev["cohort"] == "cpet_train"]
    old_sprint = make_estimator("et", n_trees).fit(sprint_only[OLD_FEATURES], sprint_only["y"]) if len(sprint_only) else None
    if len(tst):
        p_t = m_dev.predict(tst[WIDE_FEATURES])
        rep["TEST_untouched_persons"] = {
            "wide_range_model": score(tst, p_t),
            "anchored_if_VO2max_known": score(tst, a_dev.predict(tst[WIDE_FEATURES]) * tst["vo2max"].values),
            "baseline_old_features_pooled_data": score(tst, old_dev.predict(tst[OLD_FEATURES]))}
        if old_sprint is not None:
            rep["TEST_untouched_persons"]["baseline_sprint_only_model_(your_previous_scope)"] = score(tst, old_sprint.predict(tst[OLD_FEATURES]))
        t2 = tst.copy()
        t2["hr_max_ref"] = t2["hr_max_obs"]
        t2["hrr_frac"] = ((t2["hr_s15"] - t2["hr_rest"]) / np.maximum(t2["hr_max_obs"] - t2["hr_rest"], 20)).clip(-0.2, 1.3)
        rep["TEST_untouched_persons"]["wide_range_model_with_measured_HRmax"] = score(tst, m_dev.predict(t2[WIDE_FEATURES]))
        log(f"[TEST] wide model            {rep['TEST_untouched_persons']['wide_range_model']['vs_clean_target']}")
        log(f"[TEST] anchored (VO2max known) {rep['TEST_untouched_persons']['anchored_if_VO2max_known']['vs_clean_target']}")
        log(f"[TEST] old features pooled   {rep['TEST_untouched_persons']['baseline_old_features_pooled_data']['vs_clean_target']}")
        if old_sprint is not None:
            log(f"[TEST] sprint-only (old scope) {rep['TEST_untouched_persons']['baseline_sprint_only_model_(your_previous_scope)']['vs_clean_target']}")
        # VO2max on test persons: stage fitted on dev persons only
        P_t = person_table(tst, p_t)
        vm = _ridge().fit(P_dev[VO2MAX_SETS[choice]], P_dev["vo2max"])
        P_t["est"] = vm.predict(P_t[VO2MAX_SETS[choice]])
        P_t["est_profile_only"] = _ridge().fit(P_dev[VO2MAX_SETS["profile"]], P_dev["vo2max"]).predict(P_t[VO2MAX_SETS["profile"]])
        rep["TEST_untouched_persons"]["vo2max"] = regression_metrics(P_t["vo2max"], P_t["est"])
        rep["TEST_untouched_persons"]["vo2max"]["mean_only_RMSE"] = round(float(np.sqrt(((P_t["vo2max"] - P_dev["vo2max"].mean()) ** 2).mean())), 2)
        log(f"[TEST] VO2max {rep['TEST_untouched_persons']['vo2max']}")
        tst.assign(pred=p_t, pred_anchored=a_dev.predict(tst[WIDE_FEATURES]) * tst["vo2max"].values)[
            ["grp", "file", "cohort", "t", "y", "y_raw", "pred", "pred_anchored"]].to_csv(rep_dir / "test_predictions.csv", index=False)
        P_t[["grp", "cohort", "vo2max", "est", "est_profile_only", "age", "sex", "bmi"]].to_csv(rep_dir / "vo2max_test_predictions.csv", index=False)
    dev.assign(pred=cv_preds[best])[["grp", "file", "cohort", "t", "y", "y_raw", "pred"]].to_csv(rep_dir / "cv_predictions_dev.csv", index=False)
    P_dev.assign(est=vo2max_cv(P_dev, VO2MAX_SETS[choice]))[["grp", "cohort", "vo2max", "est", "age", "sex", "bmi"]].to_csv(rep_dir / "vo2max_cv_pairs_dev.csv", index=False)

    # ---- 4) FINAL model on ALL persons (this is what predict uses)
    final = WideModel()
    Fall = F if final_refit else dev
    final.model = fit_et(Fall, WIDE_FEATURES)
    final.anchor_model = fit_et(Fall, WIDE_FEATURES, scale_by="vo2max")
    # person table for the final VO2max ridge: honest held-out curve peaks (dev: CV predictions, test: dev-fit predictions)
    if len(tst):
        P_all = pd.concat([P_dev, person_table(tst, m_dev.predict(tst[WIDE_FEATURES]))], ignore_index=True)
    else:
        P_all = P_dev
    Pfit = P_all if final_refit else P_dev
    for nm, cols in VO2MAX_SETS.items():
        final.vo2max_models[nm] = _ridge().fit(Pfit[cols], Pfit["vo2max"])
    final.vo2max_choice = choice
    final.vo2max_band = float(round(vm_rep[choice]["RMSE"], 2))
    rep["final_model_refit_on_all_persons"] = bool(final_refit)
    rep["vo2max_band_pm_ml_kg_min"] = final.vo2max_band
    final.report = rep
    final.save(out_dir / "model.joblib")
    (rep_dir / "report.json").write_text(json.dumps(rep, indent=2, default=float))
    try:
        _training_figure(rep_dir)
    except Exception as e:                                   # plotting must never break training
        log(f"[plot] skipped: {e}")
    log(f"\nSaved model -> {out_dir / 'model.joblib'}\nSaved reports -> {rep_dir}")
    return rep


def _training_figure(rep_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = pd.read_csv(rep_dir / "test_predictions.csv")
    v = pd.read_csv(rep_dir / "vo2max_test_predictions.csv")
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    for a, col, ttl in [(ax[0], "pred", "VO2(t): HR + profile only"), (ax[1], "pred_anchored", "VO2(t): VO2max known")]:
        a.scatter(t["y"], t[col], s=2, alpha=0.25)
        a.plot([0, 75], [0, 75], "k--", lw=1)
        a.set_xlabel("measured VO2 (ml/kg/min)")
        a.set_ylabel("predicted")
        a.set_title(ttl + " - untouched test persons")
    ax[2].scatter(v["vo2max"], v["est"], s=25)
    ax[2].plot([20, 70], [20, 70], "k--", lw=1)
    ax[2].set_xlabel("measured VO2max")
    ax[2].set_ylabel("estimated VO2max")
    ax[2].set_title("VO2max - test persons")
    fig.tight_layout()
    fig.savefig(rep_dir / "test_scatter.png", dpi=110)
    plt.close(fig)
