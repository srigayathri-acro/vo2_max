"""BaseSportModel = the 'main model'.  A sport model (sports/sprint/model.py) only says WHERE its data is and
overrides the few things that are sport specific.  Everything else (training, validation, testing, VO2 prediction,
VO2max estimation, CSV/plot output, unseen-data prediction) lives here and is shared by all sports.

Pipeline
--------
 Layer 1  VO2(t) model     HR (+ athlete profile)  ->  VO2 in ml/kg/min   trained on lab CPET files (real VO2)
 Layer 2  Activity model   RMS                     ->  rest / moving / sprint (per-athlete thresholds)
          used to (a) tag every second, (b) cap VO2 while the athlete is clearly stationary
 Layer 3  Paired model     HR + RMS                ->  VO2   OPTIONAL: trained automatically if data/<sport>/paired/
          has files where HR, RMS and measured VO2 were recorded together. Used only if it beats Layer 1 in CV.
 Layer 1R HR + breathing rate (Rf)  ->  VO2   OPTIONAL: trained from the lab 'Rf' column; adopted only if it lowers the
          leave-one-athlete-out (and holdout) RMSE by >= 5 % vs HR-only, and used only when the input has an `rf` column.
 VO2max   peak of the predicted VO2 curve + VO2 at the athlete's HRmax, shrunk toward the group mean (calibrated).
"""
import glob
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import config
from core import io_utils as io
from core.activity import STATE_NAMES, ActivityModel
from core.features import FEATURES, PROFILE_COLS, RF_FEATURES, rf_features, session_features, tanaka_hrmax, to_grid
from core.metrics import regression_metrics

RMS_FEATURES = ["rms_log", "rms_log_s15", "rms_log_s60", "moving_frac60", "sprint_frac60"]


def make_estimator(name):
    if name == "extra_trees":
        return ExtraTreesRegressor(300, min_samples_leaf=20, max_features=0.6, n_jobs=-1,
                                   random_state=config.RANDOM_STATE)
    if name == "hist_gb":
        return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=40,
                                             l2_regularization=1.0, random_state=config.RANDOM_STATE)
    if name == "ridge_hr":   # simple baseline: quadratic in smoothed HR and HR slope
        sel = ColumnTransformer([("c", "passthrough", ["hr_s15", "hr_slope"])], remainder="drop")
        return make_pipeline(sel, StandardScaler(), PolynomialFeatures(2), RidgeCV(np.logspace(-1, 4, 12)))
    raise ValueError(name)


def rms_features(rms, edges) -> pd.DataFrame:
    """Features describing movement, used only by the optional paired model (Layer 3)."""
    x = pd.Series(np.log10(np.clip(np.asarray(rms, float), 0, None) + 1))
    st = pd.Series(ActivityModel.classify(rms, edges))
    return pd.DataFrame({
        "rms_log": x, "rms_log_s15": x.rolling(5, min_periods=1).mean(), "rms_log_s60": x.rolling(20, min_periods=1).mean(),
        "moving_frac60": (st >= 1).astype(float).rolling(20, min_periods=1).mean(),
        "sprint_frac60": (st == 2).astype(float).rolling(20, min_periods=1).mean()})


def safe_name(s):
    return re.sub(r"[^\w\-. ]+", "_", str(s)).strip().replace(" ", "_")


class BaseSportModel:
    sport = "base"
    train_dirs = ["cpet_train"]          # lab files used to TRAIN   (inside data/<sport>/)
    test_dirs = ["cpet_test"]            # lab files used only to TEST
    wearable_dir = "wearable"            # per-athlete folders with Accelerometer-RMS + Corrected-HR zips
    labels_file = "labels.csv"           # person_id, vo2max, age, sex, weight_kg, height_cm
    paired_dir = "paired"                # optional HR+RMS+VO2 recorded together
    person_aliases = {}                  # lab name -> wearable name when they are the same person
    candidate_names = ["extra_trees", "hist_gb", "ridge_hr"]
    rest_phases = ("REST", "WARMUP")     # lab phases used to define the 'stationary' VO2 cap

    def __init__(self):
        self.model, self.model_name = None, None
        self.activity = ActivityModel()
        self.stationary_cap = 20.0
        self.cal = None
        self.paired = None
        self.rf_model = None
        self.report = {}

    # ------------------------------------------------------------------ locations
    @property
    def sport_dir(self):
        return config.DATA_DIR / self.sport

    @property
    def model_dir(self):
        return config.MODELS_DIR / self.sport

    def train_paths(self): return [self.sport_dir / d for d in self.train_dirs]
    def test_paths(self): return [self.sport_dir / d for d in self.test_dirs]
    def wearable_roots(self): return [self.sport_dir / self.wearable_dir]
    def labels_files(self): return [self.sport_dir / self.labels_file]
    def paired_paths(self): return [self.sport_dir / self.paired_dir]

    def key(self, name):
        n = str(name).strip()
        return self.person_aliases.get(n, n)

    # ------------------------------------------------------------------ data loading
    def load_lab(self, paths):
        tests = []
        for p in paths:
            if Path(p).exists():
                tests += io.read_cpet_folder(p)
        return tests

    def load_wearables(self):
        out = []
        for r in self.wearable_roots():
            if Path(r).exists():
                out += io.read_wearable_root(r)
        return out

    def load_labels(self):
        dfs = [pd.read_csv(f) for f in self.labels_files() if Path(f).exists()]
        if not dfs:
            return pd.DataFrame()
        d = pd.concat(dfs, ignore_index=True).drop_duplicates("person_id").set_index("person_id")
        d["sex_i"] = (d["sex"].astype(str).str.upper().str[0] == "M").astype(int)
        return d

    def lab_frame(self, tests) -> pd.DataFrame:
        out = []
        for x in tests:
            vals = {"hr": x.df.hr, "vo2": x.df.vo2_kg}
            has_rf = "rf" in x.df.columns and x.df["rf"].notna().mean() > 0.9
            if has_rf:
                vals["rf"] = x.df["rf"]
            g = to_grid(x.df.t, vals)
            prof = dict(age=x.age, sex=x.sex, weight=x.weight, height=x.height)
            f = session_features(g["hr"], prof)
            if has_rf:
                f = pd.concat([f, rf_features(g["rf"])], axis=1)
            f["y"] = g["vo2"].rolling(5, min_periods=1, center=True).mean().values   # 15 s smoothed target
            f["t"], f["grp"], f["file"] = g["t"].values, self.key(x.athlete), x.file
            tt = x.df.t.values
            f["phase"] = x.df.phase.values[np.clip(np.searchsorted(tt, g["t"].values), 0, len(tt) - 1)]
            out.append(f)
        F = pd.concat(out, ignore_index=True)
        return F.dropna(subset=FEATURES + ["y"]).reset_index(drop=True)

    # ------------------------------------------------------------------ Layer 1
    def _cv_predict(self, F, name, cols=FEATURES):
        pred = np.zeros(len(F))
        for a, b in LeaveOneGroupOut().split(F, groups=F["grp"]):
            m = make_estimator(name).fit(F.iloc[a][cols], F.iloc[a]["y"])
            pred[b] = m.predict(F.iloc[b][cols])
        return pred

    def _select_and_fit(self, F):
        rep, best, best_rmse = {}, None, np.inf
        for name in self.candidate_names:
            p = self._cv_predict(F, name)
            rep[name] = regression_metrics(F["y"], p)
            if rep[name]["RMSE"] < best_rmse:
                best, best_rmse, best_pred = name, rep[name]["RMSE"], p
        self.model_name = best
        self.model = make_estimator(best).fit(F[FEATURES], F["y"])
        return rep, best, best_pred

    # ------------------------------------------------------------------ Layer 1R (optional HR + breathing rate)
    def _train_rf(self, F, Ft=None, min_gain=0.05):
        """HR + breathing-rate model. Adopted ONLY if it lowers leave-one-athlete-out RMSE by >= min_gain versus the
        HR-only model (and, when an untouched holdout Ft is given, lowers holdout RMSE by >= min_gain too)."""
        if "rf_s15" not in F.columns:
            return None
        cols = FEATURES + RF_FEATURES
        G = F.dropna(subset=cols).reset_index(drop=True)
        if G["grp"].nunique() < 3 or len(G) < 500:
            return None
        m_hr = regression_metrics(G["y"], self._cv_predict(G, self.model_name, FEATURES))
        m_rf = regression_metrics(G["y"], self._cv_predict(G, "extra_trees", cols))
        gain_cv = 1 - m_rf["RMSE"] / m_hr["RMSE"]
        model = make_estimator("extra_trees").fit(G[cols], G["y"])
        out = dict(cv_hr_only=m_hr, cv_hr_rf=m_rf, cv_rmse_gain=round(float(gain_cv), 3), min_gain_required=min_gain)
        use = gain_cv >= min_gain
        if Ft is not None and "rf_s15" in Ft.columns:
            Gt = Ft.dropna(subset=cols)
            if len(Gt):
                t_hr = regression_metrics(Gt["y"], self.model.predict(Gt[FEATURES]))
                t_rf = regression_metrics(Gt["y"], model.predict(Gt[cols]))
                gain_t = 1 - t_rf["RMSE"] / t_hr["RMSE"]
                out.update(holdout_hr_only=t_hr, holdout_hr_rf=t_rf, holdout_rmse_gain=round(float(gain_t), 3))
                use = use and gain_t >= min_gain
        out.update(use=bool(use), model=model, cols=cols)
        return out

    def _rf_active(self):
        rm = getattr(self, "rf_model", None)
        return bool(rm and rm.get("use"))

    # ------------------------------------------------------------------ VO2max
    @staticmethod
    def hr_max_used(hr_all, age, given=None):
        if given:
            return float(given)
        return float(max(np.nanpercentile(hr_all, 99.9), 0.95 * tanaka_hrmax(age)))

    def _ramp_at_hrmax(self, model, profile, hr_max):
        hr = np.r_[np.linspace(100, hr_max, 60), np.full(40, hr_max)]     # slow ramp then 2 min at HRmax
        f = session_features(pd.Series(hr), profile)
        return float(model.predict(f[FEATURES])[-10:].mean())

    def raw_vo2max(self, model, curves, profile, hr_max):
        e3 = max(float(pd.Series(c).rolling(10, min_periods=5).mean().max()) for c in curves)
        e2 = self._ramp_at_hrmax(model, profile, hr_max)
        return 0.5 * (e2 + e3), e2, e3

    def calibrated_vo2max(self, raw):
        if not self.cal:
            return raw, 5.0
        return self.cal["mean_label"] + self.cal["k"] * (raw - self.cal["mean_raw"]), self.cal["band"]

    def _calibration_pairs(self, F, tests, athletes, labels):
        cache, rows = {}, []

        def model_without(k):
            if k not in cache:
                sub = F[F["grp"] != k]
                cache[k] = make_estimator(self.model_name).fit(sub[FEATURES], sub["y"])
            return cache[k]

        for x in tests:
            k, m = self.key(x.athlete), None
            m = model_without(k)
            prof = dict(age=x.age, sex=x.sex, weight=x.weight, height=x.height)
            sub = F[F["file"] == x.file]
            raw, e2, e3 = self.raw_vo2max(m, [m.predict(sub[FEATURES])], prof, self.hr_max_used(x.df.hr, x.age))
            rows.append(dict(person=k, source="lab", raw=raw, e2=e2, e3=e3, label=x.vo2max_label, file=x.file))
        for a in athletes:
            k = self.key(a.name)
            if not a.sessions or a.name not in labels.index:
                continue
            r = labels.loc[a.name]
            prof = dict(age=r["age"], sex=r["sex_i"], weight=r["weight_kg"], height=r["height_cm"])
            m = model_without(k)
            curves = [m.predict(session_features(s.df["hr"], prof)[FEATURES].ffill().bfill().fillna(0))
                      for s in a.sessions]
            hr_all = pd.concat([s.df["hr"] for s in a.sessions])
            raw, e2, e3 = self.raw_vo2max(m, curves, prof, self.hr_max_used(hr_all, r["age"]))
            rows.append(dict(person=k, source="wearable", raw=raw, e2=e2, e3=e3, label=float(r["vo2max"]), file=a.name))
        return pd.DataFrame(rows)

    @staticmethod
    def _fit_shrink(P):
        """Choose k in [0,2]: estimate = mean_label + k*(raw - mean_raw). k=0 -> group mean, k=1 -> trust raw, k>1 -> undo regression-to-the-mean."""
        best = None
        for k in np.round(np.arange(0, 2.0001, 0.05), 2):
            err = []
            for person in P["person"].unique():
                tr, te = P[P["person"] != person], P[P["person"] == person]
                pred = tr["label"].mean() + k * (te["raw"] - tr["raw"].mean())
                err += list(pred - te["label"])
            err = np.array(err)
            mae = np.abs(err).mean()
            if best is None or mae < best[1] - 1e-9:
                best = (float(k), float(mae), float(np.sqrt((err ** 2).mean())))
        return dict(k=best[0], mean_raw=float(P["raw"].mean()), mean_label=float(P["label"].mean()),
                    band=round(best[2], 2), logo_mae=round(best[1], 2), logo_rmse=round(best[2], 2), n=int(len(P)))

    # ------------------------------------------------------------------ Layer 3 (optional)
    def _train_paired(self):
        files = [f for p in self.paired_paths() for f in glob.glob(str(Path(p) / "*.csv"))]
        if not files:
            return None
        parts = []
        for f in files:
            d = pd.read_csv(f)
            d.columns = [c.lower().strip() for c in d.columns]
            need = {"athlete", "timestamp", "hr", "rms", "vo2_kg", "age", "sex", "weight", "height"}
            if not need <= set(d.columns):
                print(f"[paired] skipped {f}: missing {sorted(need - set(d.columns))}")
                continue
            parts.append(d)
        if not parts:
            return None
        d = pd.concat(parts)
        if "session" not in d.columns:
            d["session"] = "s"
        frames = []
        for (ath, sid), s in d.groupby(["athlete", "session"]):
            ts = pd.to_datetime(s["timestamp"], utc=True)
            g = to_grid((ts - ts.min()).dt.total_seconds(), {"hr": s["hr"], "rms": s["rms"], "vo2": s["vo2_kg"]})
            prof = {c: s[c].iloc[0] for c in PROFILE_COLS}
            prof["sex"] = 1 if str(prof["sex"]).upper().startswith("M") else 0
            f = session_features(g["hr"], prof)
            edges = self.activity.edges_for(g["rms"].dropna())
            f = pd.concat([f, rms_features(g["rms"], edges)], axis=1)
            f["y"] = g["vo2"].rolling(5, min_periods=1, center=True).mean().values
            f["grp"] = ath
            frames.append(f)
        F = pd.concat(frames, ignore_index=True).dropna()
        if F["grp"].nunique() < 3:
            print("[paired] need >= 3 athletes, skipped")
            return None
        cols_all = FEATURES + RMS_FEATURES
        p1 = self._cv_predict(F, self.model_name, FEATURES)
        p3 = self._cv_predict(F, "extra_trees", cols_all)
        m1, m3 = regression_metrics(F["y"], p1), regression_metrics(F["y"], p3)
        use = m3["RMSE"] < 0.97 * m1["RMSE"]
        out = dict(use=use, hr_only=m1, hr_rms=m3, n_athletes=int(F["grp"].nunique()))
        if use:
            out["model"] = make_estimator("extra_trees").fit(F[cols_all], F["y"])
        return out

    # ------------------------------------------------------------------ TRAIN / VALIDATE / TEST
    def train(self, include_test=False, verbose=True):
        log = print if verbose else (lambda *a, **k: None)
        tr_tests, te_tests = self.load_lab(self.train_paths()), self.load_lab(self.test_paths())
        if not tr_tests:
            raise SystemExit(f"No training lab files found in {self.train_paths()}")
        fit_tests = tr_tests + (te_tests if include_test else [])
        F = self.lab_frame(fit_tests)
        log(f"[{self.sport}] lab training tests: {len(fit_tests)}  samples: {len(F)}  persons: {F['grp'].nunique()}")
        rep = {"sport": self.sport, "refit_on_train_and_test": include_test}

        # --- VALIDATE (leave-one-athlete-out) + choose model
        cv_rep, best, cv_pred = self._select_and_fit(F)
        rep["layer1_validation_LOGO"] = cv_rep
        rep["layer1_chosen"] = best
        log(f"[{self.sport}] validation (leave-one-athlete-out):")
        for k, v in cv_rep.items():
            log(f"    {k:12s} {v}")
        log(f"    -> chosen: {best}")
        cvdf = F[["grp", "file", "t", "y"]].assign(pred=cv_pred)

        # --- Layer 2
        athletes = self.load_wearables()
        self.activity = ActivityModel().fit(athletes)
        rep["activity"] = self._validate_activity(athletes)
        ph = F[F["phase"].isin(self.rest_phases)]
        if len(ph):
            self.stationary_cap = float(ph["y"].quantile(0.95))
        rep["stationary_vo2_cap_ml_kg_min"] = round(self.stationary_cap, 1)

        # --- TEST on lab files never used for training
        test_df = None
        if te_tests and not include_test:
            Ft = self.lab_frame(te_tests)
            Ft["pred"] = self.model.predict(Ft[FEATURES])
            rep["layer1_test"] = regression_metrics(Ft["y"], Ft["pred"])
            rep["layer1_test_per_test"] = [
                dict(file=f, athlete=g["grp"].iloc[0], **regression_metrics(g["y"], g["pred"]))
                for f, g in Ft.groupby("file")]
            test_df = Ft[["grp", "file", "t", "y", "pred"]]
            log(f"[{self.sport}] TEST (unseen lab files): {rep['layer1_test']}")

        # --- VO2max calibration + test
        labels = self.load_labels()
        P = self._calibration_pairs(F, fit_tests, athletes, labels)
        self.cal = self._fit_shrink(P)
        rep["vo2max_calibration"] = self.cal
        P["estimate"] = self.cal["mean_label"] + self.cal["k"] * (P["raw"] - self.cal["mean_raw"])
        rep["vo2max_baseline_group_mean_MAE"] = round(float(np.abs(P["label"] - P["label"].mean()).mean()), 2)
        rep["vo2max_validation_by_source"] = {s: regression_metrics(g["label"], g["estimate"]) for s, g in P.groupby("source")}
        if te_tests and not include_test:
            rows = []
            for x in te_tests:
                sub = Ft[Ft["file"] == x.file]
                prof = dict(age=x.age, sex=x.sex, weight=x.weight, height=x.height)
                raw, e2, e3 = self.raw_vo2max(self.model, [self.model.predict(self.lab_frame([x])[FEATURES])], prof,
                                              self.hr_max_used(x.df.hr, x.age))
                est, band = self.calibrated_vo2max(raw)
                rows.append(dict(athlete=x.athlete, file=x.file, label=x.vo2max_label, estimate=round(est, 1)))
            T = pd.DataFrame(rows)
            rep["vo2max_test"] = regression_metrics(T["label"], T["estimate"])
            rep["vo2max_test"]["baseline_group_mean_MAE"] = round(float(np.abs(T["label"] - P["label"].mean()).mean()), 2)
            T.to_csv(self._rep_dir() / "vo2max_test_predictions.csv", index=False)
            log(f"[{self.sport}] VO2max TEST: {rep['vo2max_test']}")
        log(f"[{self.sport}] VO2max calibration: {self.cal}")

        # --- optional HR + breathing-rate model (adopted only if clearly better than HR-only)
        self.rf_model = self._train_rf(F, Ft if (te_tests and not include_test) else None)
        if self.rf_model:
            rep["rf_model"] = {k: v for k, v in self.rf_model.items() if k not in ("model", "cols")}
            log(f"[{self.sport}] HR+breathing-rate model: "
                f"{ {k: v for k, v in rep['rf_model'].items() if not k.startswith(('cv_', 'holdout_hr'))} }")

        # --- Layer 3
        self.paired = self._train_paired()
        if self.paired:
            rep["paired_model"] = {k: v for k, v in self.paired.items() if k != "model"}
            log(f"[{self.sport}] paired model: {rep['paired_model']}")

        self.report = rep
        self.save()
        cvdf.to_csv(self._rep_dir() / "validation_predictions.csv", index=False)
        P.to_csv(self._rep_dir() / "vo2max_validation_pairs.csv", index=False)
        if test_df is not None:
            test_df.to_csv(self._rep_dir() / "test_predictions.csv", index=False)
        (self._rep_dir() / "report.json").write_text(json.dumps(rep, indent=2, default=float))
        return rep

    def _rep_dir(self):
        d = self.model_dir / "reports"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _validate_activity(self, athletes):
        rows, sess = [], []
        for a in athletes:
            if not a.sessions:
                continue
            e = self.activity.athlete_edges.get(a.name, self.activity.global_edges)
            allr = pd.concat([s.df for s in a.sessions])
            st = ActivityModel.classify(allr["rms"], e)
            hr_by = [round(float(allr["hr"][st == i].mean()), 1) for i in range(3)]
            rows.append(dict(athlete=a.name, edges_rms=[round(10 ** x - 1) for x in e],
                             share_rest_moving_sprint=[round(float((st == i).mean()), 2) for i in range(3)],
                             mean_hr_rest_moving_sprint=hr_by))
            if a.metrics is not None and "movement_load" in a.metrics:
                for s in a.sessions:
                    r = a.metrics[a.metrics["session_id"] == s.session_id]
                    if len(r):
                        sess.append((np.log10(s.df["rms"].clip(lower=0) + 1).mean(), float(r["movement_load"].iloc[0])))
        out = {"per_athlete": rows, "global_edges_rms": [round(10 ** x - 1) for x in self.activity.global_edges]}
        if len(sess) > 5:
            rho = spearmanr(*zip(*sess))[0]
            out["spearman_session_mean_logRMS_vs_device_movement_load"] = round(float(rho), 3)
        return out

    # ------------------------------------------------------------------ PREDICT (unseen data)
    def _predict_raw(self, feats, rms, edges):
        valid = feats.notna().all(axis=1).values
        out = np.full(len(feats), np.nan)
        if not valid.any():
            return out
        if self.paired and self.paired.get("use"):
            X = pd.concat([feats, rms_features(rms, edges)], axis=1)
            out[valid] = self.paired["model"].predict(X[FEATURES + RMS_FEATURES][valid])
        else:
            out[valid] = self.model.predict(feats[valid])
        return out

    def predict_session(self, df, profile, edges, vo2max=None):
        """df: timestamp, hr, rms  (one continuous session)  ->  per-3-second table."""
        t = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds()
        use_rf = self._rf_active() and "rf" in df.columns and df["rf"].notna().mean() > 0.5
        vals = {"hr": df["hr"].values, "rms": df["rms"].values}
        if use_rf:
            vals["rf"] = df["rf"].values
        g = to_grid(t, vals)
        feats = session_features(g["hr"], profile)
        raw = self._predict_raw(feats, g["rms"], edges)                 # HR-only (always available)
        if use_rf:                                                      # HR + breathing rate where rf is valid
            X = pd.concat([feats, rf_features(g["rf"])], axis=1)
            cols = self.rf_model["cols"]
            ok = X[cols].notna().all(axis=1).values
            if ok.any():
                raw[ok] = self.rf_model["model"].predict(X[cols][ok])
        state = ActivityModel.classify(g["rms"], edges)
        still = (pd.Series(state == 0).rolling(10, min_periods=10).sum() == 10).values   # >= 30 s stationary
        pred = np.where(still, np.minimum(raw, self.stationary_cap), raw)
        vo2 = pd.Series(pred).rolling(5, min_periods=1, center=True).mean().values
        out = pd.DataFrame({
            "timestamp": df["timestamp"].iloc[0] + pd.to_timedelta(g["t"], unit="s"),
            "hr_bpm": g["hr"].round(1), "rms": g["rms"].round(2),
            "activity_state": [STATE_NAMES.get(int(s), "") if np.isfinite(s) else "" for s in state],
            "is_sprinting": (state == 2),
            "vo2_ml_kg_min": np.round(vo2, 2),
            "vo2_l_min": np.round(vo2 * profile["weight"] / 1000.0, 3)})
        if vo2max:
            out["pct_of_vo2max"] = np.round(100 * out["vo2_ml_kg_min"] / vo2max, 1)
        return out, raw

    def predict_athlete(self, name, sessions, profile, hr_max=None, out_root=None, plots=False):
        """sessions: list of DataFrames [session_id, timestamp, hr, rms].  Writes output/<name>/..."""
        out_dir = Path(out_root or config.OUTPUT_DIR) / safe_name(name)
        out_dir.mkdir(parents=True, exist_ok=True)
        profile = dict(profile)
        profile["sex"] = 1 if str(profile["sex"]).upper().startswith("M") or profile["sex"] in (1, "1") else 0
        rf_supplied = any("rf" in s.columns and s["rf"].notna().any() for s in sessions)
        if rf_supplied and not self._rf_active():
            print("[breathing rate] rf column found, but the HR+breathing-rate model was not adopted for this sport "
                  "(no validated gain over HR-only in training) -> using HR-only.")
        all_rms = pd.concat([s["rms"] for s in sessions])
        all_hr = pd.concat([s["hr"] for s in sessions])
        edges = self.activity.edges_for(all_rms)
        hrm = self.hr_max_used(all_hr, profile["age"], hr_max)

        raws, tables = [], []
        for s in sessions:
            tab, raw = self.predict_session(s, profile, edges)
            tables.append(tab)
            raws.append(raw[np.isfinite(raw)])
        raw_vo2max, e2, e3 = self.raw_vo2max(self.model, raws, profile, hrm)
        vo2max, band = self.calibrated_vo2max(raw_vo2max)

        for i, (s, tab) in enumerate(zip(sessions, tables)):
            tab["pct_of_vo2max"] = np.round(100 * tab["vo2_ml_kg_min"] / vo2max, 1)
            sid = pd.Timestamp(s["timestamp"].iloc[0]).strftime("%Y%m%d_%H%M")
            tab.to_csv(out_dir / f"{safe_name(name)}_{sid}_vo2_predictions.csv", index=False)
            if plots:
                self._plot(tab, out_dir / f"{safe_name(name)}_{sid}.png", name)

        full = pd.concat(tables)
        share = full["activity_state"].value_counts(normalize=True)
        summary = pd.DataFrame([{
            "athlete": name, "sport": self.sport, "n_sessions": len(sessions),
            "hours_recorded": round(len(full) * config.GRID_S / 3600, 2),
            "vo2max_est_ml_kg_min": round(vo2max, 1), "vo2max_low": round(vo2max - band, 1),
            "vo2max_high": round(vo2max + band, 1),
            "vo2max_raw_curve_based": round(raw_vo2max, 1), "hr_max_used": round(hrm, 1),
            "peak_vo2_30s_ml_kg_min": round(float(full["vo2_ml_kg_min"].rolling(10, min_periods=5).mean().max()), 1),
            "mean_vo2_ml_kg_min": round(float(full["vo2_ml_kg_min"].mean()), 1),
            "share_rest": round(float(share.get("rest", 0)), 3), "share_moving": round(float(share.get("moving", 0)), 3),
            "share_sprint": round(float(share.get("sprint", 0)), 3),
            "sprint_minutes": round(float(full["is_sprinting"].sum() * config.GRID_S / 60), 1),
            "model_layer": ("HR+RMS (paired)" if (self.paired and self.paired.get("use")) else
                            "HR + breathing rate (lab-trained) + RMS state" if (rf_supplied and self._rf_active()) else
                            "HR (lab-trained) + RMS state"),
            "rms_edges_rest_moving_sprint": str([round(10 ** e - 1) for e in edges])}])
        summary.to_csv(out_dir / f"{safe_name(name)}_summary.csv", index=False)
        return summary.iloc[0].to_dict(), out_dir

    @staticmethod
    def _plot(tab, path, name):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        col = {"rest": "#9ecae1", "moving": "#fdae6b", "sprint": "#de2d26", "": "#cccccc"}
        fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
        ax[0].plot(tab["timestamp"], tab["hr_bpm"], color="k", lw=0.8)
        ax[0].set_ylabel("HR (bpm)")
        ax[0].set_title(f"{name}  -  {tab['timestamp'].iloc[0]:%Y-%m-%d %H:%M}")
        ax[1].scatter(tab["timestamp"], tab["vo2_ml_kg_min"], c=tab["activity_state"].map(col), s=3)
        ax[1].set_ylabel("VO2 (ml/kg/min)")
        for k, c in col.items():
            if k:
                ax[1].scatter([], [], c=c, label=k, s=12)
        ax[1].legend(loc="upper right", ncol=3)
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)

    # ------------------------------------------------------------------ evaluate new labelled lab files
    def evaluate_lab_folder(self, folder, out_csv=None):
        """Score the trained model on NEW lab CPET files (unseen athletes / unseen sport data)."""
        tests = self.load_lab([folder])
        F = self.lab_frame(tests)
        F["pred"] = self.model.predict(F[FEATURES])
        res = {"vo2_curve": regression_metrics(F["y"], F["pred"])}
        rows = []
        for x in tests:
            raw, _, _ = self.raw_vo2max(self.model, [self.model.predict(self.lab_frame([x])[FEATURES])],
                                        dict(age=x.age, sex=x.sex, weight=x.weight, height=x.height),
                                        self.hr_max_used(x.df.hr, x.age))
            rows.append(dict(athlete=x.athlete, file=x.file, vo2max_true=x.vo2max_label,
                             vo2max_est=round(self.calibrated_vo2max(raw)[0], 1)))
        T = pd.DataFrame(rows)
        res["vo2max"] = regression_metrics(T["vo2max_true"], T["vo2max_est"])
        if out_csv:
            T.to_csv(out_csv, index=False)
            F[["grp", "file", "t", "y", "pred"]].to_csv(Path(out_csv).with_name("curve_" + Path(out_csv).name), index=False)
        return res

    # ------------------------------------------------------------------ persistence
    def save(self):
        self.model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, self.model_dir / "model.joblib")
