"""Step 4: apply to the hex athletes. Real-time VO2(t) per second-window + VO2max estimates.
Rf input per 8 s window: RR-derived (accepted windows, mostly rest) else imputed from HR via the lab Rf model, offset by the athlete's own resting Rf."""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vo2_framework_with_breath_rate"))
P = Path(__file__).resolve().parents[1]
M = joblib.load(P / "cache" / "_models.joblib"); W = pd.read_pickle(P / "cache" / "_resp_windows.pkl")
V16 = pickle.load(open(P.parent / "vo2max_v16" / "models" / "vo2max_v16_model.pkl", "rb"))
PROFILE = {  # age, sex(1=M), weight, height, lab VO2max (2025 CPET), profile_known
    "Mithra M R": (25, 0, 40.0, 157, 50.0, True), "Sarabeshwar L": (23, 1, 67.8, 168, 50.6, True),
    "BOOPATHI R": (22, 1, 65.0, 172, np.nan, False), "Joseph K J": (22, 1, 65.0, 172, np.nan, False)}
V16_SLOPE = {"Mithra M R": 0.0534, "Sarabeshwar L": 0.0614, "BOOPATHI R": 0.0405}
rows, ts = [], []
for ath, (age, sex, wt, ht, lab, known) in PROFILE.items():
    S = pickle.load(open(P / "cache" / f"{ath}.pkl", "rb"))
    G = []
    for s in S:
        g = s["grid"].copy(); g["hr_s"] = g.hr.rolling(30, min_periods=15, center=True).median(); g["file"] = s["file"]; G.append(g)
    G = pd.concat(G)
    hr_rest = G.hr_s.rolling(300, min_periods=200).mean().min()
    hr_max_obs = G.hr_s.quantile(0.999); hrmax_age = 208 - 0.7 * age; hrmax = min(max(hr_max_obs, 0), 220 - age + 10)
    w = W[W.athlete == ath]; rf_rest = w[w.ok & (w.hr < hr_rest + 20)].rf.median()
    if not np.isfinite(rf_rest): rf_rest = w[w.ok].rf.median()
    # 8 s grid for real-time VO2
    X = []
    for (f, g) in G.groupby("file"):
        e = g[["hr_s", "rms"]].groupby((g.index // 8) * 8).mean().dropna(); e["file"] = f
        ww = w[w.file == f].set_index("t"); e["rf_rr"] = ww.rf.reindex(e.index, method="nearest", tolerance=8)
        X.append(e)
    X = pd.concat(X).rename(columns={"hr_s": "hr"})
    X = X.assign(hr_pct=X.hr / hrmax_age, hrr=(X.hr - hr_rest) / (hrmax_age - hr_rest), hr_rest=hr_rest, age=age, sex=sex, weight=wt, height=ht, rf_rest=rf_rest)
    X["rf_imp"] = M["rf_imputer"].predict(X[M["rf_imputer_features"]])
    X["rf"] = X.rf_rr.fillna(X.rf_imp); X["rf_source"] = np.where(X.rf_rr.notna(), "RR-derived", "imputed (lab HR->Rf)")
    X["rf_rel"] = X.rf / rf_rest
    for k, f in M["features"].items(): X[f"vo2_{k}"] = M["vo2_models"][k].predict(X[f])
    still = X.rms.rolling(4, min_periods=1).max() < 30  # >= 30 s nearly stationary -> cap at rest-level VO2 (lab has no accelerometer)
    X.loc[still & (X.hrr < 0.3), ["vo2_HR-only", "vo2_HR+Rf"]] = X.loc[still & (X.hrr < 0.3), ["vo2_HR-only", "vo2_HR+Rf"]].clip(upper=12)
    X["athlete"] = ath; ts.append(X)
    # VO2max estimates
    sub = X[X.hrr.between(0.2, 0.8)]
    def extrap(col):
        b, a = np.polyfit(sub.hr, sub[col], 1); return a + b * hrmax_age
    b, a = np.polyfit(sub.hrr, sub.rf, 1)
    feat = pd.DataFrame([dict(age=age, sex=sex, bmi=wt / (ht / 100) ** 2, hr_rest=hr_rest, rf_rest=rf_rest, rf_at_hrr60=a + b * .6, hr_slope_rf=b)])
    d = {k: float(M["vo2max_direct"][k].predict(feat[f])[0]) for k, f in M["vo2max_direct_features"].items()}
    m60 = pd.concat([g.assign(m=g.index // 60) for g in G]).groupby(["file", "m"])[["hr", "rms"]].mean().dropna() if False else None
    Gm = G.assign(m=(G.index // 60)).groupby(["file", "m"])[["hr_s", "rms"]].mean().dropna(); Gm = Gm[Gm.rms.between(50, 700)]
    slope = np.polyfit(Gm.rms, Gm.hr_s, 1)[0] if len(Gm) > 30 else np.nan
    v16 = float(V16["sklearn_pipeline"].predict(pd.DataFrame([dict(bmi=feat.bmi[0], slope=slope)]))[0]) if np.isfinite(slope) else np.nan
    rows.append(dict(athlete=ath, profile="known" if known else "ASSUMED (M, 22 y, 65 kg, 172 cm)", lab_vo2max_2025=lab,
                     hours=round(len(G) / 3600, 1), hr_rest=round(hr_rest, 1), hr_max_obs=round(hr_max_obs, 1), hrmax_age=round(hrmax_age, 1),
                     rf_rest_RR=round(rf_rest, 1), pct_time_hrr_gt_0p6=round(100 * (X.hrr > .6).mean(), 1),
                     rf_RR_coverage_pct=round(100 * X.rf_rr.notna().mean(), 1),
                     vo2max_direct_HR=round(d["HR-only"], 1), vo2max_direct_HR_Rf=round(d["HR+Rf"], 1),
                     vo2max_extrap_HR_Rf=round(extrap("vo2_HR+Rf"), 1), peak_vo2_1min_HR_Rf=round(X["vo2_HR+Rf"].rolling(8).mean().max(), 1),
                     hex_slope_hr_rms=round(slope, 4), v16_slope_old_device=V16_SLOPE.get(ath, np.nan), vo2max_v16_bmi_slope=round(v16, 1)))
R = pd.DataFrame(rows)
RMS_SCALE = 1.37  # hex-device RMS slope / old-device (v16) slope, mean of Sarabeshwar (1.35) and Boopathi (1.39)
R["hex_slope_calibrated"] = (R.hex_slope_hr_rms / RMS_SCALE).round(4)
R["vo2max_v16_calibrated"] = [round(float(V16["sklearn_pipeline"].predict(pd.DataFrame([dict(bmi=PROFILE[a][2] / (PROFILE[a][3] / 100) ** 2, slope=s)]))[0]), 1)
                              for a, s in zip(R.athlete, R.hex_slope_calibrated)]
R = R.drop(columns=["vo2max_extrap_HR_Rf", "vo2max_v16_bmi_slope"])  # extrapolation: worst in lab CV (MAE 7.5) and unstable here
R["vo2max_final"] = R[["vo2max_direct_HR_Rf", "vo2max_v16_calibrated"]].mean(axis=1).round(1)
R["confidence"] = ["low: female, 40 kg, outside v16 BMI range; RMS scale differs" if a == "Mithra M R" else
                   "low: profile assumed, no hard efforts (max HR 96)" if a == "Joseph K J" else
                   "medium: profile assumed" if a == "BOOPATHI R" else "medium" for a in R.athlete]
R["diff_vs_lab"] = (R.vo2max_final - R.lab_vo2max_2025).round(1)
pd.set_option("display.width", 250); print(R.T.to_string())
R.to_csv(P / "output" / "vo2max_hex_athletes.csv", index=False)
T = pd.concat(ts); T.reset_index(names="t_s").round(3).to_csv(P / "output" / "realtime_vo2_timeseries.csv", index=False)
print(T.groupby("athlete").rf_source.value_counts(normalize=True).round(3))
