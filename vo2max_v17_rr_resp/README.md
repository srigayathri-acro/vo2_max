# v17 — hex RR → respiratory rate → VO2max (HR + RMS + Rf)

Run in order (Python: `../vo2max_v11/.venv`, decoder step uses `../tempo-main/algorithms/.venv`):

| Step | Script | Output |
|---|---|---|
| 1 | `scripts/step1_decode.py` | `cache/<athlete>.pkl` (RR beats, 1 Hz HR/RMS), `output/decoded_sessions.csv` |
| 2 | `scripts/step2_resp.py` (+ `resp.py`) | RR-derived Rf per 64 s window, `output/rf_rr_vs_lab_by_hr.csv` |
| 3 | `scripts/step3_cpet_models.py` | 75 CPET tests: HR-only vs HR+Rf, grouped CV, `output/cpet_*.csv`, models |
| 4 | `scripts/step4_predict.py` | `output/vo2max_hex_athletes.csv`, `output/realtime_vo2_timeseries.csv` |

## Findings
1. **RR → Rf works only at rest / light activity (HR < ~90).** Median 19.7 br/min vs lab 20.6 at the same HR.
   During exercise RSA disappears and step cadence contaminates the band: spectral concentration 0.38 → 0.2,
   the two estimators disagree by ~9 br/min, < 6 % of windows pass quality. → exercise Rf is imputed from the
   lab CPET HR→Rf relationship (75 tests), shifted by the athlete's own RR-derived resting Rf.
2. **Rf adds a little on lab data** (grouped CV, 74 subjects): real-time VO2 RMSE 7.24 → 6.95 ml/kg/min;
   VO2max MAE 5.78 → 5.59 (group-mean baseline 9.0).
3. **Hex-device RMS ≈ 1.37× the old device's** (HR-vs-RMS slope ratio on the same athletes) — the v16
   BMI+slope model needs that rescale.

## VO2max (final = mean of lab HR+Rf model and RMS-calibrated v16 model)
| Athlete | HR+Rf model | v16 (BMI + HR/RMS slope) | **Final** | Lab (2025) | Confidence |
|---|---|---|---|---|---|
| Sarabeshwar L | 46.7 | 50.4 | **48.6** | 50.6 | medium |
| Mithra M R | 43.7 | 64.8 | **54.2** | 50.0 | low (40 kg female, outside v16 range) |
| Boopathi R | 51.9 | 57.1 | **54.5** | – | medium (profile assumed) |
| Joseph K J | 59.8 | 51.2 | **55.5** | – | low (profile assumed, max HR 96) |

Boopathi and Joseph profiles are assumed (M, 22 y, 65 kg, 172 cm) — edit `PROFILE` in step 4.
