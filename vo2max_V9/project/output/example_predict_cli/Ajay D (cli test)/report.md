# VO2max prediction - Ajay D (cli test)

Model version `0.1.0+16a603b4` (trained 2026-11-18T11:30:52, 10 athletes, 57 lab tests).

> **Read this first.** In leave-one-athlete-out validation on the 10 training athletes, no wearable-based model was more accurate than simply predicting the training mean (see output/results.md). Treat these numbers as exploratory, not as a measurement.

## Data

- Sessions used: 232; valid hours: 355.5; valid 60-s windows: 127976
- HR range 35-196 bpm; RMS median 44, p95 450 (a.u.)
- RMS class thresholds: 20.7, 55.8 -> sedentary, moderate, vigorous

## Predictions

| method                                             |   prediction | unit      | model_version   |
|:---------------------------------------------------|-------------:|:----------|:----------------|
| Design 1 (lab equations + calibration), class mean |         52.5 | ml/kg/min | 0.1.0+16a603b4  |
| Design 1, time-weighted                            |         53.5 | ml/kg/min | 0.1.0+16a603b4  |
| Design 2 (direct per-class RMS/HR), class mean     |         53.5 | ml/kg/min | 0.1.0+16a603b4  |
| Design 2, time-weighted                            |         53.4 | ml/kg/min | 0.1.0+16a603b4  |
| Mean of training labels (no information)           |         52.8 | ml/kg/min | 0.1.0+16a603b4  |
| Anthropometrics only (ridge)                       |         54.8 | ml/kg/min | 0.1.0+16a603b4  |

## Class summary

| class     |   n_windows |   mean_hr |   mean_rms |   mean_pulse |   mean_pred_design1 |   mean_pred_design2 |   share_of_time |
|:----------|------------:|----------:|-----------:|-------------:|--------------------:|--------------------:|----------------:|
| sedentary |       33382 |   102.65  |     10.585 |        0.104 |              75.543 |              53.404 |           0.261 |
| moderate  |       40731 |   113.568 |     35.651 |        0.321 |              42.846 |              54.221 |           0.318 |
| vigorous  |       53863 |   129.858 |    210.01  |        1.61  |              36.423 |              52.896 |           0.421 |
