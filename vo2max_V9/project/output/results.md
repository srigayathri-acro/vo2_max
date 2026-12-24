# Results (generated from the output files; do not edit by hand)

## Verdict

With n = 10 athletes (leave-one-athlete-out), RMSE in mL/kg/min: predict-the-mean **7.0**, anthropometrics only **7.8**, Design 1 **7.3** (r = -0.87), Design 2 **7.0** (r = 0.12).
**Neither wearable design beats the predict-the-mean baseline or the anthropometric baseline** (bootstrap 95 % CI of the RMSE difference includes 0 or is positive in every comparison). On this data the wearable HR + accelerometer-RMS pulse index does not predict VO2max.

## LOSO per athlete (target = label VO2max, mL/kg/min)

| person          |   target |   pred_d1 |   err_pred_d1 |   pred_d2 |   err_pred_d2 |   anthro |   err_anthro |   mean_baseline |   err_mean_baseline |
|:----------------|---------:|----------:|--------------:|----------:|--------------:|---------:|-------------:|----------------:|--------------------:|
| Sarabeshwar L   |     50.6 |      52.3 |           1.7 |      53.3 |           2.7 |     51.1 |          0.5 |            53.1 |                 2.5 |
| Gokul Krishna   |     47.1 |      53.6 |           6.5 |      54.8 |           7.7 |     54.3 |          7.2 |            53.5 |                 6.4 |
| Vignesh V       |     56.3 |      51.8 |          -4.5 |      54.5 |          -1.8 |     50.9 |         -5.4 |            52.4 |                -3.9 |
| Nirmal Kumar    |     61.5 |      52.1 |          -9.4 |      51.6 |          -9.9 |     49.2 |        -12.3 |            51.9 |                -9.6 |
| Manoj Kumar S   |     45.4 |      54.6 |           9.2 |      51.7 |           6.3 |     54.7 |          9.3 |            53.7 |                 8.3 |
| Ajay D          |     59.4 |      51.8 |          -7.6 |      52.7 |          -6.7 |     52.3 |         -7.1 |            52.1 |                -7.3 |
| Akash Raj       |     57   |      51.8 |          -5.2 |      54.2 |          -2.8 |     53.2 |         -3.8 |            52.4 |                -4.6 |
| Jayaraman T     |     58.8 |      51.7 |          -7.1 |      52.3 |          -6.5 |     53.4 |         -5.4 |            52.2 |                -6.6 |
| Mithra M R      |     50   |      54.3 |           4.3 |      40.9 |          -9.1 |     52.2 |          2.2 |            53.1 |                 3.1 |
| Yuvan Shravan S |     42.2 |      54.2 |          12   |      52.7 |          10.5 |     56.1 |         13.9 |            54   |                11.8 |

## Overall LOSO metrics (bias = predicted - measured; 95 % bootstrap CI over athletes)

| method                                   |   n |   bias |   mae |   mae_pct |   rmse |   rmse_pct |   pearson_r |     r2 |   loa_low |   loa_high | rmse_ci95    | pearson_r_ci95   |
|:-----------------------------------------|----:|-------:|------:|----------:|-------:|-----------:|------------:|-------:|----------:|-----------:|:-------------|:-----------------|
| Design 1 (primary: lab eq + calibration) |  10 |  -0.01 |  6.75 |     13.17 |   7.32 |      13.85 |       -0.87 |  -0.35 |    -15.13 |      15.11 | 5.48..8.94   | -0.97..-0.72     |
| Design 1, scale only (c)                 |  10 |  -4.55 | 20.7  |     38.55 |  29.69 |      56.19 |       -0.19 | -21.18 |    -65.16 |      56.06 | 12.41..46.47 | -0.88..0.10      |
| Design 1, scale+offset (c,d)             |  10 |  -7.55 | 13.7  |     27.17 |  25.14 |      47.59 |        0.12 | -14.91 |    -57.1  |      41.99 | 5.92..42.36  | -0.99..0.57      |
| Design 1, power (c,p)                    |  10 |  -0.01 |  6.75 |     13.17 |   7.32 |      13.85 |       -0.87 |  -0.35 |    -15.13 |      15.11 | 5.48..8.94   | -0.97..-0.72     |
| Design 1, time-weighted                  |  10 |   1.01 |  7.84 |     15.29 |   9.2  |      17.41 |       -0.31 |  -1.13 |    -17.88 |      19.9  | 5.74..11.88  | -0.85..0.34      |
| Design 2 (direct, class mean)            |  10 |  -0.95 |  6.4  |     12.52 |   7.04 |      13.33 |        0.12 |  -0.25 |    -15.37 |      13.47 | 5.27..8.55   | -0.62..0.57      |
| Design 2 (direct, time-weighted)         |  10 |  -1.76 |  7.31 |     14.39 |   8.62 |      16.32 |        0.16 |  -0.87 |    -19.2  |      15.68 | 5.33..11.87  | -0.54..0.69      |
| Anthropometrics only                     |  10 |  -0.1  |  6.72 |     13.16 |   7.81 |      14.79 |       -0.73 |  -0.54 |    -16.24 |      16.04 | 5.18..10.11  | -0.95..-0.11     |
| Predict the mean                         |  10 |  -0    |  6.41 |     12.51 |   7    |      13.26 |       -1    |  -0.23 |    -14.47 |      14.47 | 5.16..8.69   | -1.00..-1.00     |

Design 1 variants: 'scale only' = one parameter c; 'scale+offset' = c and d; 'power' = c * (RMS/HR)^p. The power variant was added AFTER the 1-parameter variant failed, so it is a post-hoc choice (and its fitted exponent is on the lower grid edge, i.e. it degenerates to ~constant prediction).

**Reading r in LOSO tables:** a (near-)constant prediction built from the other nine labels moves opposite to the held-out label, so 'predict the mean' shows r = -1 and any prediction that collapses to the training mean shows a strongly negative r. Negative r here is a leave-one-out artefact of a no-information model, not evidence of an inverse physiological relation.

### Paired bootstrap of RMSE(method) - RMSE(baseline) (negative = method better)

| method             | versus               |   rmse_diff |   ci_low |   ci_high | beats   |
|:-------------------|:---------------------|------------:|---------:|----------:|:--------|
| Design 1 (primary) | Predict the mean     |        0.31 |     0.07 |      0.57 | False   |
| Design 1 (primary) | Anthropometrics only |       -0.49 |    -1.39 |      0.65 | False   |
| Design 2           | Predict the mean     |        0.04 |    -1.01 |      1.45 | False   |
| Design 2           | Anthropometrics only |       -0.77 |    -2.11 |      1.07 | False   |

## Per-class LOSO metrics (each class's own equation, athlete level)

| design   | cls       |   n |   bias |   mae |   rmse |   pearson_r |     r2 |
|:---------|:----------|----:|-------:|------:|-------:|------------:|-------:|
| Design 1 | sedentary |  10 |  25.4  | 25.4  |  26.59 |       -0.65 | -16.79 |
| Design 1 | moderate  |  10 |  -9.78 | 10.3  |  12.14 |       -0.94 |  -2.71 |
| Design 1 | vigorous  |  10 | -15.65 | 15.65 |  17.21 |       -0.43 |  -6.45 |
| Design 2 | sedentary |  10 |  -0.05 |  7.4  |   8.36 |       -0.65 |  -0.76 |
| Design 2 | moderate  |  10 |  -0.12 |  4.28 |   5.43 |        0.54 |   0.26 |
| Design 2 | vigorous  |  10 |  -2.67 |  8.82 |  11.02 |        0.07 |  -2.05 |

## Sensitivity: exclusions of the two suspicious athletes (RMSE and r of LOSO predictions)

| scenario                                  |   n |   D1_rmse |   D1_r |   D2_rmse |   D2_r |   anthro_rmse |   anthro_r |   mean_rmse |   mean_r |
|:------------------------------------------|----:|----------:|-------:|----------:|-------:|--------------:|-----------:|------------:|---------:|
| all 10 athletes                           |  10 |      7.32 |  -0.87 |      7.04 |   0.12 |          7.81 |      -0.73 |        7    |       -1 |
| without Mithra M R (RMS scale x11)        |   9 |      7.67 |  -0.93 |      7.45 |  -0.25 |          9.6  |      -0.32 |        7.39 |       -1 |
| without Manoj Kumar S (label vs CPET -14) |   9 |      7.07 |  -0.85 |      7.54 |   0.05 |          8    |      -0.64 |        6.87 |       -1 |
| without both                              |   8 |      7.41 |  -0.94 |      8.13 |  -0.6  |          7.92 |      -0.4  |        7.24 |       -1 |

## Is there any raw signal? Correlation of athlete-level predictors with the label (n = 10, descriptive, no model)

| predictor              |   n |   pearson_r |   pearson_p |   spearman_rho |   spearman_p |
|:-----------------------|----:|------------:|------------:|---------------:|-------------:|
| overall mean pulse     |  10 |      -0.169 |       0.641 |         -0.248 |        0.489 |
| mean HR                |  10 |       0.533 |       0.112 |          0.321 |        0.365 |
| resting HR (readiness) |  10 |       0.197 |       0.586 |          0.042 |        0.907 |
| observed HRmax         |  10 |       0.093 |       0.798 |          0.188 |        0.603 |
| pulse in sedentary     |  10 |      -0.152 |       0.674 |         -0.188 |        0.603 |
| pulse in moderate      |  10 |      -0.698 |       0.025 |         -0.673 |        0.033 |
| pulse in vigorous      |  10 |      -0.166 |       0.646 |         -0.309 |        0.385 |

## Fold parameters (thresholds, %HRR bounds, calibration)

| held_out        | hrr_bounds                                | rms_thr                                  | thr_method   |   n_lab_tests |   lab_tests_removed_for_leakage |   c_class_p1 |   c_class_p2 |   d_class_p2 |   c_class_pw |   p_class_pw |
|:----------------|:------------------------------------------|:-----------------------------------------|:-------------|--------------:|--------------------------------:|-------------:|-------------:|-------------:|-------------:|-------------:|
| Sarabeshwar L   | (0.20000000000000007, 0.5000000000000002) | (23.062041666669028, 51.378833333332295) | proxy_grid   |            57 |                               1 |        0.267 |       -0.023 |       57.823 |        0.172 |          0.1 |
| Gokul Krishna   | (0.20000000000000007, 0.5000000000000002) | (19.890072916666668, 47.48660416666753)  | proxy_grid   |            57 |                               0 |        0.279 |       -0.024 |       58.245 |        0.175 |          0.1 |
| Vignesh V       | (0.20000000000000007, 0.5000000000000002) | (20.858531249998304, 55.4638958333324)   | proxy_grid   |            56 |                               1 |        0.257 |       -0.017 |       56.11  |        0.173 |          0.1 |
| Nirmal Kumar    | (0.20000000000000007, 0.5000000000000002) | (20.844093749999864, 55.59194791666672)  | proxy_grid   |            56 |                               1 |        0.263 |       -0.014 |       54.789 |        0.169 |          0.1 |
| Manoj Kumar S   | (0.20000000000000007, 0.5000000000000002) | (18.792999999999232, 52.186775000000345) | proxy_grid   |            56 |                               1 |        0.273 |       -0.022 |       58.368 |        0.174 |          0.1 |
| Ajay D          | (0.20000000000000007, 0.5000000000000002) | (20.858947916666786, 56.61793125000029)  | proxy_grid   |            57 |                               1 |        0.261 |       -0.019 |       56.326 |        0.169 |          0.1 |
| Akash Raj       | (0.20000000000000007, 0.5000000000000002) | (24.993916666665463, 55.31783958333304)  | proxy_grid   |            57 |                               1 |        0.256 |       -0.018 |       56.543 |        0.169 |          0.1 |
| Jayaraman T     | (0.20000000000000007, 0.5000000000000002) | (21.711395833334883, 51.038791666666654) | proxy_grid   |            57 |                               0 |        0.265 |       -0.017 |       55.854 |        0.17  |          0.1 |
| Mithra M R      | (0.20000000000000007, 0.5000000000000002) | (20.394739583331265, 51.33609375000001)  | proxy_grid   |            57 |                               0 |        0.366 |       -0.375 |      109.013 |        0.174 |          0.1 |
| Yuvan Shravan S | (0.20000000000000007, 0.5000000000000002) | (20.862520833331928, 55.60885000000011)  | proxy_grid   |            57 |                               0 |        0.27  |       -0.024 |       59.104 |        0.176 |          0.1 |

## Lab stage (leave-one-person-out over lab tests)

| scope                   |   n |   bias |   mae |   mae_pct |   rmse |   rmse_pct |   pearson_r |   r2 | rmse_ci95   | r_ci95     |
|:------------------------|----:|-------:|------:|----------:|-------:|-----------:|------------:|-----:|:------------|:-----------|
| overall (class mean)    |  57 |   0.03 |  3.95 |      9.68 |   5.15 |      11.83 |        0.86 | 0.73 | 4.12..6.15  | 0.80..0.91 |
| overall (time weighted) |  57 |   0.22 |  3.62 |      8.86 |   4.63 |      10.65 |        0.89 | 0.79 | 3.68..5.65  | 0.85..0.93 |
| sedentary               |  12 |   0.16 |  5.76 |     14.15 |   6.78 |      14.58 |        0.82 | 0.67 | 4.72..8.79  | 0.67..0.93 |
| moderate                |  29 |  -0.02 |  5.92 |     14.73 |   7.83 |      18.62 |        0.66 | 0.44 | 5.57..9.97  | 0.37..0.84 |
| vigorous                |  56 |   0.03 |  3.29 |      7.37 |   4.17 |       9.5  |        0.9  | 0.81 | 3.33..4.97  | 0.86..0.94 |

Lab equations on all training tests (VO2max mL/kg/min = a + b * O2-pulse in mL/kg/beat):

| cls       |      a |       b |   n |     r |   rmse_fit | usable   |
|:----------|-------:|--------:|----:|------:|-----------:|:---------|
| sedentary |  7.411 | 509.299 |  12 | 0.863 |      5.922 | True     |
| moderate  | -9.756 | 344.523 |  29 | 0.708 |      7.375 | True     |
| vigorous  | -0.129 | 208.452 |  56 | 0.911 |      3.994 | True     |

10 lab tests were excluded from lab training (listed, never silent):

| test_id                                               | exclude_reason      |
|:------------------------------------------------------|:--------------------|
| 100,200H Sri Ashwath 20250307 CPET BxB_20250326102734 | peak RER 0.95 < 1.1 |
| 200,400m Niruba 20250219 CPET BxB_20250923145655      | peak RER 1.09 < 1.1 |
| 200m Gokul V 20250103 CPET BxB_20250924184055         | peak RER 1.08 < 1.1 |
| Amin Ketan 20240712 CPET BxB_20251224174226           | peak RER 1.06 < 1.1 |
| chourasia Salil 20231021 CPET                         | peak RER 0.74 < 1.1 |
| Iyer Shivan 20231110 CPET                             | peak RER 1.05 < 1.1 |
| Nanda Prateek 20231021 CPET                           | peak RER 1.03 < 1.1 |
| panda pranat 20231026 CPET BxB_20260112155015         | peak RER 1.01 < 1.1 |
| Patil Sheetal  20231017 CPET                          | peak RER 1.00 < 1.1 |
| Sasikumar Sritha 20240725 CPET                        | peak RER 1.00 < 1.1 |

## Hold-out (holdout_400m, lab stage only)

| test_id                                                    |   measured |   pred_class |   pred_time |   error_class |   rer_peak | flagged   |
|:-----------------------------------------------------------|-----------:|-------------:|------------:|--------------:|-----------:|:----------|
| 400 m Akash Raj 20250624 CPET BxB_20250923151619           |       58.1 |         44.8 |        49.5 |         -13.2 |        1.1 | False     |
| 400m Gnanadhesik M Excel file                              |       65.6 |         53.2 |        57   |         -12.3 |        1.1 | True      |
| 400m Naganathan pandi 20250311 CPET BxB_20250326103612 (1) |       65.5 |         50.8 |        54.3 |         -14.7 |        1.2 | False     |
| 400m Rahul Balaji Excel file (1)                           |       57.1 |         39.3 |        43.9 |         -17.8 |        1.2 | False     |
| 400m Vasan C 20250311 CPET BxB_20250923151924              |       67.5 |         67.3 |        66.2 |          -0.2 |        1.3 | False     |
| 400m Vasan C Excel file (1)                                |       55.2 |         59.7 |        58.4 |           4.5 |        1.3 | False     |
| D Ajay 20250303 CPET BxB_20250519152435 (2)                |       60.2 |         58.4 |        61   |          -1.7 |        1.2 | False     |
| L Sarabeshwar 20250125 CPET BxB_20250923145205             |       52   |         49.8 |        47.7 |          -2.2 |        1.2 | False     |

| subset                | aggregation   |   bias |   mae |   mae_pct |   rmse |   rmse_pct |   pearson_r |    r2 | rmse_ci95   |
|:----------------------|:--------------|-------:|------:|----------:|-------:|-----------:|------------:|------:|:------------|
| all hold-out tests    | class mean    |  -7.21 |  8.34 |     13.84 |  10.53 |      17.51 |        0.43 | -3.1  | 6.03..13.85 |
| all hold-out tests    | time weighted |  -5.39 |  6.39 |     10.67 |   7.72 |      12.84 |        0.62 | -1.2  | 4.73..10.13 |
| peak RER >= 1.10 only | class mean    |  -6.48 |  7.77 |     13.14 |  10.25 |      17.26 |        0.46 | -3.02 | 5.24..14.00 |
| peak RER >= 1.10 only | time weighted |  -4.94 |  6.08 |     10.33 |   7.59 |      12.78 |        0.62 | -1.21 | 3.73..10.32 |

Mean-of-training baseline RMSE on the same tests: 17.42. Hold-out persons that also appear in lab training (same DOB): none.

## Paired accelerometer + CPET diagnostic (n tests shown; NOT used for training)

| person        | test                                           |   coverage |   n_bins |   pearson_rms_vo2 |   spearman_rms_vo2 |   pearson_pulse_o2pulse |   c_through_origin |   r2_through_origin |   rms_median_below_9mets |   rms_median_at_or_above_9mets |   rms_cv_at_or_above_9mets | vo2_range_at_or_above_9mets   |
|:--------------|:-----------------------------------------------|-----------:|---------:|------------------:|-------------------:|------------------------:|-------------------:|--------------------:|-------------------------:|-------------------------------:|---------------------------:|:------------------------------|
| Sarabeshwar L | L Sarabeshwar 20250125 CPET BxB_20250923145205 |          1 |      134 |             0.894 |              0.718 |                   0.881 |              0.085 |              -0.547 |                  104.866 |                        525.051 |                      0.145 | 32-52                         |

## Limitations

- n = 10 athletes with one label each; the labels span only ~42-62 mL/kg/min (SD ~6.6). Any LOSO metric has very wide uncertainty (see CIs).
- No simultaneous accelerometer + CPET data (one test of one athlete only), so RMS cannot be mapped to VO2 / O2-pulse directly; the link is inferred through HR and labels.
- RMS is an undocumented unit; one athlete (Mithra M R) has ~11x larger RMS (different placement/processing), so pooled thresholds are invalid for her.
- Wearable data are training sessions only (not free-living 24 h): intensity mix differs by athlete's training content, not only fitness.
- HR lags RMS by ~30-60 s; window-wise RMS/HR is not lag-compensated.
- One label (Manoj Kumar S, 45.4) disagrees with his own CPET (~60) by ~14 mL/kg/min; labels equal the device's end-of-test `Results` value, not the 30-s peak.
- Treadmill grade protocols (Astrand/Balke) raise VO2 without raising accelerometer RMS (RMS saturates), which breaks RMS-based intensity.
- Sprint athletes (anaerobic training) vs lab equations from mixed (largely non-athlete) Balke tests: population shift.
