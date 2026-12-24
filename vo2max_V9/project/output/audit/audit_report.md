# Data audit report

Generated 2026-11-19 09:22. Data root: `D:\VO2 estimation\vo2max_V9\project\data`

## 1. Folder tree, file counts, sizes

```
Balke protocol datasets/  (56 entries)
cpet_train/  (12 entries)
holdout_400m/  (9 entries)
labels.csv
paired/  (1 entries)
train datset.zip
wearable/  (39 entries)
```

| item                     |   files |   size_MB |
|:-------------------------|--------:|----------:|
| Balke protocol datasets/ |      56 |     15.35 |
| cpet_train/              |      12 |      3.73 |
| holdout_400m/            |       9 |      3.18 |
| labels.csv               |       1 |      0    |
| paired/                  |       1 |      0    |
| train datset.zip         |       1 |     20.83 |
| wearable/                |     244 |    111.15 |

- `train datset.zip`: 75 files identical (by path+size) to folders already present, 0 differ, 0 not present elsewhere.

## 2. Lab CPET files

- Files: 75 ({'balke': 56, 'cpet_train': 11, 'holdout': 8}). All have sheets `Data` + `Results`; header row index [0]; breath-by-breath, median dt 2.0 s (range 1.0-3.0 s).
- Units row: VO2 `mL/min`, VO2/Kg `mL/min/Kg`, HR `bpm`. RER column is called `RQ`. METs column present.
- Missing HR (breaths): median 0.0 %, max 9.0 % (HR typically absent in the first breaths). Missing VO2: max 0.00 %.
- Time-resolved `Speed` (km/h) and `Grade` (%) columns in the `Data` sheet: 75/75 files (also Phase, Cadence, GPS columns). No power column (treadmill tests). Speed/Grade are NOT used by the model (the wearable has no equivalent).
- `VO2/Kg` column vs VO2/body mass: max abs difference of the 30-s-peak = 0.00 mL/kg/min.
- Measured VO2max (highest 30-s rolling mean) range 22.9-69.3 mL/kg/min.
- Maximal-criteria flags: peak RER < 1.1: **11/75** tests; no VO2 plateau (<150 mL/min rise over last 60 s): **35/75**; both: 8. The device's own `Maximal Effort` flag reads `{'Unconfirmed': 75}`.
- Protocols: {'Netrin_balke': 55, 'Astrand_Acro': 17, 'Astrand': 1, 'Sprint (VO2 max)': 1, 'Acro Ramp 16': 1}. Ergometer: {'COSMED Treadmill v4 (Kmh)': 75}.

Tests failing peak RER (flagged; excluded from lab TRAINING by default, see `cpet.exclude_if_rer_below`):

| set        | file                                                       |   rer_peak_30s |   vo2max_ml_kg_min | no_plateau   |
|:-----------|:-----------------------------------------------------------|---------------:|-------------------:|:-------------|
| cpet_train | 100,200H Sri Ashwath 20250307 CPET BxB_20250326102734.xlsx |           0.95 |              69.31 | True         |
| cpet_train | 200,400m Niruba 20250219 CPET BxB_20250923145655.xlsx      |           1.09 |              56.16 | False        |
| cpet_train | 200m Gokul V 20250103 CPET BxB_20250924184055.xlsx         |           1.08 |              47.28 | True         |
| balke      | Amin Ketan 20240712 CPET BxB_20251224174226.xlsx           |           1.06 |              46.37 | True         |
| balke      | chourasia Salil 20231021 CPET.xlsx                         |           0.74 |              55.03 | True         |
| balke      | Iyer Shivan 20231110 CPET.xlsx                             |           1.05 |              50.09 | True         |
| balke      | Nanda Prateek 20231021 CPET.xlsx                           |           1.03 |              40.97 | True         |
| balke      | panda pranat 20231026 CPET BxB_20260112155015.xlsx         |           1.01 |              53.12 | True         |
| balke      | Patil Sheetal  20231017 CPET.xlsx                          |           1    |              30.34 | False        |
| balke      | Sasikumar Sritha 20240725 CPET.xlsx                        |           1    |              38.07 | False        |
| holdout    | 400m Gnanadhesik M Excel file.xlsx                         |           1.06 |              65.56 | True         |

Repeat tests of the same person (same DOB+sex) - grouped together in every CV:

| set        | file                                               | group        |   vo2max_ml_kg_min |
|:-----------|:---------------------------------------------------|:-------------|-------------------:|
| cpet_train | 200m Gokul V 20250103 CPET BxB_20250924184055.xlsx | 23-11-2001|M |              47.28 |
| cpet_train | 200m Gokul V @2.xlsm                               | 23-11-2001|M |              50.96 |
| holdout    | 400m Vasan C 20250311 CPET BxB_20250923151924.xlsx | 30-01-2004|M |              67.52 |
| holdout    | 400m Vasan C Excel file (1).xlsx                   | 30-01-2004|M |              55.24 |

## 3. Labels

File `labels.csv` columns: ['person_id', 'vo2max', 'age', 'resting_hr', 'sex', 'weight_kg', 'height_cm']; 10 athletes.

| person_id       |   vo2max |   age |   resting_hr | sex   |   weight_kg |   height_cm |
|:----------------|---------:|------:|-------------:|:------|------------:|------------:|
| Sarabeshwar L   |     50.6 |    23 |           59 | M     |        67.8 |       168   |
| Gokul Krishna   |     47.1 |    21 |          nan | M     |        67   |       180   |
| Vignesh V       |     56.3 |    19 |           52 | M     |        60   |       177   |
| Nirmal Kumar    |     61.5 |    19 |           89 | M     |        61.2 |       177.8 |
| Manoj Kumar S   |     45.4 |    22 |           53 | M     |        64.8 |       178   |
| Ajay D          |     59.4 |    23 |           51 | M     |        77   |       185   |
| Akash Raj       |     57   |    23 |           53 | M     |        73   |       181   |
| Jayaraman T     |     58.8 |    22 |           55 | M     |        67.5 |       182   |
| Mithra M R      |     50   |    25 |           68 | F     |        40   |       157   |
| Yuvan Shravan S |     42.2 |    19 |           61 | M     |        70   |       178   |

- Missing values: {'resting_hr': 1}.
- Sex coding in file: {'M': 9, 'F': 1} -> numeric {'M': 1, 'F': 0}.
- VO2max label range 42.2-61.5 -> these are **mL/kg/min** (absolute mL/min would be ~2500-5000). Configured unit: `ml_kg_min`. Narrow range (SD 6.6).

### Label vs CPET (name match + anthropometric agreement)

| person        | file                                                         | set        | name_match   |   weight_cpet |   weight_label |   height_cpet |   height_label |   age_cpet |   age_label | anthro_agree   |   vo2max_cpet_30s |   vo2max_cpet_results_max |   vo2max_label |   label_minus_cpet |   label_minus_results_max |   rer_peak |
|:--------------|:-------------------------------------------------------------|:-----------|:-------------|--------------:|---------------:|--------------:|---------------:|-----------:|------------:|:---------------|------------------:|--------------------------:|---------------:|-------------------:|--------------------------:|-----------:|
| Sarabeshwar L | L Sarabeshwar 20250125 CPET BxB_20250923145205.xlsm          | holdout    | full         |         65.7  |           67.8 |         170.2 |          168   |       21.7 |          23 | True           |             52    |                      50.6 |           50.6 |              -1.4  |                       0   |       1.23 |
| Vignesh V     | 200,400m Vignesh M 20250131 CPET BxB_20250326110745.xlsx     | cpet_train | partial      |         69.7  |           60   |         178.2 |          177   |       26.4 |          19 | False          |             57.98 |                      56.3 |           56.3 |              -1.68 |                       0   |       1.26 |
| Nirmal Kumar  | 100 m Nirmal Kumar 20250131 CPET BxB_20250326102650 (1).xlsm | cpet_train | full         |         54.8  |           61.2 |         177.2 |          177.8 |       18.1 |          19 | False          |             65.76 |                      61.5 |           61.5 |              -4.26 |                       0   |       1.16 |
| Manoj Kumar S | 200,400m Manoj Kumar (1).xlsx                                | cpet_train | partial      |         61.4  |           64.8 |         177.9 |          178   |       21.1 |          22 | False          |             61.28 |                      59.6 |           45.4 |             -15.88 |                     -14.2 |       1.24 |
| Ajay D        | D Ajay 20250303 CPET BxB_20250519152435 (2).xlsx             | holdout    | full         |         74.5  |           77   |         183.8 |          185   |       22.3 |          23 | True           |             60.17 |                      59.4 |           59.4 |              -0.77 |                       0   |       1.18 |
| Akash Raj     | 400 m Akash Raj 20250624 CPET BxB_20250923151619.xlsx        | holdout    | full         |         72.95 |           73   |         181.1 |          181   |       22.6 |          23 | True           |             58.06 |                      57   |           57   |              -1.06 |                       0   |       1.13 |

- Link confirmed by name AND weight/height (+-3): 3 test(s). For these, label - CPET = [-1.4, -0.77, -1.06] mL/kg/min.
- **The label equals the `Results`-sheet `Max` VO2/Kg of the linked CPET file (within 0.15) in 5/6 linked tests** (['Sarabeshwar L', 'Vignesh V', 'Nirmal Kumar', 'Ajay D', 'Akash Raj']), i.e. the label is the device-reported end-of-test value, not the 30-s rolling peak. That value is on average -4.2 mL/kg/min vs the 30-s peak. Exceptions: [['Manoj Kumar S', 45.4, 59.6]].

## 4. Wearable data

- Layout: one folder per athlete; zips of per-session CSVs (`athlete_id, session_id, timestamp, value`) for `Accelerometer-RMS`, `Corrected-HR-Training-Sessions`, `HR-Quality-*`, `Corrected-HR-Readiness-*` (+ `Raw-HR` for the last month only) and per-session `Training-Metrics` / `Readiness-Metrics` CSVs.
- Timestamps: ISO-8601 in **UTC** (`+00:00`); the metric CSVs carry `timezone_offset` = +05:30 (IST). All maths in UTC epoch seconds.
- Sampling: RMS every 3 s (regular); corrected HR ~3 s with gaps (HR >30 s gaps counted below); HR-Quality one value per ~60 s (0-1, semantics undocumented -> not used).
- Accelerometer-RMS exists **only for training sessions**; readiness sessions (~2.5 min morning, rest HR) have HR only.
- RMS unit is not stated in the export (values 0 to ~3000 per 3 s); treated as an arbitrary activity-intensity unit, never converted to g.
- Folders: 38 (38). Labelled athletes: 10. Athlete IDs inside files identify people: `S Yuvan Saravan` and `Yuvan Shravan S` both carry athlete_id 21 -> one person (alias configured, merged).
- Duplicates dropped (same session+timestamp, mainly overlapping/duplicated zips): 156523 rows.

### Labelled athletes

| person          |   n_sessions |   raw_hours |   valid_hours | pass_min_hours   |   hr_min |   hr_p50 |   hr_max_obs |   rms_p50 |   rms_p95 |   rms_max |   n_gaps_gt30s_hr |   rest_hr_readiness |   xcorr_r_lag0_median |   xcorr_best_lag_s_median |   xcorr_r_best_median |
|:----------------|-------------:|------------:|--------------:|:-----------------|---------:|---------:|-------------:|----------:|----------:|----------:|------------------:|--------------------:|----------------------:|--------------------------:|----------------------:|
| Ajay D          |          232 |      374.56 |        355.49 | True             |    35    |   115.52 |       180.39 |     43.92 |    450.22 |   1332.75 |               166 |               55.83 |                  0.47 |                        40 |                  0.7  |
| Akash Raj       |          106 |      180.56 |        171.1  | True             |    35.01 |   127.21 |       178.12 |     53.86 |    433.86 |   1385.69 |                74 |               60.8  |                  0.41 |                        40 |                  0.59 |
| Gokul Krishna   |          231 |      333.44 |        323.65 | True             |    35.14 |   122.61 |       187.83 |     48.44 |    382.49 |   1124.27 |                77 |               58.98 |                  0.46 |                        40 |                  0.63 |
| Jayaraman T     |          288 |      459.6  |        449.38 | True             |    54.64 |   114.4  |       183.47 |     37.21 |    323.27 |   1137.5  |                35 |               59.23 |                  0.56 |                        30 |                  0.69 |
| Manoj Kumar S   |          280 |      496.79 |        479.36 | True             |    35    |   111.68 |       177.48 |     62.78 |    354.79 |   1258.03 |               119 |               56.06 |                  0.48 |                        40 |                  0.62 |
| Mithra M R      |          216 |      278.85 |        266.13 | True             |    35.01 |   121.4  |       190.47 |    549.74 |    863.3  |   1105.6  |               106 |               70.36 |                  0.83 |                        40 |                  0.9  |
| Nirmal Kumar    |           31 |       65.24 |         64.59 | True             |    87.76 |   120.43 |       180.11 |     44.43 |    291.66 |   1157.35 |                 0 |               89.59 |                  0.5  |                        40 |                  0.75 |
| Yuvan Shravan S |           43 |       89.39 |         86.42 | True             |    42.43 |    98.26 |       171.34 |     35.01 |    304.39 |   1991.47 |                23 |               69.18 |                  0.49 |                        40 |                  0.64 |
| Sarabeshwar L   |          324 |      582.59 |        568.87 | True             |    35.11 |   103.83 |       186.28 |     33.22 |    304.65 |    988.6  |               120 |               60.78 |                  0.56 |                        30 |                  0.7  |
| Vignesh V       |           52 |      102.88 |        101.44 | True             |    56.58 |   119.6  |       178.01 |     48.1  |    337.74 |   1209.96 |                 2 |               56.54 |                  0.48 |                        40 |                  0.67 |

### Cleaning counts, labelled athletes

| person          |   hr_samples_raw |   hr_out_of_range |   hr_jump |   rms_negative |   rms_above_cap |   rms_nonwear |   n_duplicate_rows |
|:----------------|-----------------:|------------------:|----------:|---------------:|----------------:|--------------:|-------------------:|
| Ajay D          |           426582 |               137 |         0 |              0 |               0 |             0 |                  0 |
| Akash Raj       |           205743 |                13 |         0 |              0 |               0 |             0 |                  0 |
| Gokul Krishna   |           389561 |                51 |         0 |              0 |               0 |             0 |                  0 |
| Jayaraman T     |           537950 |                 0 |         0 |              0 |               0 |           130 |                  0 |
| Manoj Kumar S   |           574523 |               360 |         0 |              0 |               0 |             0 |                  0 |
| Mithra M R      |           320552 |               214 |         0 |              0 |               0 |             0 |              38527 |
| Nirmal Kumar    |            77549 |                 0 |         0 |              0 |               0 |             0 |              37839 |
| Yuvan Shravan S |           103411 |                 0 |         0 |              0 |               0 |             0 |                  0 |
| Sarabeshwar L   |           683977 |               131 |         0 |              0 |               0 |             0 |                  0 |
| Vignesh V       |           121596 |                 0 |         0 |              0 |               0 |             0 |              80157 |

### Unlabelled athletes (cannot be used for training/validation - no VO2max label)

| athlete             | athlete_ids   |   n_sessions |   valid_hours | pass_min_hours   |
|:--------------------|:--------------|-------------:|--------------:|:-----------------|
| Abinesh Murugesan   | [20]          |          343 |         670   | True             |
| Benish Jawahar      | [16]          |          335 |         365.7 | True             |
| Boopathi R          | [19256]       |           32 |          53   | True             |
| Dhanya Sri Anandraj | [40]          |          112 |         213.5 | True             |
| Evan Abishai        | [19]          |           35 |          58   | True             |
| Gokul V             | [4]           |          343 |         523.1 | True             |
| Harshal Patil       | [12112]       |           11 |          19.4 | False            |
| Ilavenil L S        | [38]          |          124 |         164.7 | True             |
| Josep K J           | [2004]        |          155 |         130.9 | True             |
| Kaustubh Vibhandik  | [14038]       |            3 |           4.6 | False            |
| Kaven SK            | [19257]       |           16 |          22.2 | False            |
| Madhanraj G         | [3197]        |           15 |          26.1 | False            |
| Maitery Patel       | [28643]       |            3 |           3.6 | False            |
| Niranjan S          | [14039]       |           11 |          15.3 | False            |
| Pragadesh sk        | [3490]        |            7 |          13   | False            |
| Preejith S P        | [1951]        |           12 |          15.9 | False            |
| Rahul Balaji        | [42]          |           26 |          27.3 | False            |
| Rahul Keerthiyan    | [11]          |           19 |          25.1 | False            |
| Rohit Vishnu        | [39]          |            1 |           2.4 | False            |
| Rukusai Eswar Sai   | [14037]       |           17 |          24.2 | False            |
| Shreyas Kini        | [14040]       |            4 |           3.9 | False            |
| Sri Gayathri        | [2]           |            5 |           3.8 | False            |
| Sriaswath           | [3476]        |           43 |          70   | True             |
| Surya Kewin Antony  | [35]          |           28 |          47.6 | True             |
| V G Masilamani      | [14041]       |            3 |           3.7 | False            |
| Vijay Rathinam      | [6170]        |           49 |          66   | True             |
| Vinith M            | [19258]       |           25 |          31.9 | False            |

- HR/RMS time alignment: start/end timestamps of HR and RMS of a session agree to a median of 0.0 s; overlap 1.00. But physiologically HR **lags** RMS: median best cross-correlation lag = 40 s (r at lag 0 = 0.55, at best lag = 0.70). Window-wise RMS/HR therefore mixes effort and delayed HR; not corrected (see limitations).

## 5. Paired data (simultaneous accelerometer + CPET)

- `paired/` folder: 0 files. Accelerometer-like columns in CPET sheets: 0.
- Wearable sessions overlapping a CPET test window (same person, test date/time IST -> UTC):

| person        | cpet_file                                                    | test_date   |   wearable_sessions_overlapping |   coverage_of_test | wearable_first_day   | wearable_last_day   |
|:--------------|:-------------------------------------------------------------|:------------|--------------------------------:|-------------------:|:---------------------|:--------------------|
| Nirmal Kumar  | 100 m Nirmal Kumar 20250131 CPET BxB_20250326102650 (1).xlsm | 31-01-2025  |                               0 |                  0 | 2026-07-16           | 2026-09-21          |
| Gokul V       | 200m Gokul V 20250103 CPET BxB_20250924184055.xlsx           | 03-01-2025  |                               0 |                  0 | 2025-01-02           | 2026-01-01          |
| Gokul V       | 200m Gokul V @2.xlsm                                         | 22-05-2025  |                               0 |                  0 | 2025-01-02           | 2026-01-01          |
| Akash Raj     | 400 m Akash Raj 20250624 CPET BxB_20250923151619.xlsx        | 24-06-2025  |                               0 |                  0 | 2025-06-24           | 2026-10-03          |
| Rahul Balaji  | 400m Rahul Balaji Excel file (1).xlsx                        | 24-06-2025  |                               0 |                  0 | 2026-07-23           | 2026-10-14          |
| Ajay D        | D Ajay 20250303 CPET BxB_20250519152435 (2).xlsx             | 03-03-2025  |                               0 |                  0 | 2025-03-07           | 2026-10-03          |
| Sarabeshwar L | L Sarabeshwar 20250125 CPET BxB_20250923145205.xlsm          | 25-01-2025  |                               1 |                  1 | 2025-01-07           | 2026-10-02          |

**`paired/` is empty, but 1 CPET test(s) are fully covered (>=80 % of the test) by a wearable training session (wearable worn during the CPET without being exported into `paired/`).** This is ONE test of ONE athlete (see table, coverage_of_test) -> a diagnostic only; it cannot support learning or validating a general RMS->VO2 mapping.

## 6. Fitness for the intended method

- Labelled athletes passing `min_valid_hours` = 32 h: **10/10** ({'Ajay D': 355.0, 'Akash Raj': 171.0, 'Gokul Krishna': 324.0, 'Jayaraman T': 449.0, 'Manoj Kumar S': 479.0, 'Mithra M R': 266.0, 'Nirmal Kumar': 65.0, 'Yuvan Shravan S': 86.0, 'Sarabeshwar L': 569.0, 'Vignesh V': 101.0}).
- Labelled athletes with label-complete anthropometrics: 10/10.
- Design chosen: **Design 1 (two-stage) with Design 2 as comparison and a paired-test diagnostic** (n_paired = 1, too few to train on).

## 7. Problems found

1. Nested archive: `train datset.zip`: 75 files identical (by path+size) to folders already present, 0 differ, 0 not present elsewhere. (not used; folders are read directly).
2. labels: resting_hr missing for ['Gokul Krishna'].
3. Label vs CPET discrepancy -14.2 mL/kg/min: `Manoj Kumar S` label 45.4 vs `200,400m Manoj Kumar (1).xlsx` Results-Max 59.6 (name match partial). Label used as given; sensitivity run recommended.
4. Label link doubtful: `Vignesh V` ~ `200,400m Vignesh M 20250131 CPET BxB_20250326110745.xlsx` (name partial, anthropometry agree=False).
5. Label link doubtful: `Nirmal Kumar` ~ `100 m Nirmal Kumar 20250131 CPET BxB_20250326102650 (1).xlsm` (name full, anthropometry agree=False).
6. Label link doubtful: `Manoj Kumar S` ~ `200,400m Manoj Kumar (1).xlsx` (name partial, anthropometry agree=False).
7. RMS scale anomaly: `Mithra M R` median window RMS = 550 vs 49 across all athletes (x11). Different sensor placement/firmware/unit? Pooled RMS thresholds cannot be valid for this athlete.
8. Accelerometer RMS unit is undocumented; thresholds and the RMS->O2-pulse scale are therefore learned, not physical.
9. Paired accelerometer+CPET data: only 1 test (one athlete). Design 1 remains necessary; the paired test is used as a diagnostic only.

## 8. Assumptions made (all configurable)

1. Label VO2max is relative (mL/kg/min); the lab O2-pulse is therefore also normalised per kg (`lab.o2pulse_normalisation: per_kg`).
2. The `labels.csv` VO2max is the target for the wearable stage as given (it is NOT recomputed from CPET files). For the lab stage the target is the highest 30-s rolling mean VO2 of each test.
3. HR lags RMS by ~30-60 s (physiology); pulse = mean RMS / mean HR inside the same 60-s window, no lag compensation.

Assumptions about window/clean thresholds, class bounds and HR reference are in `config.yaml` (`windowing`, `cleaning`, `classes`, `athletes`).