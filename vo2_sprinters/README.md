# Sprinter VO2 / VO2max from HR + movement RMS
Pipeline:  **HR + RMS -> reliable segments -> HR->VO2 model (ExtraTrees) -> VO2 and VO2max**,
plus a learned **RMS -> HR** relationship (ExtraTrees) for the chain RMS -> HR -> VO2.
Speed and grade are never used. Built for sprinters now; the same base model is the starting point for other sports.

## Folders
| Folder | What it does |
|---|---|
| `common/` | shared code: lab CPET loader (never reads Speed/Grade), wearable loader, causal features, calibration, metrics |
| `segmentation/` | `segmenter.py` reliable-segment detector (offline + real-time class), `run_segmentation.py` batch over all athletes |
| `training/` | `train_hr_vo2.py` (HR+profile -> VO2), `train_rms_hr.py` (RMS+profile -> HR), `train_sport.py` (other sports), `evaluate.py` |
| `prediction/` | `predict_batch.py` (files), `realtime.py` (streaming), `pipeline.py`, `validate_on_wearable.py` |
| `tools/` | `merge_hr_rms.py` (wearable zips -> one csv), `align_paired.py` (build paired CPET+wearable data for the future direct model) |
| `data/` | `cpet_train/` lab files for training - `holdout_400m/` test only, never trained on - `wearable/<Athlete>/` zips - `labels.csv` |
| `reference_results/` | outputs of my run, to compare with yours |

## Run order (your laptop)
```
pip install -r requirements.txt
# copy lab files -> data/cpet_train/ (100-200 m),  data/holdout_400m/ (400 m),  wearable zips -> data/wearable/<Athlete>/
python training/train_hr_vo2.py          # HR+profile -> VO2.  trains, cross-validates, tests on the 400 m set
python training/train_rms_hr.py          # RMS+profile -> HR.  also writes outputs/athlete_calibration.csv
python segmentation/run_segmentation.py  # reliable segments per athlete
python prediction/validate_on_wearable.py
python tests/test_all.py
```

## How each part works
**Reliable segment** (`config.py` holds every threshold). A sample is reliable when it passes all gates and >= 80 % of the last 60 s passed too:
HR steady (within 3 bpm of its 60 s mean and 2 bpm of its 30 s mean, 45-95 % of 220-age) - RMS present - RMS steady (30 s mean within 25 % of 60 s mean) - HR coherent with the movement (|HR - HR expected from RMS| within 2.5 x model error). The first minute and data gaps > 15 s never count. Past-only, so it works live.

**HR -> VO2.** ExtraTreesRegressor on age, sex, height, weight, BMI, 220-age, HR, HR/(220-age), HR averaged over the last 15/30/60 s and HR minus those averages. Target: VO2 mL/kg/min (breath data smoothed 20 s). VO2 is produced for every sample, flagged `reliable` or not.

**RMS -> HR.** ExtraTreesRegressor on the athlete-normalised RMS (RMS / that athlete's own 95th percentile, because raw RMS differs ~25x between athletes) now and averaged over 15/30/60/120/180 s, plus profile. Target: measured HR.

**VO2max** two estimates are reported: `vo2max_at_hrmax` (the HR->VO2 curve evaluated at the athlete's observed maximum HR, 99th percentile of their history) and `vo2max_peak_reliable` (highest 30 s average of VO2 inside reliable segments only).

## Your chain idea: RMS -> HR -> VO2
Built and available (`vo2_from_rms` column), and it works as a fallback when the HR sensor drops out. It can not add accuracy when HR is present: HR predicted from RMS is a noisier copy of the HR you already measured. The RMS -> HR link is also weak here: on athletes it had never seen, R2 = 0.19 (error 23 bpm vs 25.7 bpm for guessing the average); it is decent for some athletes (R2 0.5 for Ajay and Mithra) and negative for others. So RMS's useful job today is deciding which stretches to trust (and spotting HR that does not fit the movement), not predicting VO2. The coherence tolerance learned from that error is wide (57 bpm), so that gate only catches gross sensor faults.

## Input format (new data)
```
athlete_id,session_id,timestamp,hr,rms
A001,s1,0,90.0,50.0
A001,s1,3,90.8,53.2
```
`timestamp` seconds or ISO date-time (1-5 s spacing, your Netrin 3 s is ideal) - `hr` bpm (35-230 else treated as error) - `rms` exactly as the wearable exports it, same sensor/units as training (per-athlete scaling is automatic) - plus per athlete `age, sex (M/F), height_cm, weight_kg` via `profiles.csv` or the command line. `athlete_id` and `session_id` are optional labels, never model inputs. Rows from one sensor, in time order, one session at a time.
```
python prediction/predict_batch.py --input my.csv --profiles profiles.csv
```
Outputs `outputs/<name>_samples.csv` (every sample: reliable flag, VO2, expected HR) and `_summary.csv`.

## Real time
```python
from prediction.realtime import RealtimeSprintVO2
rt = RealtimeSprintVO2(profile=dict(age=22, sex="M", height_cm=178, weight_kg=65), athlete_id="Ajay D")  # loads calibration
o = rt.update(t, hr, rms)      # every 1-3 s; t in seconds
o["reliable"], o["vo2_ml_kg_min"], o["vo2max_at_hrmax"], o["vo2max_peak_reliable"]
```
Constant memory (200 s buffer); one object per athlete; equals the offline result exactly (tested). A segment can only be confirmed after ~60 s of steadiness, so `reliable` lags by about a minute. Give it `rms_ref` and `hr_max_obs` from `outputs/athlete_calibration.csv` (or pass `athlete_id`); without calibration it still runs but skips the RMS scale check and estimates HRmax from the session.

## Honest accuracy (my run on your data)
- **HR -> VO2 curve**, 400 m athletes never trained on (8 tests): R2 0.83, error 6.4 mL/kg/min RMSE (5.1 MAE), over-predicting by ~2 on average. Leave-athletes-out CV on the 11 training tests: R2 0.82, RMSE 6.4.
- **Reliable segments help the curve**: on the 400 m set, steady-HR samples (41 % of data) have RMSE 5.5 vs 6.4 for all samples. (Lab files have no RMS, so only the HR half of the gate could be tested against measured VO2.)
- **VO2max is the weak spot.** 400 m set (8 tests), MAE vs lab: peak-of-curve 4.8, at-HRmax 4.9, guess-the-group-mean 4.6. Wearable athletes not in training (n = 5): at-HRmax MAE 5.0 vs 5.1 for guessing the mean; peak-in-reliable-segments 6.6 (it only sees what was actually reached in training sessions, so it reads low). Treat VO2max as a rough estimate (+-5 mL/kg/min), not better than the group average yet. Reason: at the same HR a fit and an unfit athlete look alike; the missing information is a workload measure, which needs RMS and measured VO2 recorded together.
- **Reliable share** of recorded time is 0.3-31 % per athlete (low for sprint/interval sessions, which are rarely steady). Thresholds are in `config.py`; loosen `HR_STEADY_*` or `GATE_FRACTION` for more coverage, at some cost in accuracy.
- Some wearable athletes share a first name with athletes in the lab training set; they are flagged `leak=True` and left out of the headline numbers to be safe.

## Other sports
Keep `models/base_sprint_hr_vo2.joblib` unchanged. For each sport: CPET data in its own folder, then
`python training/train_sport.py --sport football --data-dir data/football_cpet` -> `models/sport_football.joblib` (base prediction + a small ExtraTrees correction; base embedded). It prints leave-athletes-out CV for base vs base + correction: keep it only if the correction wins (in a 7-athlete smoke test it did not, R2 0.83 -> 0.74, so plan for 15-20+ athletes per sport). Segmentation thresholds may need a sport-specific setting in `config.py` (football is far less steady than steady-state running).

## Direct HR + RMS -> VO2 (when you have paired data)
Wear the sensor during CPET tests (note the lab clock start), then `tools/align_paired.py`, put results in `data/paired/`, and run `python training/train_hr_vo2.py --features hr_rms --name base_sprint_hr_rms_vo2`. This is the step that can make RMS carry real VO2 information. Code path is tested with synthetic data only.

## Assumptions to confirm
`data/holdout_400m/` is test-only (use `--include-holdout` on `train_hr_vo2.py` for a final production fit that also uses it). Models are not included; train them on your laptop with the steps above.
