# Firstbeat-style VO2 estimation from heart rate

Implements the structure described in *"VO2 Estimation Method Based on Heart Rate Measurement"* (Firstbeat white paper, 2012):

```
HR  -> %HRmax ----------------\
HR  -> on/off-kinetics info ---+--> neural network --> %VO2max --x VO2max--> VO2 (ml/kg/min), every second
R-R -> respiration rate -------/        (user parameters: HRmax, VO2max)
```
Four models, exactly as in the paper's Table 2: `VO2_HR`, `VO2_HR+Resp`, `VO2_HR+ONOFF`, `VO2_HR+Resp+ONOFF`.
Evaluation = second-by-second MAE (ml/kg/min) and %-error, % accuracy gain vs HR-only, error by %VO2max bin.

## IMPORTANT: what is and is not identical to Firstbeat
Firstbeat's trained network, on/off-kinetics index and R-R respiration algorithm are proprietary and are NOT in the paper.
This project reproduces the published architecture, inputs, model variants and evaluation, but the internals are my own:
* on/off index = HR-slope (30 s, 90 s), distance below 5-min HR maximum, slow drift (see `src/features.py`)
* respiration from R-R = spectral peak 0.15-0.7 Hz (`src/respiration.py`), not Saalasti's method
* The wearable exports contain HR every ~3 s, NOT beat-by-beat R-R, so respiration cannot be computed from them.
  The default model for wearable data is therefore `VO2_HR+ONOFF`. The Resp models are trained on the cart's breathing
  rate (Rf) and are experimental when fed R-R-estimated respiration (distribution mismatch).
* Like the paper, it needs preset HRmax and VO2max per person; the paper states it is not a VO2max estimator.

## Data placement
```
data/train/Balke protocol datasets/*.xlsx   (56 lab CPET)  } training
data/train/cpet_train/*.xlsx|xlsm           (11 lab CPET)  }
data/train/holdout_400m/*.xlsx|xlsm         (8 lab CPET)   -> labelled hold-out test
data/test/athletes/<Athlete Name>/...zip    (unzipped sample_dataset.zip, 10 athletes) -> inference / real-time
data/test/athlete_profiles.csv              optional hrmax,vo2max per athlete (overrides everything)
```
Unzip `train_datset.zip` into `data/train/` and `sample_dataset.zip` into `data/test/athletes/`.

## Run (VS Code terminal)
```
pip install -r requirements.txt
python scripts/train.py                 # CV + final fit + hold-out test (~10 min); --quick for a smoke test
python tests/test_pipeline.py           # causality, live==offline, respiration, sanity
python scripts/predict_athletes.py      # VO2 csv per session -> outputs/athletes/<name>/ + athletes_summary.csv
python scripts/realtime.py --hrmax 195 --vo2max 55 --source csv --file session.csv --speed 20
python scripts/realtime.py --hrmax 195 --vo2max 55 --source stdin    # live: one "bpm" line per second
```
Real-time API: `RealtimeVO2(estimator, hrmax, vo2max).update(hr_bpm[, rr_ms_list])` -> dict (call once per second).

## Validation design
* Subject-grouped 5-fold CV on the 67 training tests (no athlete appears in both train and validation).
* Independent labelled test: `holdout_400m` (8 unseen lab tests).
* The 10 wearable athletes have no VO2 labels, so they are used for real-time/inference only. To validate them, record a
  lab CPET with the HR logger on and add it to `data/train/` (that pairing is the biggest accuracy improvement available).
* Targets: breath-by-breath VO2/kg smoothed 15 s; VO2max = best 30 s mean; HRmax = max(observed peak, cart age-predicted).

## Results (this dataset)
See `outputs/cv_metrics.csv`, `outputs/holdout_metrics.csv`, `outputs/error_by_intensity.png`, `outputs/holdout_example.png`.

## Results table (this dataset; MAE ml/kg/min)
| Model | CV MAE | Gain vs HR-only | Hold-out MAE |
|---|---|---|---|
| HR only | 3.89 | - | 5.22 |
| HR + Resp | 3.82 | 2% | 4.92 |
| HR + ON/OFF | 3.21 | 18% | 4.43 |
| HR + Resp + ON/OFF | 3.04 | 22% | 4.81 |
| Linear HR (Londeree) | 4.52 | -16% | 5.37 |
Paper: 3.7 -> 1.9 (48% gain). Hold-out sprinters are overestimated by ~2 ml/kg/min on average.
