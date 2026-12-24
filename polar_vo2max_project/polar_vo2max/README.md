# Polar Fitness Test style VO2max (non-exercise) model

## The Polar algorithm (from the white paper, Nov 2019)
1. **Inputs**: resting heart rate and heart rate variability (>= 240 beats, 3-5 min, lying still), sex, age, height,
   body weight, and a self-rated long-term activity level on a 6-step scale (Occasional ... Pro).
2. **Model**: an artificial neural network (Vainamo et al. 1996-98) trained on laboratory VO2max.
   Weight is used only to convert the output to ml/kg/min (so the network predicts absolute VO2max, L/min).
3. **Development**: 305 lab tests (graded cycle test, 5-min resting R-R beforehand, artefacts removed). 25 random subjects
   held out, the rest used for training; later 119 US treadmill tests added (424 total, 381 train / 43 validation);
   OwnIndexS: 450 tests. Reported: r = 0.97 / mean error 6.5 % (OwnIndex), r = 0.96 / 8.2 % = 3.7 ml/kg/min (OwnIndexS).
4. **Output**: VO2max (ml/kg/min) + fitness class 1-7 from the Shvartz & Reibold (1990) age/sex table.
   Repeat tests at the same time of day: individual SD < 8 %.
Not published: the exact HRV features, network layout and weights. This project uses the same structure with open choices.

## What this project does
`build_dataset.py` (lab tests -> sex, age, height, weight, resting HR, VO2max) -> `train.py` (NN, validation) ->
`predict_cli.py` (morning readiness data -> daily VO2max + fitness class, written to `outputs/<Athlete>/`).

## Setup
Put the lab CPET folders in `data/train/` (same layout as before) and run:
```
pip install -r requirements.txt
python scripts/build_dataset.py     # also writes data/train/activity_levels.csv template -> fill 1-6, re-run
python scripts/train.py
python scripts/predict_cli.py       # paste the athlete folder (needs *Readiness-Metrics*.csv)
```
Options: `--sex M --age 22 --height 178 --weight 70` (if no matching lab test), `--no-hr`, `--rest-offset 25`.

## Honest results on YOUR data (75 lab tests; Polar used 305-450)
| Validation | n | r | mean abs % error | MAE ml/kg/min |
|---|---|---|---|---|
| Leave-one-out, sex+age+height | 67 | 0.68 | 13.5 % | 5.7 |
| Leave-one-out, + resting HR | 67 | 0.70 | 13.3 % | 5.6 |
| Hold-out (400 m sprinters) | 8 | 0.39 | 15.6 % | 9.7 (bias -9.5) |
Polar reports 6.5-8.2 %. The model compresses toward the training mean and under-predicts fast sprint athletes.

## Limits you must know
* Activity level and HRV are NOT in the training data (cart HR is not beat-to-beat, activity not recorded) -> both are
  dropped automatically. Fill `activity_levels.csv` and supply R-R based RMSSD for lab tests to enable them.
* Lab resting HR is seated/standing before the test (~80 bpm); wearable morning HR is ~55-60. A +25 bpm offset (mean of 4 paired
  athletes) is applied by default; resting HR adds little (5.7 -> 5.6 MAE), so `--no-hr` is a reasonable alternative.
* Readiness recordings are ~2 min (< Polar's 240 beats) and HR is sampled every 3 s.
* Nirmal Kumar and Vignesh V have no Readiness-Metrics file -> cannot be predicted.
