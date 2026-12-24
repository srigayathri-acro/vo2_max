# VO2 / VO2max from heart rate (+ age, sex, height, weight) - tuned for MAE, trained on lab + logger-like HR

Model inputs: heart rate; age, sex, height, weight (VO2max only). Accelerometer RMS is used ONLY to flag reliable segments.

## What is in here
* **VO2(t)** (`scripts/train_v3.py`): HR -> %VO2max network (Firstbeat-style: %HRmax, on/off kinetics, 5-min HR history),
  x VO2max. Ensemble = neural net (MSE) + gradient boosting trained with an **L1 (MAE) loss**, selected by athlete-grouped CV.
  Training HR = lab HR + **logger-like copies** (3-s sampling, noise, drop-outs) + **real logger/lab pairs**.
* **Real pairs** (`scripts/pair_logger_with_cpet.py`): finds wearable sessions recorded DURING a lab test by correlating
  the HR traces, aligns them and writes data/paired/. Found 1 so far (Sarabeshwar L, corr 1.00, logger-vs-lab HR MAE 2.3 bpm).
  Wear the logger during every lab test (note the clock time) -> re-run -> they are used in training automatically.
* **VO2max** (`src/vo2max_model.py`): Ridge + SVR average on sex/age/height/weight, chosen by leave-one-out CV over 75 lab tests.
  If the athlete has a lab test, the measured VO2max is used instead (lab > --vo2max > model estimate).
* **Use**: `python scripts/predict_cli.py` -> paste the athlete folder -> `outputs/<Athlete Name>/`
  (per-session CSV with `reliable` flag, `_summary.csv`, `_profile.csv`). Live: `scripts/realtime.py`.

## Setup / run
```
pip install -r requirements.txt
# lab tests -> data/train/{Balke protocol datasets,cpet_train,holdout_400m}; athlete folders -> data/test/athletes/<Name>/
python scripts/pair_logger_with_cpet.py
python scripts/train_v3.py          # ~3-10 min
python tests/test_pipeline.py
python scripts/predict_cli.py
```

## Measured accuracy (ml/kg/min) - nothing tuned on the hold-out
| Task | Validation | MAE | RMSE |
|---|---|---|---|
| VO2(t), true VO2max given, logger-like HR | athlete-grouped 5-fold CV, 67 athletes | **3.13** | 4.25 |
| VO2(t), same | 8 unseen hold-out athletes (sprinters) | 4.24 | 5.68 |
| VO2(t), REAL logger HR session | Sarabeshwar L left out of training (n = 1) | 2.41 | 3.12 |
| VO2max from age/sex/height/weight | leave-one-out, 75 tests (SD 11.0, r = 0.73) | 6.14 | 7.49 |
Targets of RMSE < 3 are NOT met; see limits. Baseline for reference: predicting the mean VO2max gives RMSE 11.

## Limits
* VO2max from HR + demographics cannot be accurate to ~2-3: HR shows relative effort, not the athlete's ceiling. Use a lab
  VO2max (`--vo2max`) whenever available; the model estimate is typically off by ~6 ml/kg/min.
* The VO2(t) numbers assume the correct VO2max; with the model's VO2max estimate the error is larger.
* Sprinters (hold-out) are harder; high-VO2max athletes are under-predicted. More athletes + paired logger/lab recordings help most.
* Wearable sessions have no VO2 labels, so accuracy on them cannot be measured directly (only on paired recordings).
