# VO2 / VO2max framework  (main model + one model per sport)

First sport implemented: **sprint**.  Input = HR + accelerometer-RMS csv  ->  output = VO2 csv + VO2max, saved in
`output/<athlete name>/`.

## 1. Folder layout and where YOUR data goes

```
vo2_framework/
├── main.py                  <- the only file you run
├── config.py                <- paths / grid settings
├── requirements.txt
├── core/                    <- shared by every sport (the "main model")
│   ├── io_utils.py          readers: CPET xlsx, wearable zips, new HR/RMS csv
│   ├── features.py          HR -> features on a 3 s grid
│   ├── activity.py          RMS -> rest / moving / sprint
│   ├── base_model.py        training, validation, test, prediction, VO2max, outputs
│   ├── metrics.py  registry.py
├── sports/
│   ├── sprint/model.py      <- sprint specifics (folder names, name aliases)
│   └── generic.py           <- MAIN model = all sports pooled (fallback for sports without own model)
├── data/
│   └── sprint/                       <- put your unzipped dataset HERE  (data.zip contents)
│       ├── cpet_train/               lab CPET .xlsx/.xlsm        -> TRAIN + VALIDATE
│       ├── holdout_400m/             lab CPET files, never used for fitting -> TEST
│       ├── wearable/<Athlete>/       Accelerometer-RMS + Corrected-HR zips (activity model, VO2max calibration)
│       ├── labels.csv                VO2max/age/sex/weight/height of the wearable athletes
│       └── paired/                   OPTIONAL: HR + RMS + measured VO2 recorded together (see section 5)
├── models/<sport>/model.joblib + reports/   created by `train`
└── output/<athlete>/                         created by `predict`
```

## 2. Install and run

```
pip install -r requirements.txt
python main.py train --sport sprint                  # train -> validate -> test, prints + saves metrics
python main.py train --sport sprint --include-test   # FINAL model: refit on train + holdout (do this last)
python main.py predict --sport sprint --input my_file.csv --athlete "Ravi K" --age 21 --sex M --weight 66 --height 176
python main.py predict --sport sprint --athlete-folder "data/sprint/wearable/Ajay D" --profile data/sprint/labels.csv --plots
python main.py evaluate --sport sprint --lab-dir path/to/NEW_lab_cpet_files     # unseen LABELLED data
```

Input csv for `predict`: columns `timestamp, hr, rms` (names like heart_rate/bpm/accelerometer_rms are also
recognised; optional `session_id` column to hold several sessions; or give `--hr-csv` and `--rms-csv` in the
wearable "timestamp,value" format). Age, sex, weight, height are required (CLI args or `--profile`).

Outputs per athlete (`output/<name>/`): one `*_vo2_predictions.csv` per session (timestamp, hr, rms,
activity_state, is_sprinting, vo2_ml_kg_min, vo2_l_min, pct_of_vo2max), `<name>_summary.csv` (VO2max estimate
with +- band, peak VO2, time in rest/moving/sprint, sprint minutes), optional PNG plots.

## 3. How the model works

| Layer | Input -> output | Trained on |
|---|---|---|
| 1. VO2(t) | HR features (smoothed HR, slope, 3-min drift, % of age-predicted max) + age/sex/weight/height -> VO2 ml/kg/min | lab CPET breath-by-breath VO2 (real labels) |
| 2. Activity | RMS -> rest / moving / sprint (per-athlete 3-component Gaussian mixture on log RMS) | wearable RMS (unsupervised) |
| 3. Paired (optional) | HR + RMS -> VO2 | `paired/` files, used only if it beats Layer 1 in cross-validation |
| VO2max | 0.5*(VO2 at athlete HRmax) + 0.5*(peak 30 s predicted VO2), shrunk toward the group mean with a factor chosen by leave-one-athlete-out | lab tests + wearable labels |

Why RMS is not inside Layer 1: the lab files contain HR and VO2 but no accelerometer, and `paired/` is empty, so
no data exists that links RMS to VO2. RMS therefore (a) labels every 3 s as rest/moving/sprint, (b) caps VO2 when
the athlete has been stationary >= 30 s (cap = 95th percentile of lab rest+warm-up VO2), and (c) becomes a real
model input automatically as soon as paired data is supplied.

Validation protocol: leave-one-athlete-out CV on `cpet_train` (never splits one athlete across train/validate),
candidate models compared (ExtraTrees, HistGradientBoosting, quadratic-ridge baseline), best chosen by RMSE,
then scored once on `holdout_400m`.

## 4. Unseen data in future
* new athletes, HR+RMS only -> `predict`
* new labelled lab files (new sport / new group) -> `evaluate --lab-dir` gives R2/RMSE/MAE/bias/Bland-Altman limits
* new sport -> section 6

## 5. Paired data (the upgrade that matters most)
Put csv files in `data/<sport>/paired/` with columns
`athlete, timestamp, hr, rms, vo2_kg, age, sex, weight, height` (+ optional `session`): athletes wearing the sensor
during a CPET / gas-analyser session. Re-run `train`; the report shows HR-only vs HR+RMS CV error and the better
model is used automatically.

## 6. Adding a sport
1. copy `sports/sprint/` -> `sports/football/`, change `sport`, folder names, aliases
2. add `from sports import football` in `sports/__init__.py`
3. put its data in `data/football/...`, run `python main.py train --sport football`
`python main.py train --sport generic` retrains the MAIN model on all sports pooled; `predict` falls back to it
for any sport without its own model.  Override any `BaseSportModel` method in the sport class if needed.

## 7. Known limits (read before trusting numbers)
* VO2 curve: ~10 athletes, treadmill protocol. Sprints are shorter and faster than anything in the lab, so
  sprint-burst VO2 is extrapolated.
* VO2max: HR + body size barely separate athletes of different fitness with this much data; see report.json
  (`vo2max_*`) for the honest error. Always read the +- band in the summary.
* RMS scale differs by athlete/sensor; thresholds are fitted per athlete when >= 1 hour of data exists,
  otherwise global thresholds are used.

## 8. Running the dashboard

Launch the interactive Streamlit web dashboard to inspect wearable sessions, evaluate predictions against lab ground truth or CPET tests, explore activity classification, and export metrics:

```bash
pip install -r requirements.txt
streamlit run app.py
```
