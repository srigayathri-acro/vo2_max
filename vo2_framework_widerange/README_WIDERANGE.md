# Wide-range VO2 / VO2max model (HR + age, sex, height, weight)

Added on top of the sprint framework; the old `train/predict/evaluate` commands are unchanged.
New code: `core/widerange.py`, `core/public_data.py`, `tools/fetch_public_data.py`, `tests/`, and the `wide-*` commands in `main.py`.

## Where data goes (same layout as before; nothing to move)
data/sprint/cpet_train/, holdout_400m/ and "Balke protocol datasets/"  -> lab CPET xlsx (all three are used)
data/widerange/extra_lab/                                            -> optional: any further CPET xlsx
data/public/treadmill-exercise-cardioresp/                           -> optional public data (see below)

## Run
    pip install -r requirements.txt
    python main.py wide-train
    python main.py wide-predict --input hr.csv --athlete "Ravi" --age 21 --sex M --weight 66 --height 176
    python main.py wide-predict --athlete-folder "data/sprint/wearable/Ajay D" --profile data/sprint/labels.csv
    python main.py wide-predict ... --vo2max 55          # KNOWN VO2max -> anchored, more accurate VO2 curve
    python main.py wide-predict ... --hr-max 192 --rest-hr 60
    python main.py wide-evaluate --lab-dir path/to/NEW_lab_files
hr.csv: columns `timestamp` (datetime or seconds) and `hr` (+ optional `session_id`). Output: output/<athlete>/ (per-session
VO2 csv, summary csv with VO2max +- band, optional png).

## Public data (recommended next step)
    python tools/fetch_public_data.py
    python main.py wide-train --public-dir data/public/treadmill-exercise-cardioresp --public-sex1-is <male|female>
PhysioNet treadmill set (992 tests, ages 10-63; cite Mongin et al., doi:10.13026/DE8X-QG95). Check the sex code on its download page.
The adapter was tested only on synthetic files (no internet where it was written); if column names differ, edit ALIASES in core/public_data.py.
Your own tests get weight 3 vs public tests unless you pass --own-weight.

## Protocol and results (own data only, 75 tests / 73 people, VO2max 23-67; RMSE in ml/kg/min)
Dev = 55 people (grouped CV, never splits a person). Test = 18 untouched people (all holdout_400m + every 5th Balke person).
| | CV | Test |
|---|---|---|
| wide model | 5.79 (R2 0.82) | 7.04 (R2 0.79) |
| old features, pooled data | 6.79 | 7.75 |
| sprint-only model | - | 9.97 (R2 0.58, bias +5) |
| anchored (VO2max known) | 4.11 | 5.42 |
VO2max (age/sex/BMI ridge): CV RMSE 6.4 (spread 10.2); test 9.5 (R2 0.30). Full detail: models/widerange/reports/report.json.

## Limits
* VO2 above ~45 is under-predicted (-6 CV, -7.6 test): HR cannot separate fit from unfit people. Supply --vo2max when known.
* Elite sprinters' VO2max is underestimated without a measured value.
* The shipped model is refit on ALL tests, so wide-evaluate on your own training files is in-sample. Use report.json for honest numbers.
* Biggest further lever: public data, or an optional athlete/training-status input.
