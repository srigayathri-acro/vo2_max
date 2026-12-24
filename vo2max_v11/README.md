# VO2max from wearable HR + accelerometer RMS - v3 (15 athletes)

## What was built
* **Label** = only the VO2max from each CPET workbook (lab "Max" VO2/Kg). No CPET heart rate is read anywhere.
* **Wearable features** = HR and RMS only (60-s windows, 10-s step, cleaned). Nothing is averaged to a single HR number: the
  features describe how HR *responds* to movement across thousands of windows (slope of HR vs RMS, RMS per heartbeat, %HRR ...).
* **Amal-HS folder** (Yesh, Ganesh, Abhisek, Karthikrishna): one sensor was worn one after another on **2026-05-07, the same
  afternoon as the four CPET tests**. Sessions are assigned to an athlete using only the CPET *clock time* (start + duration).
  These 4 are therefore `ramp_test` athletes (about 20 min of sensor data each, containing the ramp itself), the other 11 are
  `free_training` (34-98 h each). This is why the two groups look so different in the data.
* **Honest validation = leave-one-athlete-out (LOAO)**: each athlete is predicted by a model that never saw that athlete. Training
  error is never quoted.
* 13 model families compared (means, one/two-feature equations, ExtraTrees on athlete features, a nested automatic equation search).
  A window-level ExtraTrees (every 60-s window labelled with its athlete's VO2max, predictions aggregated) was also tested during
  development: it did **not** beat the same-session-type mean on unseen athletes (MAE 4.9-6.8), so it is not shipped.

## Result (see `output/`)
Selected equation (fitted on all 15 athletes):

    VO2max = 90.034 - 1.1721 x BMI - 171.92 x slope          (slope = bpm of HR per unit RMS, 60-s windows, RMS 50-700)

| check | MAE mL/kg/min | within +-2 | within +-3 | worst |
|---|---|---|---|---|
| LOAO, selected equation (spec chosen after looking at the same 15 athletes -> optimistic) | 2.47 | 47 % | 80 % | 7.4 |
| LOAO, **nested** auto-search (equation chosen *inside* each fold -> honest) | 4.09 | 33 % | 67 % | 19.2 |
| LOAO, same-session-type mean (baseline to beat) | 4.48 | 33 % | 47 % | 16.2 |
| LOAO, HR/RMS-only equation (no BMI): `eq_slope` | 2.87 | 47 % | 67 % | 9.8 |

**Expect roughly 2.5-4 mL/kg/min average error on a new athlete, and only about 40-50 % of athletes within +-2.** Reaching
+-2 reliably needs more athletes (15 labels cannot pin down a model); the slope-range sensitivity table
(`output/sensitivity_slope_range.csv`) shows MAE 2.45-3.2 under other reasonable definitions of the feature.
Read the caveats below before using a number.

## Caveats you should know
1. `slope` differs strongly between `free_training` and `ramp_test` data (ramp athletes 0.11-0.18, trainees 0.03-0.08), so part of
   the equation's skill is separating the two groups. Always pass the right `--session-type`; the predictor warns when a value is
   outside the range seen for that type.
2. Inside the 11 free-training athletes the equation improves on the group mean only modestly (MAE 2.40 vs 3.14).
3. BMI is a body-composition input from the CPET header (weight, height). `--hr-rms-only` removes it (then `eq_slope` is selected).
4. Data flags (see `output/data_audit.csv`): Vasan C - CPET date (19-06-2025) is 80 days after his wearable data; Gokul V - CPET only
   11 min; Niruba and Yesh - RER < 1.10; Karthikrishna - VO2max 26.2 with RER 1.42 and 4-min exercise (check that test).
   Nirmal's lab "Max" is 61.5 but his best 30-s average is 66.3 (use `cpet.vo2max_source: rolling_30s` to compare).

## Setup (Python 3.10+)
```
cd vo2max_v3
py -3 -m venv .venv && .venv\Scripts\Activate.ps1      # Windows;  macOS/Linux: python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
## Run
```
python scripts/run_all.py --data-dir "path/to/dataset"      # folder holding WEARABLE/ and CPET/   (add --no-nested for a faster run, --hr-rms-only to drop BMI)
python scripts/sensitivity.py --data-dir "path/to/dataset"
python predict_cli.py "path/to/athlete_folder" --name "Jane" --weight 62 --height 170 --session-type free_training
python tests/test_core.py            # or: python -m pytest -q
```
Outputs: `output/results` files (`loao_summary.csv`, `loao_predictions.csv`, `loao_selected_per_athlete.csv`, `loao_pred_vs_actual.png`,
`athlete_table.csv`, `data_audit.csv`) and `models/vo2max_model.pkl` + `.json` (equation, LOAO error, 80 % range).

## Adding athletes (the only thing that will improve accuracy)
Append a row under `athletes:` in `config.yaml`, drop the wearable folder + CPET file in, re-run `run_all.py`. The model selection,
equation and error estimates update automatically.
