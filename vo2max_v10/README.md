# VO2max from wearable HR + accelerometer RMS - v2 (11 athletes)

What it does
1. Label = **only the VO2max value** from each athlete's CPET workbook (lab-reported "Max" VO2/Kg; switch to best 30-s breath average with `cpet.vo2max_source`). CPET heart rate is never read.
2. Features = HR and RMS from the wearable only (60-s windows, 10-s step).
3. The shared **Amal-HS** folder is split between Yesh / Ganesh / Abhisek / Karthikrishna using **only the CPET test start time and duration** (timestamps, not HR). Those sessions turn out to be the CPET tests themselves (see `output/results.md`), so these four athletes get `session_type: ramp_test`; the other seven are `free_training`.
4. Honest validation = **leave-one-athlete-out (LOAO)**: for each athlete, everything (features' scaling, ridge shrinkage, model choice inputs) is refit without that athlete.
5. A model is chosen per session type by lowest LOAO error, trained on all athletes, saved to `models/vo2max_model.json`.

**Read `output/results.md` before using any number.** The +-2 mL/kg/min target is not reliably reached with 11 athletes.

## Setup (Python 3.10+)
Windows (VS Code terminal):
```
cd vo2max_v2
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`

## Run
```
python scripts/run_all.py --data-dir "path/to/dataset"     # dataset = folder holding WEARABLE/ and CPET/
```
Writes `output/results.md`, `data_audit.csv`, `athlete_table.csv`, `loao_predictions.csv`, `loao_summary.csv`, `loao_pred_vs_actual.png`, and `models/vo2max_model.json`.

## Predict a new athlete
```
python predict_cli.py "path/to/athlete_folder" --name "Jane Doe"                       # weeks of training data
python predict_cli.py "path/to/folder" --name "Jane Doe" --session-type ramp_test \
       --start "2026-05-07 12:53" --end "2026-05-07 13:15"                             # sensor worn during a ramp test
```
Output in `output/<name>/`: `predictions.csv` (value + 80 % range from LOAO errors), `features.csv`, `report.md`, `windows.png`.

## Files
| path | purpose |
|---|---|
| `config.yaml` | paths, athlete mapping, label source, windowing, feature and model settings |
| `src/vo2/io_cpet.py` | reads VO2max + test clock times from CPET (no HR) |
| `src/vo2/io_wearable.py`, `windows.py` | wearable zips -> cleaned 60-s windows |
| `src/vo2/dataset.py` | builds the athlete table, splits the shared folder, audit |
| `src/vo2/features.py` | athlete features (HRmax, resting HR, HR/pulse at top effort, ramp minutes) |
| `src/vo2/models.py`, `validate.py`, `final.py` | candidate models, LOAO, selection, save/load |
| `src/vo2/report.py` | writes `output/results.md` |
| `tests/test_core.py` | no-leakage, ridge, windowing, HR-jump tests (`python -m pytest -q`) |

## Settings worth knowing
* `use_anthropometrics: false` keeps inputs to HR/RMS only. Set `true` to allow age/weight/height from the CPET header (reported as reference either way).
* `cpet.exclude_if_rer_below: 1.10` drops tests that never reached RER 1.10 (Yesh is flagged at 1.05; nothing is dropped by default).
* `features.ramp_rms_threshold` (default 400) was tuned on the four ramp athletes: treat it as optimistic.
* Adding athletes: append a row under `athletes:`, drop the files in, re-run `run_all.py`.
