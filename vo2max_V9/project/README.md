# VO2max from wearable HR + accelerometer RMS (TEE-pulse style, after Bonomi et al. 2020)

Pipeline: 60-s windows -> pulse index = RMS / HR -> 3 intensity classes -> one linear regression per class
-> per-window prediction -> athlete mean. Validation is leave-one-subject-out (LOSO) only.

**Read `output/results.md` before using any number.** On the supplied data (10 labelled athletes) the wearable
models did **not** beat the "predict the mean" baseline. The lab stage itself works (r = 0.86-0.89 over 57 lab tests).

## 1. Setup (Python 3.10+)

Windows (PowerShell / VS Code terminal):
```
cd project
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
macOS / Linux:
```
cd project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
In VS Code: open the `project` folder, `Ctrl/Cmd+Shift+P` -> *Python: Select Interpreter* -> `.venv`, then use the integrated terminal.

## 2. Put the data in place
See `data/README.md`. Or keep the data elsewhere and add `--data-dir "D:/my data/sprint"` to every command (or set `VO2_DATA_DIR`).
All column names, units, window length, class bounds, thresholds, minimum hours and seeds are in `config.yaml`.

## 3. Run
Whole pipeline (audit -> lab training -> wearable calibration -> LOSO -> hold-out -> results.md):
```
python scripts/run_all.py                 # add --data-dir PATH if needed
```
Single steps:
```
python scripts/01_audit_data.py           # output/audit/audit_report.md  (+ CSVs)   <- do this first
python scripts/02_train_lab.py            # lab equations + leave-one-person-out CV  -> models/lab_model.json
python scripts/03_calibrate_wearable.py   # fit on ALL labelled athletes             -> models/wearable_model.json
python scripts/04_validate_loso.py        # athlete-level LOSO, baselines, bootstrap CIs, plots
python scripts/05_evaluate_holdout.py     # holdout_400m lab evaluation + paired CPET/accelerometer diagnostic
python -m pytest -q                       # tests
```
The first run processes ~300 MB of wearable data (about 1-3 min); results are cached in `output/cache/`
(delete it after changing cleaning/windowing settings - the cache key also changes automatically).

## 4. Predict a NEW athlete
```
python predict_cli.py "path/to/new_athlete_folder" --name "Jane Doe" --age 21 --sex F --weight 58 --height 165
```
The folder holds the vendor export (zips/CSVs named `*Accelerometer-RMS*` and `*Corrected-HR-Training*`) or generic CSVs
with `hr` / `rms` in the file names (columns: a time column + a `value` column). Output in `output/<name>/`:
`predictions.csv`, `window_table.csv`, `class_summary.csv`, `timeseries_classes.png`, `class_distribution.png`, `report.md`.
`--age --sex --weight --height` are optional (needed only for the anthropometric baseline; weight is also used if
`lab.o2pulse_normalisation: absolute`). The model version and training-data hash are in `models/wearable_model.json`.

## 5. Method details (what is learned where)
* **Lab stage (Design 1a)** - CPET windows (60 s, 10 s step) up to peak VO2: METs = VO2/kg/3.5 -> classes (<3, 3-6, >=6 METs);
  O2-pulse per kg; one OLS per class: VO2max = a + b * O2pulse (points = test x class means). Tests with peak RER < 1.10 are excluded from training (listed).
  CV: leave-one-person-out (repeat tests share DOB+sex -> same group).
* **Wearable stage (Design 1b)** - no paired RMS+VO2 exists, so RMS classes are tied to lab METs classes *through HR*:
  %HR-reserve bounds that best reproduce the METs classes in the lab are learned; RMS thresholds are then grid-searched on the training
  athletes to reproduce those %HRR classes (balanced accuracy). A 1-2 parameter calibration maps RMS/HR to the O2-pulse scale using the training athletes' labels
  (closed-form: scale c; scale+offset; or c*pulse^p).
* **Design 2** - per-class VO2max = a + b * (RMS/HR) directly on the training athletes. **Baselines** - anthropometric ridge (age, sex, mass, height) and the training mean.
* **No leakage** - inside each LOSO fold everything above is fit without the held-out athlete, and lab tests whose name may match the held-out athlete
  (full or partial name match) are removed from lab training (tests: `tests/test_loso_no_leakage.py`).

## 6. Troubleshooting
| Message | Fix |
|---|---|
| `Path for paths.X does not exist` | place data as in `data/README.md` or set `paths.*` / `--data-dir` |
| `no wearable folder matches this label name` | folder name differs from `person_id`; add `labels.name_aliases` |
| `column for 'vo2' not found ... Fix cpet.columns.vo2` | your CPET header differs; add the name to `cpet.columns` |
| `valid hours X < 32` (athlete excluded, listed) | lower `athletes.min_valid_hours` or add data |
| `ModuleNotFoundError: tabulate/yaml` | `pip install -r requirements.txt` |
| Odd results after changing settings | delete `output/cache/` |
| predict_cli warns "RMS far from training" | different sensor/units; predictions are not meaningful |
