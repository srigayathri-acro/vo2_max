"""Central settings for the sprinter VO2 project. Edit paths/thresholds here only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ------------------------------------------------------------------ DATA FOLDERS
TRAIN_CPET_DIR = ROOT / "data" / "cpet_train"       # lab CPET files used for TRAINING (sprinters, 100-200 m set)
HOLDOUT_DIR = ROOT / "data" / "holdout_400m"        # 400 m CPET files: NEVER trained on, only used as a test set
WEARABLE_DIR = ROOT / "data" / "wearable"           # data/wearable/<Athlete>/ (HR + RMS zips, as exported)
LABELS_CSV = ROOT / "data" / "labels.csv"           # person_id,vo2max,age,resting_hr,sex,weight_kg,height_cm
PAIRED_DIR = ROOT / "data" / "paired"               # (future) wearable HR+RMS aligned with CPET VO2
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"
CALIBRATION_CSV = OUT_DIR / "athlete_calibration.csv"
for _d in (MODEL_DIR, OUT_DIR):
    _d.mkdir(exist_ok=True)

BASE_MODEL = MODEL_DIR / "base_sprint_hr_vo2.joblib"     # HR (+profile) -> VO2          (ExtraTrees)
RMS_HR_MODEL = MODEL_DIR / "rms_to_hr.joblib"            # RMS (+profile) -> expected HR (ExtraTrees)

# ------------------------------------------------------------------ MODEL INPUT CONTRACT
# Only signals allowed: hr, rms  +  age, sex, height_cm, weight_kg.  Speed/grade are never read.
HR_MIN, HR_MAX = 35.0, 230.0
MAX_FILL_GAP_S = 15.0
HR_WINDOWS_S = (15, 30, 60)
RMS_WINDOWS_S = (15, 30, 60)                  # used by the direct hr_rms mode (future, needs paired data)
RMS2HR_WINDOWS_S = (15, 30, 60, 120, 180)     # HR lags movement, so the RMS->HR model looks further back

# ------------------------------------------------------------------ TARGET / VO2max
TARGET_SMOOTH_S = 20
VO2MAX_WINDOW_S = 30

# ------------------------------------------------------------------ SEGMENTATION ("reliable segment") RULES
HR_STEADY_60_BPM = 3.0          # |HR - mean HR(last 60 s)| must stay within this
HR_STEADY_30_BPM = 2.0          # |HR - mean HR(last 30 s)|
HR_PCT_RANGE = (0.45, 0.95)     # HR as a fraction of (220 - age): excludes rest and all-out spikes
RMS_REL_TOL = 0.25              # movement steady: |RMS(30 s) - RMS(60 s)| <= 25 % of RMS(60 s) ...
RMS_FLOOR_FRAC = 0.02           # ... plus 2 % of the athlete's own reference RMS (noise floor)
MIN_ELAPSED_S = 60              # ignore the first minute of a session (windows still filling)
MIN_SEG_S = 60                  # look-back window used to decide that a segment is open
GATE_FRACTION = 0.80            # >= 80 % of the last MIN_SEG_S seconds must pass all gates
COHERENCE_K = 2.5               # HR must be within K x (RMS->HR model error) of the HR expected from RMS
BUFFER_S = 200.0                # real-time history kept (longest feature window is 180 s)

# ------------------------------------------------------------------ ALGORITHM (ExtraTreesRegressor only)
RANDOM_STATE = 42
N_ESTIMATORS = 300
GRID = {"min_samples_leaf": [5, 15, 30, 60], "max_features": [0.5, 0.8, 1.0]}
CV_SPLITS = 5
RMS_HR_STRIDE = 3               # use every 3rd wearable sample to train RMS->HR (fast, no information loss at 3 s epochs)
RMS_HR_MAX_ROWS = 60000
RMS_HR_TREES = 150
RMS_HR_MIN_LEAF = 50
