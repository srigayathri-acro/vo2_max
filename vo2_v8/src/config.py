"""Central configuration. Edit paths/hyper-parameters here only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TRAIN_DIRS = [DATA_DIR / "train" / "Balke protocol datasets", DATA_DIR / "train" / "cpet_train"]
HOLDOUT_DIR = DATA_DIR / "train" / "holdout_400m"          # labelled test set (lab CPET)
WEARABLE_DIR = DATA_DIR / "test" / "athletes"               # 10 athletes, HR-only, unlabelled
PROFILE_CSV = DATA_DIR / "test" / "athlete_profiles.csv"    # age/sex/height/weight/HRmax/VO2max per athlete
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"

FS = 1.0                      # model time-base: 1 sample / second (paper: second-by-second)
VO2_SMOOTH_S = 15             # breath-by-breath target is smoothed over this window (s)
VO2MAX_WINDOW_S = 30          # VO2max = highest rolling mean over this window (s)

# Model variants == the four models of the white paper (Table 2)
VARIANTS = {
    "VO2_HR":              ["hr_pct"],
    "VO2_HR+Resp":         ["hr_pct", "resp"],
    "VO2_HR+ONOFF":        ["hr_pct", "onoff_30", "onoff_90", "hr_drop", "hr_drift"],
    "VO2_HR+Resp+ONOFF":   ["hr_pct", "resp", "onoff_30", "onoff_90", "hr_drop", "hr_drift"],
}
# Default for wearable data that has HR only (3-s HR, no RR intervals => no respiration)
DEFAULT_VARIANT = "VO2_BEST"          # tuned ensemble trained by scripts/train_v3.py (HR-only inputs)
HR_FEATURES = ["hr_pct", "onoff_30", "onoff_90", "hr_drop", "hr_drift", "hr_mean300", "hr_max300"]
PAIRED_DIR = DATA_DIR / "paired"      # aligned logger-HR + lab-VO2 files (scripts/pair_logger_with_cpet.py)

NN = dict(hidden_layer_sizes=(32, 16), activation="tanh", alpha=1e-4,
          learning_rate_init=2e-3, max_iter=300, early_stopping=True,
          n_iter_no_change=15, validation_fraction=0.12)
N_ENSEMBLE = 5                # networks averaged per variant
CV_FOLDS = 5
RANDOM_STATE = 42
