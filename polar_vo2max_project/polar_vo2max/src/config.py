from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TRAIN_DIRS = [DATA_DIR / "train" / "Balke protocol datasets", DATA_DIR / "train" / "cpet_train"]
HOLDOUT_DIR = DATA_DIR / "train" / "holdout_400m"
ACTIVITY_CSV = DATA_DIR / "train" / "activity_levels.csv"   # subject,activity_level (1-6, Polar scale) - fill in!
PROFILE_CSV = DATA_DIR / "test" / "athlete_profiles.csv"
MODEL_DIR, OUT_DIR = ROOT / "models", ROOT / "outputs"
VO2_SMOOTH_S, VO2MAX_WINDOW_S = 15, 30      # used by cpet_loader
RANDOM_STATE, N_ENSEMBLE = 42, 10
# Polar-style inputs. hrv_log_rmssd is optional (needs R-R data in the training set).
FEATURES_ALL = ["sex", "age", "height_cm", "activity_level", "rest_hr", "hrv_log_rmssd"]
