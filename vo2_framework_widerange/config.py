"""Global settings shared by every sport. Change paths here only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"        # data/<sport>/...
MODELS_DIR = ROOT / "models"    # models/<sport>/model.joblib
OUTPUT_DIR = ROOT / "output"    # output/<athlete>/...

GRID_S = 3            # all signals are put on a 3-second grid (same as the wearable)
MAX_GAP_S = 15        # gaps longer than this are NOT interpolated
RANDOM_STATE = 42
