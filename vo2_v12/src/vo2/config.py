"""VO2max from wearable HR + accelerometer RMS (v12)."""
from __future__ import annotations
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


class ConfigError(RuntimeError):
    pass


def load_config(path: str | Path | None = None, data_dir: str | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for k in ("cpet_dir", "wearable_dir", "test_cpet_dir", "output_dir", "models_dir", "logs_dir"):
        p = Path(cfg["paths"][k])
        cfg["_" + k] = (p if p.is_absolute() else ROOT / p).resolve()
    return cfg
