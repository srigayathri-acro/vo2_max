"""VO2max from wearable HR + accelerometer RMS (v13: balanced training set, same model as v12)."""
from __future__ import annotations
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


class ConfigError(RuntimeError):
    pass


def _abs(p) -> Path:
    p = Path(p)
    return (p if p.is_absolute() else ROOT / p).resolve()


def load_config(path: str | Path | None = None, data_dir: str | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["_roots"] = {k: _abs(v) for k, v in cfg["roots"].items()}
    for k, v in cfg["paths"].items():
        cfg["_" + k] = _abs(v)
    return cfg
