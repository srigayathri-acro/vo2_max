from __future__ import annotations
import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


class ConfigError(RuntimeError):
    pass


def load_config(path: str | Path | None = None, data_dir: str | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    dd = data_dir or os.environ.get("VO2_DATA_DIR") or cfg["paths"]["data_dir"]
    dd = Path(dd)
    cfg["_data_dir"] = dd if dd.is_absolute() else ROOT / dd
    for k in ("output_dir", "models_dir"):
        p = Path(cfg["paths"][k])
        cfg["_" + k] = p if p.is_absolute() else ROOT / p
    return cfg
