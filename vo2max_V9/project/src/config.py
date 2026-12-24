"""Configuration loading, path resolution and logging set-up."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


class ConfigError(RuntimeError):
    """Raised with an actionable message (what to fix in config.yaml)."""


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load config.yaml (default: project root). Adds cfg['_root'] and cfg['_config_path']."""
    p = Path(path) if path else ROOT / "config.yaml"
    if not p.exists():
        raise ConfigError(f"Config file not found: {p}. Pass --config or restore config.yaml in {ROOT}.")
    with open(p, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_root"] = str(ROOT)
    cfg["_config_path"] = str(p)
    env = os.environ.get("VO2_DATA_DIR")
    if env:
        cfg["paths"]["data_dir"] = env
    return cfg


def _abs(base: Path, p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else base / q


def data_dir(cfg: dict) -> Path:
    return _abs(ROOT, cfg["paths"]["data_dir"])


def data_path(cfg: dict, key: str, must_exist: bool = True) -> Path:
    """Resolve cfg['paths'][key] relative to data_dir; raise a helpful error if missing."""
    if key not in cfg["paths"]:
        raise ConfigError(f"config.yaml: paths.{key} is missing.")
    p = _abs(data_dir(cfg), cfg["paths"][key])
    if must_exist and not p.exists():
        raise ConfigError(
            f"Path for paths.{key} does not exist: {p}\n"
            f"  -> Put the data there, or edit paths.{key} / paths.data_dir in config.yaml "
            f"(or set env var VO2_DATA_DIR).")
    return p


def out_dir(cfg: dict, *parts: str) -> Path:
    d = _abs(ROOT, cfg["paths"]["output_dir"]).joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def models_dir(cfg: dict) -> Path:
    d = _abs(ROOT, cfg["paths"]["models_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def setup_logging(cfg: dict | None = None, level: str | None = None) -> None:
    lvl = level or (cfg or {}).get("runtime", {}).get("log_level", "INFO")
    logging.basicConfig(level=getattr(logging, str(lvl).upper(), logging.INFO),
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
