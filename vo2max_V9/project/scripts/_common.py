"""Shared start-up for the numbered scripts."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ConfigError, data_path, load_config, setup_logging  # noqa: E402,F401
from src.features import build_lab_dataset, build_wearable_dataset  # noqa: E402
from src.io_wearable import read_labels  # noqa: E402
from src.utils import set_seed  # noqa: E402
from src.validation import link_lab_tests  # noqa: E402


def parse(desc: str) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default=None, help="path to config.yaml (default: project root)")
    ap.add_argument("--data-dir", default=None, help="override paths.data_dir")
    return ap.parse_args()


def init(desc: str, need_wearable: bool = True):
    a = parse(desc)
    cfg = load_config(a.config)
    if a.data_dir:
        cfg["paths"]["data_dir"] = a.data_dir
    setup_logging(cfg)
    set_seed(cfg["validation"]["seed"])
    labels = read_labels(cfg, data_path(cfg, "labels"))
    lab_win, lab_summ = build_lab_dataset(cfg)
    ath, excl = ([], None)
    links = {}
    if need_wearable:
        ath, excl = build_wearable_dataset(cfg, labels)
        links = link_lab_tests([x.person for x in ath], lab_summ, cfg["labels"].get("name_aliases", {}))
    return cfg, labels, lab_win, lab_summ, ath, excl, links
