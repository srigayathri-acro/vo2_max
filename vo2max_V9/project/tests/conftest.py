"""Synthetic data generators shared by the tests (no real data needed)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.features import AthleteData  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    c = load_config()
    c["classes"]["min_windows_per_class"] = 10
    c["lab"]["min_windows_per_class"] = 5
    c["validation"]["bootstrap_reps"] = 50
    c["runtime"]["cache_windows"] = False
    return c


def make_athlete(person: str, label: float, seed: int, n: int = 600) -> AthleteData:
    rng = np.random.default_rng(seed)
    rms = np.exp(rng.normal(3.5, 1.3, n))
    hr = np.clip(70 + 25 * np.log1p(rms) / 3 + rng.normal(0, 6, n), 45, 200)
    w = pd.DataFrame({"session_id": "s", "t_start": np.arange(n) * 10.0, "hr": hr, "rms": rms, "valid_frac": 1.0})
    w["pulse"] = w["rms"] / w["hr"]
    w["hrr_frac"] = (w["hr"] - 55) / (190 - 55)
    return AthleteData(person=person, windows=w, stats={"valid_hours": 40, "hr_max_obs": 190, "hr_p01": 55}, label=label, weight_kg=65 + seed,
                       height_cm=170 + seed, age=20 + seed % 5, sex_num=1.0, rest_hr=55, hr_max=190, valid_hours=40.0, folders=[person])


def make_lab(n_tests: int = 24, seed: int = 0):
    rng = np.random.default_rng(seed)
    wins, rows = [], []
    for i in range(n_tests):
        vmax = rng.uniform(30, 65)
        t = np.arange(0, 600, 10.0)
        vo2kg = 4 + (vmax - 4) * (t / 600) ** 1.3
        hr = 65 + (185 - 65) * (t / 600)
        d = pd.DataFrame({"test_id": f"T{i}", "group": f"G{i}", "t_start": t, "hr": hr, "vo2_kg": vo2kg, "vo2": vo2kg * 70, "mets": vo2kg / 3.5,
                          "o2pulse_kg": vo2kg / hr, "o2pulse_abs": vo2kg * 70 / hr, "hrr_frac": (hr - 65) / 120, "set": "balke"})
        wins.append(d)
        rows.append(dict(test_id=f"T{i}", set="balke", group=f"G{i}", exclude_reason="", vo2max_ml_kg_min=vmax, vo2max_ml_min=vmax * 70,
                         weight_kg=70.0, rer_peak_30s=1.2))
    return pd.concat(wins, ignore_index=True), pd.DataFrame(rows)
