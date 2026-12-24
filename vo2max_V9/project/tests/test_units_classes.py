import numpy as np
import pytest

from src.classes import assign_by_bounds, balanced_accuracy, derive_rms_thresholds, learn_rms_thresholds
from src.utils import anagram_key, ml_kg_min_to_ml_min, ml_min_to_ml_kg_min, mets_from_vo2_kg, name_match


def test_unit_roundtrip():
    assert ml_min_to_ml_kg_min(3500, 70) == pytest.approx(50.0)
    assert ml_kg_min_to_ml_min(50.0, 70) == pytest.approx(3500)
    x = np.array([40.0, 55.0])
    assert np.allclose(ml_min_to_ml_kg_min(ml_kg_min_to_ml_min(x, 62.5), 62.5), x)
    assert mets_from_vo2_kg(35.0) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        ml_min_to_ml_kg_min(3000, 0)


def test_class_assignment_edges():
    b = (3.0, 6.0)
    assert assign_by_bounds(np.array([0, 2.99, 3.0, 5.99, 6.0, 12]), b).tolist() == [0, 0, 1, 1, 2, 2]


def test_threshold_learning_recovers_truth():
    rng = np.random.default_rng(1)
    rms = np.exp(rng.normal(3.5, 1.2, 20000))
    proxy = assign_by_bounds(rms, (20.0, 60.0))
    thr, score = learn_rms_thresholds(rms, proxy, 3, list(range(2, 98, 2)), 20000, rng)
    assert score > 0.95 and abs(thr[0] - 20) < 6 and abs(thr[1] - 60) < 15


def test_percentile_fallback_when_proxy_degenerate(cfg):
    import pandas as pd
    rng = np.random.default_rng(0)
    w = pd.DataFrame({"rms": rng.uniform(0, 100, 500), "hrr_frac": 0.1})   # proxy has only one class
    thr, info = derive_rms_thresholds(w, (0.2, 0.5), cfg, rng)
    assert info["method"] == "percentile_fallback" and len(thr) == 2 and thr[0] < thr[1]


def test_name_match():
    assert name_match("Ajay D", "D Ajay 20250303 CPET") == "full"
    assert name_match("Vignesh V", "200,400m Vignesh M 2025") == "partial"
    assert name_match("Gokul Krishna", "200m Gokul V 2025") == "none"
    assert anagram_key("Manoj Kumar S") == anagram_key("Manojkumar S")
