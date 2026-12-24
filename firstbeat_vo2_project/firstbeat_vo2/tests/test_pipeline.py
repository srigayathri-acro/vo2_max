"""Run: python tests/test_pipeline.py   (needs models/vo2_models.joblib from scripts/train.py)"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src.features import build_features
from src.model import Vo2Estimator
from src.respiration import resp_from_rr
from src.wearable import match_cpet


def test_causal_features():
    rng = np.random.default_rng(0); hr = 90 + 40 * np.sin(np.arange(900) / 120) + rng.normal(0, 1, 900)
    a = build_features(hr, 195).iloc[:600].drop(columns="resp")
    b = build_features(np.r_[hr[:600], hr[600:] + 30], 195).iloc[:600].drop(columns="resp")
    assert np.allclose(a.values, b.values), "features must not depend on future samples"

def test_resp_estimator():
    t = np.arange(0, 300, 0.8); rr = 800 + 40 * np.sin(2 * np.pi * 0.25 * t)        # 15 breaths/min
    _, r = resp_from_rr(rr); assert abs(np.nanmedian(r[-100:]) - 15) < 1.5, np.nanmedian(r[-100:])


def test_name_matching():
    from src.cpet_loader import find_cpet_files
    fs = find_cpet_files(C.TRAIN_DIRS + [C.HOLDOUT_DIR])
    if fs:
        assert not match_cpet("Vignesh V", fs)


def test_monotonic_sanity():
    est = Vo2Estimator.load(C.MODEL_DIR / "vo2_models.joblib")
    lo = est.estimate(np.full(400, 80.0), 195, 55)[-1]; hi = est.estimate(np.full(400, 170.0), 195, 55)[-1]
    assert hi > lo + 15


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
