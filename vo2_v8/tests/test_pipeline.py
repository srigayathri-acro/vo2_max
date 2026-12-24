"""python tests/test_pipeline.py  (after scripts/train_v3.py)"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src.features import build_features
from src.model import Vo2Estimator
from src.realtime import RealtimeVO2
from src.vo2max_model import Vo2maxModel


def test_causal_features():
    rng = np.random.default_rng(0); hr = 90 + 40 * np.sin(np.arange(900) / 120) + rng.normal(0, 1, 900)
    a = build_features(hr, 195).iloc[:600].drop(columns="resp"); b = build_features(np.r_[hr[:600], hr[600:] + 30], 195).iloc[:600].drop(columns="resp")
    assert np.allclose(a.values, b.values)


def test_realtime_matches_offline():
    est = Vo2Estimator.load(C.MODEL_DIR / "vo2_models.joblib")
    hr = np.r_[np.full(300, 65.0), np.linspace(65, 170, 120), np.full(300, 170.0), np.linspace(170, 90, 200)]
    off = est.estimate(hr, 195, 55); rt = RealtimeVO2(est, 195, 55); live = np.array([rt.update(h)["vo2"] for h in hr])
    assert np.abs(off[400:] - live[400:]).max() < 0.5


def test_monotonic_sanity():
    est = Vo2Estimator.load(C.MODEL_DIR / "vo2_models.joblib")
    assert est.estimate(np.full(400, 170.0), 195, 55)[-1] > est.estimate(np.full(400, 80.0), 195, 55)[-1] + 15


def test_vo2max_model():
    vm = Vo2maxModel.load(C.MODEL_DIR / "vo2max_model.joblib")
    m, f = vm.predict("M", 22, 178, 70), vm.predict("F", 22, 165, 58)
    assert 30 < f < 60 and 35 < m < 70 and m > f


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("PASS", n)
