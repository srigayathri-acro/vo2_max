import numpy as np
import pandas as pd

from vo2 import models as M
from vo2.config import load_config
from vo2.validate import loao
from vo2.windows import build_windows

CFG = load_config()


def _table(n=9, seed=0):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({f: r.normal(size=n) for f in ["hr_max", "hr_rest", "hr_top", "hrr_top", "pulse_top", "pulse_p99", "rms_p99", "ramp_min", "age", "weight_kg", "height_cm"]})
    d["athlete"] = [f"a{i}" for i in range(n)]
    d["session_type"] = "free_training"
    d["vo2max"] = 50 + 3 * d["hr_top"] + r.normal(scale=0.1, size=n)
    return d


def test_loao_never_uses_held_out_label():
    d = _table()
    cands = [c for c in M.default_candidates() if c.kind != "linear"]
    base = loao(d, cands, CFG)
    d2 = d.copy()
    d2.loc[3, "vo2max"] += 25                       # change ONE athlete's label
    mod = loao(d2, cands, CFG)
    a = base[base.athlete == "a3"].set_index("candidate")["pred"]
    b = mod[mod.athlete == "a3"].set_index("candidate")["pred"]
    assert np.allclose(a.sort_index(), b.sort_index())   # its own prediction cannot change


def test_ridge_recovers_linear_signal():
    d = _table(n=40)
    p = M.fit(M.Candidate("r", "ridge", ("hr_top",)), d, "free_training", [0.01, 0.1, 1])
    pred = np.array([M.predict(p, r) for _, r in d.iterrows()])
    assert np.corrcoef(pred, d["vo2max"])[0, 1] > 0.99


def test_windows_basic():
    t = np.arange(0, 600, 3.0) + 1.7e9
    hr = pd.DataFrame({"session_id": "s", "t": t, "value": 100 + 0 * t})
    rms = pd.DataFrame({"session_id": "s", "t": t, "value": 50 + 0 * t})
    w = build_windows(hr, rms, CFG)
    assert len(w) > 40 and abs(w.hr.mean() - 100) < 1e-6 and abs(w.rms.mean() - 50) < 1e-6


def test_hr_jump_removed():
    t = np.arange(0, 600, 3.0) + 1.7e9
    v = np.full(len(t), 100.0); v[50] = 220.0
    hr = pd.DataFrame({"session_id": "s", "t": t, "value": v})
    rms = pd.DataFrame({"session_id": "s", "t": t, "value": 50 + 0 * t})
    w = build_windows(hr, rms, CFG)
    assert w.hr.max() < 110
