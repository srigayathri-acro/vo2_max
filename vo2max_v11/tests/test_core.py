import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from vo2.evaluate import loao
from vo2.models import EqModel, MeanModel
from vo2.dataset import select_sessions

def _tab(n=12, seed=0):
    r = np.random.default_rng(seed); x = r.normal(size=n)
    return pd.DataFrame(dict(athlete=[f"a{i}" for i in range(n)], session_type="free_training", ramp=0.0, slope=x, bmi=r.normal(size=n), vo2max=50 + 3 * x))

def test_equation_recovers_line():
    m = EqModel(["slope"]).fit(_tab())
    assert abs(m.coef[0] - 3) < 1e-3 and abs(m.icpt - 50) < 1e-2

def test_loao_never_sees_held_out_athlete():
    t = _tab(); t.loc[3, "vo2max"] = 999.0          # poison one athlete; predicting HIM must not use his own label
    r = loao(MeanModel(), t)
    assert abs(r.loc[3, "pred"] - t.drop(3)["vo2max"].mean()) < 1e-9

def test_session_selection_by_clock_time_only():
    hr = pd.DataFrame(dict(session_id=["s1"] * 3 + ["s2"] * 3, t=[0, 50, 100, 1000, 1050, 1100], value=60.0))
    h, r, kept = select_sessions(hr, hr.copy(), 900, 1200)
    assert kept == ["s2"]
