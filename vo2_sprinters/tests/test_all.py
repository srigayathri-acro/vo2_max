"""Sanity tests.   python tests/test_all.py     (needs models from training/train_hr_vo2.py and training/train_rms_hr.py)"""
import sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd

import config
from common import data_paired, dataset, features, inference
from prediction import pipeline
from prediction.realtime import RealtimeSprintVO2
from segmentation import segmenter

PROFILE = dict(age=22, sex="M", height_cm=178, weight_kg=65)


def synth(seed=0, n=420, dt=3.0):
    """4 phases: warm-up ramp, steady run, sprint-like bursts, steady run again."""
    rng = np.random.RandomState(seed)
    t = np.arange(n) * dt
    hr = np.concatenate([np.linspace(90, 150, 80), 150 + rng.normal(0, .8, 120),
                         150 + 25 * np.abs(np.sin(np.arange(100) / 6)) + rng.normal(0, 2, 100),
                         148 + rng.normal(0, .8, n - 300)])[:n]
    rms = np.concatenate([np.linspace(50, 300, 80), 300 * (1 + rng.normal(0, .04, 120)),
                          300 * (1 + 1.2 * np.abs(np.sin(np.arange(100) / 5))), 290 * (1 + rng.normal(0, .04, n - 300))])[:n]
    return pd.DataFrame({"t": t, "hr": hr, "rms": rms})


def test_no_speed_grade():
    for mode, cols in features.FEATURE_MODES.items():
        assert not any(k in c.lower() for c in cols for k in ("speed", "grade")), mode
    assert not any(k in c.lower() for c in features.RMS2HR_FEATS for k in ("speed", "grade"))
    import inspect
    from common import io_cpet
    src = inspect.getsource(io_cpet.load_cpet_file)
    assert '"Speed"' not in src and '"Grade"' not in src
    print("OK  speed/grade are never read and appear in no feature list")


def test_causality():
    t = np.arange(0, 200, 2.0); hr = 90 + 0.4 * t
    a = features.build_features(pd.DataFrame({"t": t, "hr": hr}), PROFILE, "hr")
    hr2 = hr.copy(); hr2[60:] += 40
    b = features.build_features(pd.DataFrame({"t": t, "hr": hr2}), PROFILE, "hr")
    cols = features.FEATURE_MODES["hr"]
    assert np.allclose(a.iloc[:60][cols].values, b.iloc[:60][cols].values)
    print("OK  features are causal (no look-ahead)")


def test_segmenter_logic():
    d = synth()
    g = segmenter.segment_session(d, PROFILE)             # no calibration / no RMS->HR model: gates 1-3 only
    rel = g["reliable"].values
    assert not rel[:25].any(), "warm-up ramp must not be reliable"
    assert rel[100:200].mean() > 0.6, "steady stretch should be reliable"
    assert rel[205:290].mean() < 0.1, "burst/sprint-like stretch must not be reliable"
    assert rel[330:].mean() > 0.5, "second steady stretch should be reliable again"
    d2 = d.copy(); d2["rms"] = np.nan                      # no movement signal -> nothing reliable
    assert not segmenter.segment_session(d2, PROFILE)["reliable"].any()
    print(f"OK  segmenter: ramp/bursts rejected, steady stretches accepted ({rel.mean():.0%} of samples reliable)")


def test_streaming_equals_batch():
    base = inference.load_artifact(str(config.BASE_MODEL))
    rms_hr = joblib.load(config.RMS_HR_MODEL)
    d = synth(1, n=420)
    d.loc[50:52, "hr"] = np.nan; d.loc[130, "hr"] = 300; d.loc[200:201, "rms"] = np.nan   # dropouts/artefact
    d["t"] = d["t"] + np.random.RandomState(2).uniform(0, 0.8, len(d)).cumsum() * 0   # keep exact grid
    ref = 300.0
    batch = pipeline.process_session(base, d, PROFILE, ref, 190, rms_hr)
    rt = RealtimeSprintVO2(PROFILE, base_model=base, rms_hr_model=rms_hr, rms_ref=ref, hr_max_obs=190)
    rows = [rt.update(r.t, r.hr, r.rms) for r in d.itertuples()]
    s = pd.DataFrame(rows)
    assert (s["reliable"].values == batch["reliable"].values).all(), "reliable flags differ"
    for a, b in (("vo2_ml_kg_min", "vo2_rel"), ("hr_expected_from_rms", "hr_hat")):
        x, y = s[a].values, batch[b].values
        assert np.array_equal(np.isfinite(x), np.isfinite(y)), a
        m = np.isfinite(x)
        assert np.allclose(x[m], y[m], atol=1e-6), (a, np.abs(x[m] - y[m]).max())
    print(f"OK  real-time == offline on {len(d)} samples ({int(batch['reliable'].sum())} reliable)")


def test_hr_rms_direct_path_with_synthetic_pairs():
    """Only checks the CODE PATH of the future direct HR+RMS model (needs paired CPET data)."""
    from sklearn.ensemble import ExtraTreesRegressor
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); rng = np.random.RandomState(0); prof = []
        for i in range(4):
            t = np.arange(0, 600, 3.0); k = np.clip(t / 600, 0, 1)
            pd.DataFrame({"athlete_id": f"S{i}", "time_s": t, "hr": 70 + 100 * k + rng.normal(0, 2, len(t)),
                          "rms": 0.1 + 1.2 * k + rng.normal(0, .03, len(t)), "vo2_ml_kg_min": 6 + 40 * k}).to_csv(td / f"S{i}.csv", index=False)
            prof.append({"athlete_id": f"S{i}", "age": 20 + i, "sex": "M", "height_cm": 175, "weight_kg": 65})
        pd.DataFrame(prof).to_csv(td / "profiles.csv", index=False)
        D = dataset.table_from_items(data_paired.load_paired_folder(td), "hr_rms")
        cols = features.FEATURE_MODES["hr_rms"]
        m = ExtraTreesRegressor(50, random_state=0).fit(D[cols], D["vo2_rel"])
        art = {"mode": "hr_rms", "features": cols, "model": m, "vo2_rel_range": [6, 46], "type": "base"}
        c = inference.predict_curve(art, pd.DataFrame({"t": np.arange(0, 120, 3.0), "hr": 120.0, "rms": 0.6}), PROFILE)
        assert np.isfinite(c["vo2_rel"].iloc[-1])
    print("OK  direct hr_rms code path (paired loader -> features -> train -> predict)")


if __name__ == "__main__":
    test_no_speed_grade(); test_causality(); test_segmenter_logic(); test_streaming_equals_batch()
    test_hr_rms_direct_path_with_synthetic_pairs()
    print("\nALL TESTS PASSED")
