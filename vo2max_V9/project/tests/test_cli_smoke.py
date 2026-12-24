"""predict_cli on synthetic generic-format data with a tiny model trained on synthetic data."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tests.conftest import make_athlete, make_lab
from src.calibration import fit_design1, fit_design2
from src.models import AnthroModel
from src.validation import athletes_frame


def _model_dir(tmp_path, cfg):
    lw, ls = make_lab()
    ath = [make_athlete(f"A{i}", 45 + 2 * i, seed=i + 1) for i in range(8)]
    rng = np.random.default_rng(0)
    d1 = fit_design1(ath, lw, ls, cfg, rng)
    d2 = fit_design2(ath, d1.lab.hrr_bounds, cfg, rng, thr=d1.thr, thr_info=d1.thr_info)
    af = athletes_frame(ath)
    am = AnthroModel(cfg["model"]["anthro_features"], 3.0).fit(af, "target")
    meta = dict(version="test", trained="now", n_athletes=8, n_lab_tests=len(d1.lab.test_ids), config={k: v for k, v in cfg.items() if not k.startswith("_")})
    (tmp_path / "wearable_model.json").write_text(json.dumps(dict(
        meta=meta, design1=d1.params(), design2=d2.params(), mean_baseline=float(af["target"].mean()),
        anthro=dict(features=am.features, alpha=am.alpha, mu=am.mu.tolist(), sd=am.sd.tolist(), coef=am.coef.tolist(), intercept=am.intercept)), default=float))
    return tmp_path


def _synthetic_folder(tmp_path):
    rng = np.random.default_rng(3)
    n = 3 * 3600 // 3
    t0 = pd.Timestamp("2025-03-01 10:00", tz="UTC")
    ts = t0 + pd.to_timedelta(np.arange(n) * 3, unit="s")
    rms = np.exp(rng.normal(3.5, 1.2, n))
    hr = np.clip(70 + 20 * np.log1p(rms) / 3 + rng.normal(0, 4, n), 45, 195)
    d = tmp_path / "new_athlete"
    d.mkdir()
    pd.DataFrame({"timestamp": ts.astype(str), "value": hr}).to_csv(d / "session1_hr.csv", index=False)
    pd.DataFrame({"timestamp": ts.astype(str), "value": rms}).to_csv(d / "session1_rms.csv", index=False)
    return d


def test_cli_smoke(tmp_path, cfg, monkeypatch):
    import predict_cli
    mdir = _model_dir(tmp_path / "m", cfg) if (tmp_path / "m").mkdir() is None else None
    folder = _synthetic_folder(tmp_path)
    out = tmp_path / "out"
    cfg_min = 0.5
    rc = predict_cli.main([str(folder), "--name", "synth", "--age", "22", "--sex", "M", "--weight", "70", "--height", "175",
                           "--models-dir", str(mdir), "--output-dir", str(out)])
    assert rc == 0
    d = out / "synth"
    for f in ("predictions.csv", "window_table.csv", "class_summary.csv", "report.md", "timeseries_classes.png", "class_distribution.png"):
        assert (d / f).exists(), f
    p = pd.read_csv(d / "predictions.csv")
    assert np.isfinite(p["prediction"]).all() and len(p) == 6


def test_cli_missing_model_gives_clear_error(tmp_path, capsys):
    import predict_cli
    f = _synthetic_folder(tmp_path)
    rc = predict_cli.main([str(f), "--models-dir", str(tmp_path / "nope"), "--output-dir", str(tmp_path / "o")])
    assert rc == 2 and "03_calibrate_wearable" in capsys.readouterr().err
