"""LOSO must never let the held-out athlete's label, windows or linked lab tests influence its own fold."""
import numpy as np

from tests.conftest import make_athlete, make_lab
from src.validation import run_loso


def _athletes(label_x=50.0):
    labels = [48, 52, 55, 60, 45, 58, 50.0]
    ath = [make_athlete(f"A{i}", labels[i], seed=i + 1) for i in range(7)]
    ath[0].label = label_x
    return ath


def test_heldout_label_does_not_change_own_prediction(cfg):
    lw, ls = make_lab()
    r1 = run_loso(_athletes(40.0), lw, ls, cfg).per_athlete.set_index("person")
    r2 = run_loso(_athletes(70.0), lw, ls, cfg).per_athlete.set_index("person")
    for col in ("pred_d1", "pred_d2", "anthro", "mean_baseline", "d1_class_p1", "d1_class_ppw"):
        assert r1.loc["A0", col] == r2.loc["A0", col], col                       # A0's own label is unused in its fold
    assert r1.loc["A1", "mean_baseline"] != r2.loc["A1", "mean_baseline"]       # ...but IS used when A1 is held out


def test_heldout_windows_do_not_change_thresholds(cfg):
    lw, ls = make_lab()
    a = _athletes()
    f1 = run_loso(a, lw, ls, cfg).folds.set_index("held_out")
    a2 = _athletes()
    a2[0].windows = a2[0].windows.assign(rms=a2[0].windows["rms"] * 7, pulse=a2[0].windows["pulse"] * 7)
    f2 = run_loso(a2, lw, ls, cfg).folds.set_index("held_out")
    assert f1.loc["A0", "rms_thr"] == f2.loc["A0", "rms_thr"]
    assert f1.loc["A0", "c_class_p1"] == f2.loc["A0", "c_class_p1"]
    assert f1.loc["A1", "rms_thr"] != f2.loc["A1", "rms_thr"]                   # other folds do see A0's windows


def test_linked_lab_tests_are_removed_from_fold(cfg):
    lw, ls = make_lab()
    links = {"A0": {"T0", "T1"}}
    f = run_loso(_athletes(), lw, ls, cfg, links).folds.set_index("held_out")
    assert f.loc["A0", "lab_tests_removed_for_leakage"] == 2
    assert f.loc["A0", "n_lab_tests"] == f.loc["A1", "n_lab_tests"] - 2


def test_all_methods_present_and_finite(cfg):
    lw, ls = make_lab()
    r = run_loso(_athletes(), lw, ls, cfg).per_athlete
    for c in ("pred_d1", "pred_d2", "anthro", "mean_baseline"):
        assert np.isfinite(r[c]).all()
