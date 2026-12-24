import numpy as np

from src.cleaning import clean_hr, clean_rms, to_grid
from src.windowing import wearable_windows, window_means


def test_hr_range_and_jump(cfg):
    t = np.arange(0, 30, 3.0)
    hr = np.array([100, 101, 102, 250, 103, 160, 104, 105, 20, 106.0])
    out, st = clean_hr(t, hr, cfg)
    assert np.isnan(out[3]) and np.isnan(out[8])            # out of range
    assert np.isnan(out[5])                                  # >20 % jump vs last kept value
    assert not np.isnan(out[4]) and not np.isnan(out[6])     # normal values survive (no cascade)
    assert st["hr_out_of_range"] == 2 and st["hr_jump"] == 1


def test_no_cascade_after_long_gap(cfg):
    t = np.array([0, 3, 6, 100, 103.0])
    hr = np.array([100, 100, 100, 150, 150.0])               # legit change after a 94-s gap
    out, st = clean_hr(t, hr, cfg)
    assert not np.isnan(out).any()


def test_nonwear_flat_zero_rms_with_missing_hr(cfg):
    t = np.arange(0, 900, 3.0)
    rms = np.r_[np.full(150, 0.0), np.random.default_rng(0).uniform(5, 50, len(t) - 150)]
    th = t[150:]
    hr = np.random.default_rng(1).uniform(90, 120, len(th))      # HR only after the flat period
    out, st = clean_rms(t, rms, th, hr, cfg)
    assert st["rms_nonwear"] >= 140 and np.isnan(out[:100]).all() and not np.isnan(out[200:]).any()


def test_flat_zero_rms_with_valid_hr_is_kept(cfg):
    t = np.arange(0, 900, 3.0)
    rms = np.zeros(len(t))
    hr = np.full(len(t), 70.0)
    out, st = clean_rms(t, rms, t, hr, cfg)
    assert st["rms_nonwear"] == 0                            # sitting still with a plausible HR is NOT non-wear


def test_windows_values_and_min_valid(cfg):
    n = 300
    hr = np.full(n, 100.0)
    rms = np.full(n, 20.0)
    hr[::3] = 100.0                                          # nominal 3-s sampling -> sparse grid
    hg = np.full(n, np.nan); hg[::3] = 100.0
    rg = np.full(n, np.nan); rg[::3] = 20.0
    w = wearable_windows(0.0, hg, rg, cfg)
    assert len(w) == (n - 60) // 10 + 1
    assert np.allclose(w["pulse"], 0.2) and np.allclose(w["valid_frac"], 1.0)
    rg2 = rg.copy(); rg2[100:180] = np.nan                   # a hole -> windows below min fraction dropped
    w2 = wearable_windows(0.0, hg, rg2, cfg)
    assert len(w2) < len(w) and w2["valid_frac"].min() >= cfg["windowing"]["min_valid_fraction"]


def test_window_means_step():
    s, m, c = window_means({"x": np.arange(120, dtype=float)}, 60, 10)
    assert len(s) == 7 and m["x"][0] == 29.5 and c["x"][0] == 60


def test_to_grid_mean_in_same_second():
    g = to_grid(np.array([0.2, 0.7, 3.1]), np.array([10.0, 20.0, 5.0]), 0.0, 5)
    assert g[0] == 15.0 and g[3] == 5.0 and np.isnan(g[1])
