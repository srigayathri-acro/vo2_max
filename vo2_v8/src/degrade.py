"""Make lab HR look like the wearable logger: 3-s sampling, measurement noise, short drop-outs (re-interpolated)."""
import numpy as np


def logger_like(hr, rng, sigma=1.0, step=3, p_gap=0.002, gap_s=(6, 25)):
    hr = np.asarray(hr, float); n = len(hr)
    idx = np.arange(rng.integers(0, step), n, step)
    keep = np.ones(len(idx), bool)
    for g in np.where(rng.random(len(idx)) < p_gap)[0]:                 # random short drop-outs
        keep[g: g + int(rng.integers(*gap_s) / step)] = False
    idx = idx[keep]
    if len(idx) < 5:
        return hr
    v = hr[idx] + rng.normal(0, sigma, len(idx))
    return np.interp(np.arange(n), idx, v)
