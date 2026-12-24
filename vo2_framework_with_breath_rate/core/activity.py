"""Activity-state detection from accelerometer RMS  ->  rest / moving / sprint.

RMS scale differs between athletes (sensor placement), so the two thresholds are learned PER ATHLETE with a
3-component Gaussian mixture on log10(RMS+1). When an athlete has too little data, global thresholds
(median over all training athletes) are used instead."""
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

import config

STATE_NAMES = {0: "rest", 1: "moving", 2: "sprint"}
MIN_SAMPLES_FOR_ATHLETE_FIT = 1200       # 3 s samples  ( = 1 hour of data )


def _log(rms):
    return np.log10(np.clip(np.asarray(rms, float), 0, None) + 1.0)


def fit_edges(rms) -> tuple | None:
    """Return (rest|moving edge, moving|sprint edge) in log10 units, or None if the fit is not trustworthy."""
    x = _log(rms)
    x = x[np.isfinite(x)].reshape(-1, 1)
    if len(x) < MIN_SAMPLES_FOR_ATHLETE_FIT:
        return None
    g = GaussianMixture(3, random_state=config.RANDOM_STATE, n_init=3).fit(x)
    m = np.sort(g.means_.ravel())
    if (np.diff(m) < 0.25).any():            # components not separated -> do not trust
        return None
    return float((m[0] + m[1]) / 2), float((m[1] + m[2]) / 2)


class ActivityModel:
    def __init__(self):
        self.global_edges = (np.log10(31.0), np.log10(251.0))    # sensible default until fitted
        self.athlete_edges = {}

    def fit(self, athletes):
        edges = []
        for a in athletes:
            if not a.sessions:
                continue
            e = fit_edges(pd.concat([s.df.rms for s in a.sessions]))
            if e:
                self.athlete_edges[a.name] = e
                edges.append(e)
        if edges:
            self.global_edges = tuple(np.median(np.array(edges), axis=0))
        return self

    def edges_for(self, rms_all) -> tuple:
        return fit_edges(rms_all) or self.global_edges

    @staticmethod
    def classify(rms, edges) -> np.ndarray:
        x = pd.Series(_log(rms)).rolling(5, min_periods=1, center=True).median().values   # 15 s median filter
        st = np.where(x < edges[0], 0, np.where(x < edges[1], 1, 2)).astype(float)
        st[~np.isfinite(x)] = np.nan
        return st
