"""Real-time, second-by-second VO2 estimation (causal: output at t uses data <= t only)."""
from __future__ import annotations
from collections import deque
import numpy as np
from . import config as C
from .features import build_features
from .model import Vo2Estimator
from .respiration import resp_from_rr


class RealtimeVO2:
    def __init__(self, estimator: Vo2Estimator, hrmax: float, vo2max: float, history_s: int = 600,
                 variant: str = C.DEFAULT_VARIANT):
        self.est, self.hrmax, self.vo2max, self.variant = estimator, hrmax, vo2max, variant
        self.hr = deque(maxlen=history_s)
        self.rr = deque(maxlen=400)                  # recent R-R (ms) if the sensor provides it
        self._resp = np.nan
        self._n = 0

    def reset(self):
        self.hr.clear(); self.rr.clear(); self._n = 0

    def update(self, hr_bpm: float, rr_ms: list[float] | None = None) -> dict:
        """Call once per second with the latest HR (bpm). Optional rr_ms = new R-R intervals this second."""
        self.hr.append(float(hr_bpm)); self._n += 1
        variant, resp = self.variant, None
        if rr_ms and "VO2_HR+Resp+ONOFF" in self.est.nets:
            self.rr.extend(rr_ms)
            if self._n % 5 == 0 and len(self.rr) > 60:          # refresh respiration every 5 s
                _, r = resp_from_rr(np.array(self.rr))
                if len(r) and np.isfinite(r[-1]):
                    self._resp = r[-1]
            if np.isfinite(self._resp):
                variant, resp = "VO2_HR+Resp+ONOFF", np.full(len(self.hr), self._resp)
        F = build_features(np.array(self.hr), self.hrmax, resp)
        pct = float(self.est.nets[variant].predict_pct(F.iloc[[-1]])[0])
        return dict(hr=hr_bpm, pct_vo2max=100 * pct, vo2=pct * self.vo2max,
                    pct_hrmax=100 * hr_bpm / self.hrmax, model=variant, warmup=self._n < 90)
