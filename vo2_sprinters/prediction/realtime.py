"""REAL-TIME engine: HR + RMS in, reliable-segment flag + VO2 + VO2max out, one sample at a time.

    from prediction.realtime import RealtimeSprintVO2
    rt = RealtimeSprintVO2(profile=dict(age=22, sex="M", height_cm=178, weight_kg=65),
                           rms_ref=310.0, hr_max_obs=196)       # from outputs/athlete_calibration.csv (optional)
    out = rt.update(t=12.0, hr=131, rms=240)                    # t in seconds; call every 1-3 s
    out["reliable"], out["vo2_ml_kg_min"], out["vo2max_peak_reliable"], out["vo2max_at_hrmax"]

Keeps only the last 200 s (constant memory). Output equals predict_batch.py exactly (tests/test_all.py).
VO2 is produced for every sample; 'reliable' says whether to trust it. VO2max uses reliable samples only.
"""
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd

import config
from common import calibration, inference
from segmentation import segmenter


class RealtimeSprintVO2:
    def __init__(self, profile, base_model=None, rms_hr_model=None, rms_ref=None, hr_max_obs=None, athlete_id=None):
        self.profile = dict(profile)
        self.base = base_model if isinstance(base_model, dict) else inference.load_artifact(str(base_model or config.BASE_MODEL))
        if rms_hr_model is None and config.RMS_HR_MODEL.exists():
            rms_hr_model = joblib.load(config.RMS_HR_MODEL)
        elif isinstance(rms_hr_model, (str, Path)):
            rms_hr_model = joblib.load(rms_hr_model)
        if athlete_id and rms_ref is None:
            c = calibration.load_calibration().get(str(athlete_id), {})
            rms_ref, hr_max_obs = c.get("rms_ref"), hr_max_obs or c.get("hr_max_obs")
        self.rms_ref, self.hr_max_obs = rms_ref, hr_max_obs
        self.seg = segmenter.StreamingSegmenter(self.profile, rms_ref, rms_hr_model)
        self._hr_buf = deque()                 # (t, hr, rms) for VO2 features
        self._rel_hist = deque()               # (t, vo2_abs) of reliable samples inside the last 30 s
        self.peak_abs = float("nan")
        self._hr_seen = deque(maxlen=20000)

    def update(self, t, hr, rms=None):
        t = float(t)
        s = self.seg.update(t, hr, rms)
        self._hr_buf.append((t, np.nan if hr is None else float(hr)))
        while self._hr_buf and t - self._hr_buf[0][0] > config.BUFFER_S:
            self._hr_buf.popleft()
        curve = inference.predict_curve(self.base, pd.DataFrame(self._hr_buf, columns=["t", "hr"]), self.profile)
        last = curve.iloc[-1]
        vo2_abs = float(last["vo2_abs"])
        if hr is not None and np.isfinite(hr) and config.HR_MIN < hr < config.HR_MAX:
            self._hr_seen.append(float(hr))
        if s["reliable"] and np.isfinite(vo2_abs):
            self._rel_hist.append((t, vo2_abs))
        while self._rel_hist and t - self._rel_hist[0][0] > config.VO2MAX_WINDOW_S:
            self._rel_hist.popleft()
        if len(self._rel_hist) >= 5:
            m = float(np.mean([v for _, v in self._rel_hist]))
            self.peak_abs = m if not np.isfinite(self.peak_abs) else max(self.peak_abs, m)
        w = float(self.profile["weight_kg"])
        hrmax = self.hr_max_obs or (float(np.percentile(self._hr_seen, 99)) if len(self._hr_seen) > 100 else None)
        return {"t": t, "hr": float(last["hr"]), "reliable": bool(s["reliable"]), "run_s": float(s["run_s"]),
                "segment_id": int(s["segment_id"]), "hr_steady": bool(s["hr_steady"]), "rms_steady": bool(s["rms_steady"]),
                "coherent": bool(s["coherent"]), "hr_expected_from_rms": float(s["hr_hat"]),
                "vo2_ml_kg_min": float(last["vo2_rel"]), "vo2_ml_min": vo2_abs,
                "vo2max_peak_reliable": self.peak_abs / w if np.isfinite(self.peak_abs) else float("nan"),
                "vo2max_at_hrmax": inference.vo2max_at_hrmax(self.base, self.profile, hrmax) if hrmax else float("nan")}


if __name__ == "__main__":      # demo: python prediction/realtime.py examples/example_session.csv
    df = pd.read_csv(sys.argv[1])
    rt = RealtimeSprintVO2(dict(age=22, sex="M", height_cm=178, weight_kg=65))
    for _, r in df.iterrows():
        o = rt.update(r["timestamp"], r["hr"], r["rms"])
        print(f"t={o['t']:6.1f}  HR={o['hr']:5.1f}  reliable={str(o['reliable']):5s}  VO2={o['vo2_ml_kg_min']:5.1f}  VO2max(reliable)={o['vo2max_peak_reliable']:5.1f}")
