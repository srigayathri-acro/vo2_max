"""Writes a SYNTHETIC dataset with the same file layout as the PhysioNet treadmill dataset (subject-info.csv +
test_measure.csv) so the public-data code path can be tested without internet:

    python tests/make_synthetic_public.py data/public/_synthetic 40
    python main.py wide-train --public-dir data/public/_synthetic --public-sex1-is female --cv-trees 30 --trees 40
(numbers from synthetic data are meaningless - this only checks that the pipeline runs).  Column names follow the
real files as far as they could be checked; if the real files differ, add aliases in core/public_data.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/public/_synthetic")
n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
rng = np.random.RandomState(0)
out.mkdir(parents=True, exist_ok=True)
subj, meas = [], []
for i in range(n):
    age, sex = rng.randint(12, 63), rng.randint(0, 2)             # sex coded 0/1 (numeric on purpose)
    h, w = rng.normal(172 - 10 * sex, 8), rng.normal(70 - 10 * sex, 10)
    vo2max = float(np.clip(rng.normal(48 - 0.3 * (age - 25) - 7 * sex, 7), 25, 75))
    hrmax, hrrest = 208 - 0.7 * age + rng.normal(0, 6), rng.normal(70, 8)
    t = np.arange(0, 600 + rng.randint(0, 300), 2.5)
    frac = np.clip(t / t.max(), 0, 1) ** 1.2
    hr = hrrest + frac * (hrmax - hrrest) + rng.normal(0, 1.5, len(t))
    vo2 = (3.5 + frac * (vo2max - 3.5) + rng.normal(0, 1.5, len(t))) * w          # ml/min, absolute
    subj.append(dict(ID_test=i + 1, ID=i + 1, Age=age, Weight=round(w, 1), Height=round(h, 1), Humidity=50, Temperature=22, Sex=sex))
    meas += [dict(ID_test=i + 1, time=a, Speed=6 + 12 * f, HR=round(b), VO2=c, VCO2=c * 1.05, RR=20 + 30 * f, VE=20 + 100 * f)
             for a, f, b, c in zip(t, frac, hr, vo2)]
pd.DataFrame(subj).to_csv(out / "subject-info.csv", index=False)
pd.DataFrame(meas).to_csv(out / "test_measure.csv", index=False)
print(f"wrote {n} synthetic tests to {out}")
