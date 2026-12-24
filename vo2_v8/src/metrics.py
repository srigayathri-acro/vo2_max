import numpy as np


def scores(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    ss = ((y - y.mean()) ** 2).sum()
    return dict(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())),
                bias=float(e.mean()), R2=float(1 - (e ** 2).sum() / ss) if ss > 0 else np.nan,
                pct_error=float(100 * np.abs(e).sum() / y.sum()), r=float(np.corrcoef(y, p)[0, 1]))


def by_intensity(y, p, pct, edges=range(0, 101, 10)):
    """MAE and %-error per %VO2max bin (paper Fig. 5)."""
    rows = []
    for lo, hi in zip(list(edges)[:-1], list(edges)[1:]):
        m = (pct * 100 >= lo) & (pct * 100 < hi + (1 if hi == 100 else 0))
        if m.sum() > 20:
            rows.append(dict(bin=f"{lo}-{hi}", n=int(m.sum()), MAE=float(np.abs(p[m] - y[m]).mean()),
                             pct_error=float(100 * np.abs(p[m] - y[m]).sum() / y[m].sum())))
    return rows
