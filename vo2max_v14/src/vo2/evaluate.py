"""Leave-one-athlete-out (LOAO): each athlete is predicted by a model that never saw that athlete."""
from __future__ import annotations
import numpy as np
import pandas as pd


def loao(model, table: pd.DataFrame) -> pd.DataFrame:
    out = []
    for i in range(len(table)):
        tr, te = table.drop(table.index[i]), table.iloc[[i]]
        m = type(model).__new__(type(model)); m.__dict__.update(model.__dict__)
        m.fit(tr)
        out.append(dict(athlete=te["athlete"].iloc[0], session_type=te["session_type"].iloc[0], actual=te["vo2max"].iloc[0],
                        pred=float(m.predict(te)[0]), feats=",".join(getattr(m, "feats", []))))
    r = pd.DataFrame(out); r["err"] = r["pred"] - r["actual"]
    return r


def summarise(r: pd.DataFrame, ci=(2, 3, 5)) -> dict:
    e = r["err"].abs()
    s = dict(n=len(r), mae=e.mean(), rmse=float(np.sqrt((r["err"] ** 2).mean())), bias=r["err"].mean(), max_abs=e.max(),
             pearson_r=float(np.corrcoef(r["pred"], r["actual"])[0, 1]) if r["pred"].std() > 0 else float("nan"))
    for c in ci:
        s[f"within_{c}"] = float((e <= c).mean())
    for g, x in r.groupby("session_type"):
        s[f"mae_{g}"] = x["err"].abs().mean()
    return s
