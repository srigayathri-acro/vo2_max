import re
from pathlib import Path
import numpy as np, pandas as pd
from . import config as C


def athlete_name(folder: Path) -> str:
    for f in sorted(folder.glob("*.zip")) + sorted(folder.glob("*.csv")):
        m = re.match(r"^(.+?)_(Corrected|Accelerometer|HR-Quality|Readiness|Training)", f.name)
        if m:
            return m.group(1).replace("-", " ").strip()
    return folder.name


def _tok(s): return [w for w in re.split(r"[^a-z]+", s.lower()) if w]


def match_cpet_rows(name: str, T: pd.DataFrame) -> pd.DataFrame:
    """Rows of the lab-test table that belong to this athlete (initials must match a *different* token)."""
    at = _tok(name); full = [w for w in at if len(w) > 1]; ini = [w for w in at if len(w) == 1]
    keep = []
    for s in T["subject"]:
        ct = _tok(s)
        if not all(w in ct for w in full):
            keep.append(False); continue
        rest = list(ct)
        for w in full: rest.remove(w)
        keep.append(all(any(c.startswith(i) for c in rest) for i in ini))
    return T[keep]


def get_profile(name, overrides: dict) -> dict:
    """sex/age/height/weight: overrides > matching lab test (data/subjects_table.csv) > None (caller prompts)."""
    prof = dict(sex=None, age=None, height_cm=None, weight_kg=None, source="")
    tbl = C.OUT_DIR / "subjects_table.csv"
    if tbl.exists():
        hit = match_cpet_rows(name, pd.read_csv(tbl))
        if len(hit):
            r = hit.iloc[-1]
            prof.update(sex=r["sex"], age=float(r["age"]), height_cm=float(r["height_cm"]), weight_kg=float(r["weight_kg"]),
                        source="lab test: " + str(r["subject"])[:40], cpet_rest_hr=float(hit["rest_hr"].median()))
    for k, v in overrides.items():
        if v is not None:
            prof[k] = v; prof["source"] += " +manual " + k
    return prof
