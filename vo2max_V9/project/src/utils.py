"""Small shared helpers: name matching, unit conversion, hashing, seeding."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable

import numpy as np

SEED_DEFAULT = 42


def set_seed(seed: int = SEED_DEFAULT) -> np.random.Generator:
    """Seed numpy's global RNG and return a dedicated Generator."""
    np.random.seed(seed)
    return np.random.default_rng(seed)


# ---------------------------------------------------------------- unit helpers
def ml_min_to_ml_kg_min(vo2_ml_min, weight_kg: float):
    """Absolute VO2 (mL/min) -> relative VO2 (mL/kg/min)."""
    if not weight_kg or weight_kg <= 0:
        raise ValueError("weight_kg must be > 0 to convert mL/min -> mL/kg/min")
    return np.asarray(vo2_ml_min, dtype=float) / weight_kg


def ml_kg_min_to_ml_min(vo2_ml_kg_min, weight_kg: float):
    """Relative VO2 (mL/kg/min) -> absolute VO2 (mL/min)."""
    if not weight_kg or weight_kg <= 0:
        raise ValueError("weight_kg must be > 0 to convert mL/kg/min -> mL/min")
    return np.asarray(vo2_ml_kg_min, dtype=float) * weight_kg


def mets_from_vo2_kg(vo2_ml_kg_min):
    """1 MET = 3.5 mL/kg/min."""
    return np.asarray(vo2_ml_kg_min, dtype=float) / 3.5


# ---------------------------------------------------------------- name helpers
def tokens(name: str) -> list[str]:
    """Lower-case alphanumeric tokens of a name / file stem."""
    return re.findall(r"[a-z0-9]+", str(name).lower())


def anagram_key(name: str) -> str:
    """Order- and spacing-insensitive key: 'Ajay D' == 'D Ajay', 'Manoj Kumar S' == 'Manojkumar S'."""
    return "".join(sorted("".join(tokens(name))))


def name_match(label_name: str, other: str) -> str:
    """Return 'full', 'partial' or 'none' for a label name vs a file/folder name.

    full    : anagram keys identical, or every token matches (single-letter initials must
              match a single-letter token).
    partial : all multi-letter tokens match but an initial is absent or different.
    """
    if anagram_key(label_name) == anagram_key(other):
        return "full"
    lt, ot = tokens(label_name), tokens(other)
    joined = "".join(ot)
    long_ok = all((t in ot) or (t in joined) for t in lt if len(t) > 1)
    if not long_ok:
        return "none"
    initials = [t for t in lt if len(t) == 1]
    other_initials = [t for t in ot if len(t) == 1]
    return "full" if all(i in other_initials for i in initials) else "partial"


# ---------------------------------------------------------------- hashing
def file_sha1(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def hash_files(paths: Iterable[str | Path]) -> str:
    """Stable hash of a set of files (name + size + sha1 of each)."""
    h = hashlib.sha1()
    for p in sorted(map(Path, paths)):
        h.update(p.name.encode())
        h.update(str(p.stat().st_size).encode())
        h.update(file_sha1(p).encode())
    return h.hexdigest()
