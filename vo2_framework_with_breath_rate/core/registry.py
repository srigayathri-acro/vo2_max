"""Sport registry + router.  load_model('sprint') returns the sprint model; if a sport has no model of its own
the MAIN (generic) model is used."""
import joblib

import config

REGISTRY = {}


def register(cls):
    REGISTRY[cls.sport] = cls
    return cls


def load_model(sport, fallback=True):
    p = config.MODELS_DIR / sport / "model.joblib"
    if p.exists():
        return joblib.load(p)
    g = config.MODELS_DIR / "generic" / "model.joblib"
    if fallback and g.exists():
        print(f"[router] no '{sport}' model found - using the MAIN (generic) model")
        return joblib.load(g)
    raise SystemExit(f"No trained model for '{sport}'. Run:  python main.py train --sport {sport}")
