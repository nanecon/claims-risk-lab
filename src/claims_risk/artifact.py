"""Fit, save and load the served model."""

import importlib.metadata as metadata
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

from claims_risk.features import make_features
from claims_risk.flexible import Average, FlexibleTail, boosting, spline_logit

LIBRARIES = ["numpy", "scikit-learn", "scipy", "lightgbm"]
# range covered by the out-of-panel tests
MIN_LEVEL, MAX_LEVEL = 25_000, 100_000


def library_versions():
    return {name: metadata.version(name) for name in LIBRARIES}


def train(people, target="TOTPRVY2", trained_on=""):
    X, y = make_features(people), people[target].to_numpy(float)
    model = Average(FlexibleTail(spline_logit, personal=True), FlexibleTail(boosting, personal=True))
    model.fit(X, y)
    threshold = max(m.u_ for m in model.models)
    if threshold > MIN_LEVEL:
        raise ValueError(f"Tail threshold {threshold:.0f} is above the lowest level served.")
    info = {
        "version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
        "trained_on": trained_on,
        "people": len(people),
        "people_above_level": {str(a): int((y > a).sum()) for a in (25_000, 50_000, 100_000)},
        "features": list(X.columns),
        "libraries": library_versions(),
    }
    return {"model": model, "info": info}


def save(bundle, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load(path):
    """Load a saved model. joblib files can execute code, so only load your own."""
    bundle = joblib.load(path)
    saved, here = bundle["info"]["libraries"], library_versions()
    if saved != here:
        raise RuntimeError(f"Model was trained with {saved}, but this environment has {here}. Retrain it here.")
    return bundle


def score(bundle, people, level):
    """P(spending > level) and E[(spending - level)+] for each person."""
    X = make_features(people)
    if list(X.columns) != bundle["info"]["features"]:
        raise RuntimeError("Features do not match the ones used in training.")
    model = bundle["model"]
    return np.asarray(model.prob_above(X, level)), np.asarray(model.expected_excess(X, level))
