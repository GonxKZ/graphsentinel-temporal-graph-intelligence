"""The same numbers from scikit-learn, which declares no types: this module gives them some."""

from importlib import import_module
from typing import Any

import numpy as np

from graphsentinel.contracts.arrays import Floats, Mask

_metrics: Any = import_module("sklearn.metrics")
_isotonic: Any = import_module("sklearn.isotonic")
_linear: Any = import_module("sklearn.linear_model")


def average_precision(illicit: Mask, score: Floats) -> float:
    return float(_metrics.average_precision_score(illicit, score))


def roc_auc(illicit: Mask, score: Floats) -> float:
    return float(_metrics.roc_auc_score(illicit, score))


def f1(illicit: Mask, alert: Mask, average: str) -> float:
    return float(_metrics.f1_score(illicit, alert, average=average, zero_division=0))


def brier(illicit: Mask, probability: Floats) -> float:
    return float(_metrics.brier_score_loss(illicit, probability))


def brier_skill(illicit: Mask, probability: Floats) -> float:
    return float(_metrics.d2_brier_score(illicit, probability))


def isotonic(score: Floats, illicit: Mask, asked: Floats) -> Floats:
    fitted = _isotonic.IsotonicRegression(out_of_bounds="clip").fit(score, illicit)
    return np.asarray(fitted.predict(asked), dtype=np.float64)


def logistic(columns: Floats, wanted: Floats, asked: Floats) -> Floats:
    """Fit without any penalty. A target of 0.9 is a case that is illicit nine times out of ten."""
    twice, classes = np.concatenate([columns, columns]), np.repeat([True, False], len(columns))
    model = _linear.LogisticRegression(alpha=0, tol=1e-12, max_iter=10_000)
    model.fit(twice, classes, sample_weight=np.concatenate([wanted, 1 - wanted]))
    return np.asarray(model.predict_proba(asked), dtype=np.float64)[:, 1]
