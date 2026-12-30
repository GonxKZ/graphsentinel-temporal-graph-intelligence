"""Turns logits into probabilities with what the model said of an earlier window."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy.optimize import isotonic_regression, minimize

from graphsentinel.contracts.arrays import Floats, Mask


@dataclass(frozen=True, slots=True)
class Calibrator:
    """It never reverses the order of two logits."""

    probabilities: Callable[[Floats], Floats]
    line: tuple[float, float] | None  # slope and intercept; without a line on the logit it is never released


def _sigmoid(z: Floats) -> Floats:
    return np.exp(-np.logaddexp(0, -z))


def _on_a_line(slope: float, intercept: float) -> Calibrator:
    return Calibrator(lambda logits: _sigmoid(slope * logits + intercept), (slope, intercept))


def _fit(columns: Floats, illicit: Mask, lowest: Sequence[float | None]) -> list[float]:
    """Return the weights of a sigmoid, none of them below its lowest value.

    The classes are smoothed as Platt proposed. Without that, a few well separated cases would ask
    for an infinite slope.
    """
    positive = int(illicit.sum())
    wanted = np.where(illicit, (positive + 1) / (positive + 2), 1 / (len(illicit) - positive + 2))

    def loss(weights: Floats) -> tuple[float, Floats]:
        z = columns @ weights
        slope = columns.T @ (_sigmoid(z) - wanted) / len(z)
        return float(np.mean(np.logaddexp(0, z) - wanted * z)), slope

    found = minimize(
        loss,
        np.array([0.0 if low is None else 1.0 for low in lowest]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(low, None) for low in lowest],
        options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 1000},
    )
    return found.x.tolist()


def platt(logits: Floats, illicit: Mask) -> tuple[float, float]:
    """Return the slope and the intercept of the sigmoid that turns logits into probabilities."""
    slope, intercept = _fit(np.column_stack([logits, np.ones(len(logits))]), illicit, (0, None))
    return slope, intercept


def _temperature(logits: Floats, illicit: Mask) -> Calibrator:
    """Only stretch the logits: it cannot follow a change in the share of illicit targets."""
    (slope,) = _fit(logits[:, None], illicit, (0,))
    return _on_a_line(slope, 0)


def _beta(logits: Floats, illicit: Mask) -> Calibrator:
    """Give each side of the sigmoid its own slope (Kull et al., 2017)."""

    def columns(z: Floats) -> Floats:
        return np.column_stack([-np.logaddexp(0, -z), np.logaddexp(0, z), np.ones(len(z))])

    weights = np.array(_fit(columns(logits), illicit, (0, 0, None)))
    return Calibrator(lambda z: _sigmoid(columns(z) @ weights), None)


def _isotonic(logits: Floats, illicit: Mask) -> Calibrator:
    """Take the closest function that never goes down, whatever its shape."""
    score, where = np.unique(logits, return_inverse=True)
    cases = np.bincount(where)
    height = isotonic_regression(np.bincount(where, weights=illicit) / cases, weights=cases).x
    return Calibrator(lambda z: np.interp(z, score, height), None)


CALIBRATORS: Final[Mapping[str, Callable[[Floats, Mask], Calibrator]]] = {
    "none": lambda _, __: _on_a_line(1, 0),
    "platt": lambda logits, illicit: _on_a_line(*platt(logits, illicit)),
    "beta": _beta,
    "isotonic": _isotonic,
    "temperature": _temperature,
}
