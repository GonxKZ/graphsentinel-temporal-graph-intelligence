"""Calibrators against scikit-learn, and what each of them can and cannot put right."""

from collections.abc import Callable

import numpy as np
import pytest

from graphsentinel.contracts.arrays import Floats, Mask
from graphsentinel.contracts.releases import Calibration
from graphsentinel.evaluation.calibration import CALIBRATORS
from tests.unit.evaluation import reference

GRID = np.linspace(-9, 9, 61)


def sigmoid(logit: Floats) -> Floats:
    return 1 / (1 + np.exp(-logit))


def cases(seed: int, *, size: int = 4000, slope: float = 1.0, shift: float = 0.0) -> tuple[Floats, Mask]:
    """Logits whose real probability is the sigmoid of a line on them."""
    rng = np.random.default_rng(seed)
    logit = rng.normal(-1, 2, size)
    return logit, rng.random(size) < sigmoid(slope * logit + shift)


def smoothed(illicit: Mask) -> Floats:
    positive = illicit.sum()
    return np.where(illicit, (positive + 1) / (positive + 2), 1 / (len(illicit) - positive + 2))


def alone(logit: Floats) -> Floats:
    return logit[:, None]


def both_sides(logit: Floats) -> Floats:
    return np.column_stack([np.log(sigmoid(logit)), -np.log(1 - sigmoid(logit))])


@pytest.mark.parametrize(("name", "columns"), [("platt", alone), ("beta", both_sides)])
def test_the_curves_agree_with_the_logistic_regression_of_scikit_learn(
    name: str, columns: Callable[[Floats], Floats]
) -> None:
    logit, illicit = cases(0, size=500, slope=0.6, shift=-0.4)
    expected = reference.logistic(columns(logit), smoothed(illicit), columns(GRID))
    np.testing.assert_allclose(CALIBRATORS[name](logit, illicit).probabilities(GRID), expected, atol=1e-5)


def test_isotonic_agrees_with_scikit_learn_also_with_equal_scores() -> None:
    logit, illicit = cases(1, size=300)
    logit = np.round(logit, 1)
    expected = reference.isotonic(logit, illicit, GRID)
    np.testing.assert_allclose(
        CALIBRATORS["isotonic"](logit, illicit).probabilities(GRID), expected, atol=1e-12
    )


@pytest.mark.parametrize("name", ["platt", "beta", "isotonic"])
def test_a_score_that_exaggerates_and_is_displaced_is_put_right(name: str) -> None:
    logit, illicit = cases(2, size=40_000, slope=0.5, shift=-1.0)
    asked = np.linspace(-4, 3, 15)
    found = CALIBRATORS[name](logit, illicit).probabilities(asked)
    np.testing.assert_allclose(found, sigmoid(0.5 * asked - 1), atol=0.04)


def test_the_temperature_puts_right_the_exaggeration_but_not_the_displacement() -> None:
    logit, illicit = cases(3, size=40_000, slope=0.5)
    line = CALIBRATORS["temperature"](logit, illicit).line
    assert line is not None
    assert line == pytest.approx((0.5, 0), abs=0.02)
    logit, illicit = cases(3, size=40_000, slope=1.0, shift=-2.0)
    said = CALIBRATORS["temperature"](logit, illicit).probabilities(logit)
    assert said.mean() > 1.5 * illicit.mean()


def test_none_is_the_plain_sigmoid() -> None:
    logit, illicit = cases(4, size=50)
    np.testing.assert_allclose(CALIBRATORS["none"](logit, illicit).probabilities(GRID), sigmoid(GRID))


@pytest.mark.parametrize("name", CALIBRATORS)
def test_no_calibrator_reverses_the_order_or_leaves_the_range(name: str) -> None:
    logit, illicit = cases(5, size=400, slope=-1.0)  # the earlier window says exactly the opposite
    said = CALIBRATORS[name](logit, illicit).probabilities(np.array([-800.0, *GRID, 800.0]))
    assert np.all(np.diff(said) >= 0)
    assert np.all((said >= 0) & (said <= 1))


@pytest.mark.parametrize("name", ["platt", "beta", "temperature"])
def test_a_few_well_separated_cases_do_not_promise_a_certainty(name: str) -> None:
    logit, illicit = np.array([-3.0, -2.0, -1.0, 2.0, 3.0]), np.array([False, False, False, True, True])
    said = CALIBRATORS[name](logit, illicit).probabilities(logit)
    assert 0.05 < said.min() < said.max() < 0.95


def test_platt_smooths_the_classes_as_if_each_had_one_more_case_of_both() -> None:
    logit, illicit = np.array([-1.0, -1.0, -1.0, 1.0]), np.array([False, False, False, True])
    said = CALIBRATORS["platt"](logit, illicit).probabilities(np.array([-1.0, 1.0]))
    np.testing.assert_allclose(said, [1 / 5, 2 / 3], rtol=1e-4)


@pytest.mark.parametrize("name", CALIBRATORS)
def test_only_a_line_on_the_logit_can_be_released(name: str) -> None:
    logit, illicit = cases(6, size=400)
    fitted = CALIBRATORS[name](logit, illicit)
    assert (fitted.line is not None) is (name in {"none", "platt", "temperature"})
    if fitted.line:
        slope, intercept = fitted.line
        released = Calibration(slope=slope, intercept=intercept, start=0, end=1)
        np.testing.assert_allclose(released.probabilities(GRID), fitted.probabilities(GRID))
