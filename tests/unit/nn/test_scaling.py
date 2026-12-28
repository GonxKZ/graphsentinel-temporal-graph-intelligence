"""How the columns get to a network, against values worked out by hand."""

import math

import numpy as np
import pytest

from graphsentinel.contracts.arrays import Columns
from graphsentinel.nn.scaling import Scaling

NAN = float("nan")
NAMES = ("amount", "fee")


def rows(*values: list[float]) -> Columns:
    return np.array(values, dtype=np.float32)


def test_a_column_is_standardised_and_its_tail_is_folded() -> None:
    scaling = Scaling.fit(rows([1, 10], [3, 30]), NAMES)  # means 2 and 20, deviations 1 and 10
    found = scaling.apply(rows([2, 20], [3, 10], [102, 0]), NAMES)
    expected = [[0, 0], [math.log(2), -math.log(2)], [math.log(101), -math.log(3)]]
    np.testing.assert_allclose(found, expected, rtol=1e-6)
    assert found.dtype == np.float32


def test_a_null_becomes_a_mean_value_and_says_that_it_was_missing() -> None:
    scaling = Scaling.fit(rows([1, 10], [3, NAN], [2, 30]), NAMES)
    assert scaling.outputs == ("amount", "fee", "fee_missing")
    found = scaling.apply(rows([NAN, NAN], [2, 20]), NAMES)
    np.testing.assert_array_equal(found, [[0, 0, 1], [0, 0, 0]])  # nobody learnt what a missing amount means


@pytest.mark.parametrize("training", [rows([5, 1], [5, 2]), rows([NAN, 1], [NAN, 2])])
def test_a_column_without_any_change_in_training_stays_small(training: Columns) -> None:
    found = Scaling.fit(training, NAMES).apply(rows([6, 1]), NAMES)
    assert abs(found[0, 0]) <= math.log(8)


def test_columns_with_other_names_are_not_scored() -> None:
    scaling = Scaling.fit(rows([1, 10], [3, 30]), NAMES)
    with pytest.raises(ValueError, match="amount, fee"):
        scaling.apply(rows([1, 10]), ("fee", "amount"))


def test_it_is_the_same_after_going_through_a_file() -> None:
    values = np.random.default_rng(0).lognormal(0, 5, (100, 2)).astype(np.float32)
    scaling = Scaling.fit(values, NAMES)
    again = Scaling.model_validate_json(scaling.model_dump_json())
    np.testing.assert_array_equal(again.apply(values, NAMES), scaling.apply(values, NAMES))
