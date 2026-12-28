"""XGBoost on each transaction and on the means of its neighbours."""

import numpy as np
import pytest

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.labels import Labels
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.detectors.transaction_boosting import (
    TransactionBoosting,
    TransactionBoostingParams,
    neighbour_means,
)

NAN = float("nan")


def chain() -> TransactionGraph:
    """Transaction 2 spends from 0 and 1, and transaction 3 spends from 2."""

    def ints(*values: int) -> Ints:
        return np.array(values, dtype=np.int64)

    return TransactionGraph(
        time=ints(1, 1, 1, 1),
        columns=np.array([[1], [3], [10], [20]], dtype=np.float32),
        names=("value",),
        spent=ints(0, 1, 2),
        spender=ints(2, 2, 3),
        labels=Labels.from_optional([None] * 4, ints(1, 1, 1, 1)),
    )


@pytest.mark.parametrize(
    ("moment", "expected"),
    [
        # own value, neighbours, mean of the neighbours, mean of the means of the neighbours
        (Moment.ARRIVAL, [[1, 0, NAN, NAN], [3, 0, NAN, NAN], [10, 2, 2, 0], [20, 1, 10, 2]]),
        (Moment.CLOSE, [[1, 1, 10, 8], [3, 1, 10, 8], [10, 3, 8, 10], [20, 1, 10, 8]]),
    ],
)
def test_on_arrival_only_what_it_spends_from_counts(moment: Moment, expected: list[list[float]]) -> None:
    np.testing.assert_allclose(neighbour_means(chain(), moment, hops=2), expected)


def test_without_hops_the_graph_is_left_out() -> None:
    np.testing.assert_array_equal(neighbour_means(chain(), Moment.CLOSE, hops=0), chain().columns)


def test_a_detector_that_has_learnt_nothing_says_so() -> None:
    detector = TransactionBoosting(TransactionBoostingParams(), Timing())
    with pytest.raises(RuntimeError, match="has not been fitted"):
        detector.logits(chain(), np.arange(3))
