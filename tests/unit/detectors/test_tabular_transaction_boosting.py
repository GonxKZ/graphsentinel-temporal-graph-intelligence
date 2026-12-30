"""XGBoost on each transaction and on the means of its neighbours: what is not in the common contract."""

from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from graphsentinel.contracts.arrays import Floats
from graphsentinel.contracts.detectors import TrainingWindow
from graphsentinel.contracts.labels import Labels
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.data.synthetic import synthetic_transactions
from graphsentinel.detectors._boosting import TreeSettings
from graphsentinel.detectors.transaction_boosting import TransactionBoosting, TransactionBoostingParams
from graphsentinel.errors import UserError
from tests.support.ranking import average_precision

GRAPH, WINDOW = synthetic_transactions(1), TrainingWindow(1, 9, 9)


def fitted(graph: TransactionGraph, moment: Moment = Moment.ARRIVAL, **params: object) -> TransactionBoosting:
    trees = TreeSettings(trees=20, depth=4)
    chosen = TransactionBoostingParams.model_validate({"trees": trees, **params})
    detector = TransactionBoosting(chosen, Timing(moment=moment))
    detector.fit(graph.before(9), WINDOW, seed=0)
    return detector


def scored(graph: TransactionGraph, moment: Moment = Moment.ARRIVAL, **params: object) -> Floats:
    return fitted(graph, moment, **params).logits(graph, graph.between(9, 13))


def told_by(neighbour: str) -> TransactionGraph:
    """In each step a hundred transactions spend another hundred, and one decides the class of the other."""
    step, spent = np.repeat(np.arange(1, 13), 200), np.arange(0, 2400, 2)
    value = np.random.default_rng(0).normal(size=(2400, 1)).astype(np.float32)
    teller, told = (spent, spent + 1) if neighbour == "spent" else (spent + 1, spent)
    kinds: list[bool | None] = [None] * 2400
    for one, other in zip(teller.tolist(), told.tolist(), strict=True):
        kinds[other] = bool(value[one, 0] > 0.5)
    return TransactionGraph(step, value, ("x",), spent, spent + 1, Labels.from_optional(kinds, step))


@pytest.mark.parametrize(
    ("neighbour", "moment", "hops", "seen"),
    [
        ("spent", Moment.ARRIVAL, 1, True),
        ("spent", Moment.ARRIVAL, 0, False),
        ("spender", Moment.CLOSE, 1, True),
        ("spender", Moment.ARRIVAL, 1, False),
    ],
)
def test_it_learns_from_the_neighbours_that_it_may_see(
    neighbour: str, moment: Moment, hops: int, seen: bool
) -> None:
    graph = told_by(neighbour)
    targets = graph.between(9, 13)
    known, illicit = graph.labels.select(targets)
    precision = average_precision(illicit, scored(graph, moment, hops=hops)[np.searchsorted(targets, known)])
    if seen:
        assert precision > 0.95
    else:
        assert precision < 1.5 * illicit.mean()


def test_without_hops_the_edges_and_the_moment_do_not_matter() -> None:
    nobody = replace(GRAPH, spent=GRAPH.spent[:0], spender=GRAPH.spender[:0])
    logits = scored(GRAPH, hops=0)
    np.testing.assert_array_equal(scored(nobody, hops=0), logits)
    np.testing.assert_array_equal(scored(GRAPH, Moment.CLOSE, hops=0), logits)


def test_a_column_left_out_is_not_read_in_the_neighbours_either() -> None:
    noise = np.random.default_rng(0).normal(size=len(GRAPH)).astype(np.float32)
    other = replace(GRAPH, columns=np.column_stack([noise, GRAPH.columns[:, 1:]]))
    np.testing.assert_array_equal(scored(GRAPH, without=["c0"]), scored(other, without=["c0"]))
    assert (scored(GRAPH) != scored(other)).any()


def test_a_column_that_does_not_exist_cannot_be_left_out() -> None:
    with pytest.raises(UserError, match="no column called c9"):
        fitted(GRAPH, without=["c0", "c9"])


def test_a_graph_with_other_columns_is_not_scored() -> None:
    renamed = replace(GRAPH, names=(*GRAPH.names[:-1], "fee"))
    with pytest.raises(ValueError, match="fee"):
        fitted(GRAPH).logits(renamed, np.arange(3))


def test_no_more_than_three_hops() -> None:
    with pytest.raises(ValidationError, match="hops"):
        TransactionBoostingParams(hops=4)


def test_a_detector_that_has_learnt_nothing_says_so() -> None:
    detector = TransactionBoosting(TransactionBoostingParams(), Timing())
    with pytest.raises(RuntimeError, match="has not been fitted"):
        detector.logits(GRAPH, np.arange(3))
