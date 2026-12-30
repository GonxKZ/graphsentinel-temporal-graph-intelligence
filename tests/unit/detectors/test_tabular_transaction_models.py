"""The regression and the two forests on transactions: which columns they read, and that they learn."""

from dataclasses import replace

import numpy as np
import pytest

from graphsentinel.components import DETECTORS
from graphsentinel.contracts.arrays import Floats
from graphsentinel.contracts.detectors import TrainingWindow
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.data.synthetic import synthetic_transactions
from graphsentinel.errors import UserError
from tests.support.ranking import average_precision

GRAPH, WINDOW = synthetic_transactions(1), TrainingWindow(1, 9, 9)
TARGETS = GRAPH.between(9, 13)
SUPERVISED = ["transaction_linear", "transaction_forest"]


def scored(name: str, graph: TransactionGraph, timing: Timing | None = None, **params: object) -> Floats:
    spec = DETECTORS.load(name)
    detector = spec.build(spec.params.model_validate(params), timing or Timing())
    detector.fit(graph.before(9), WINDOW, seed=0)
    return detector.logits(graph, TARGETS)


@pytest.mark.parametrize("name", SUPERVISED)
def test_it_puts_the_illicit_ones_first(name: str) -> None:
    known, illicit = GRAPH.labels.select(TARGETS)
    precision = average_precision(illicit, scored(name, GRAPH)[np.searchsorted(TARGETS, known)])
    assert precision > 2 * illicit.mean()


@pytest.mark.parametrize("name", [*SUPERVISED, "transaction_isolation"])
def test_it_reads_the_transaction_and_not_its_neighbours(name: str) -> None:
    nobody = replace(GRAPH, spent=GRAPH.spent[:0], spender=GRAPH.spender[:0])
    logits = scored(name, GRAPH)
    np.testing.assert_array_equal(scored(name, nobody), logits)
    np.testing.assert_array_equal(scored(name, GRAPH, Timing(moment=Moment.CLOSE)), logits)


@pytest.mark.parametrize("name", [*SUPERVISED, "transaction_isolation"])
def test_a_column_left_out_is_not_read(name: str) -> None:
    other = replace(GRAPH, columns=GRAPH.columns + (np.arange(8) == 0).astype(np.float32) * 5)
    other.columns[::2, 0] = 0
    np.testing.assert_array_equal(scored(name, GRAPH, without=["c0"]), scored(name, other, without=["c0"]))
    assert (scored(name, GRAPH) != scored(name, other)).any()


@pytest.mark.parametrize("name", [*SUPERVISED, "transaction_isolation", "transaction_boosting"])
@pytest.mark.parametrize("timing", [Timing(moment=Moment.CLOSE, delay=5), Timing(snapshot=3)])
def test_a_delay_or_a_snapshot_is_refused(name: str, timing: Timing) -> None:
    """Both would do nothing here, and an experiment would tell that they do not matter."""
    spec = DETECTORS.load(name)
    with pytest.raises(UserError, match="delay or a snapshot"):
        spec.build(spec.quick, timing)


def test_the_isolation_forest_reads_no_class() -> None:
    unknown = GRAPH.with_labels(GRAPH.labels.hide(np.ones(len(GRAPH), dtype=np.bool_)))
    np.testing.assert_array_equal(
        scored("transaction_isolation", unknown), scored("transaction_isolation", GRAPH)
    )
