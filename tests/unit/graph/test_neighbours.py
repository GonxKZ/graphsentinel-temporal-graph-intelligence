"""What the neighbours of a transaction look like: the known part of a mean, and never a made-up zero."""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.labels import Labels
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.data.synthetic import synthetic_transactions
from graphsentinel.graph.neighbours import neighbour_means, neighbour_names
from tests.support.worlds import beyond

NAN = math.nan


def ints(*values: int) -> Ints:
    return np.array(values, dtype=np.int64)


def graph_of(step: Ints, columns: list[list[float]], edges: list[tuple[int, int]]) -> TransactionGraph:
    return TransactionGraph(
        time=step,
        columns=np.array(columns, dtype=np.float32),
        names=tuple(f"c{number}" for number in range(len(columns[0]))),
        spent=ints(*(spent for spent, _ in edges)),
        spender=ints(*(spender for _, spender in edges)),
        labels=Labels.from_optional([None] * len(step), step),
    )


@pytest.mark.parametrize(
    ("moment", "expected"),
    [
        # own value, neighbours, mean of the neighbours, mean of the means of the neighbours
        (Moment.ARRIVAL, [[1, 0, NAN, NAN], [3, 0, NAN, NAN], [10, 2, 2, NAN], [20, 1, 10, 2]]),
        (Moment.CLOSE, [[1, 1, 10, 8], [3, 1, 10, 8], [10, 3, 8, 10], [20, 1, 10, 8]]),
    ],
)
def test_on_arrival_only_what_it_spends_from_counts(moment: Moment, expected: list[list[float]]) -> None:
    """Transaction 2 spends from 0 and 1, and transaction 3 spends from 2."""
    chain = graph_of(ints(1, 1, 1, 1), [[1], [3], [10], [20]], [(0, 2), (1, 2), (2, 3)])
    np.testing.assert_allclose(neighbour_means(chain, moment, hops=2), expected)


def test_what_a_neighbour_does_not_know_leaves_the_mean_alone() -> None:
    graph = graph_of(ints(1, 1, 1), [[4, NAN], [NAN, NAN], [0, 0]], [(0, 2), (1, 2)])
    np.testing.assert_allclose(neighbour_means(graph, Moment.ARRIVAL, hops=1)[2], [0, 0, 2, 4, NAN])


def test_two_outputs_of_the_same_transaction_are_one_neighbour() -> None:
    graph = graph_of(ints(1, 1, 1), [[4], [10], [0]], [(0, 2), (0, 2), (1, 2)])
    np.testing.assert_allclose(neighbour_means(graph, Moment.ARRIVAL, hops=1)[2], [0, 2, 7])


def test_without_hops_the_graph_is_left_out() -> None:
    graph = synthetic_transactions(0)
    np.testing.assert_array_equal(neighbour_means(graph, Moment.CLOSE, hops=0), graph.columns)
    assert neighbour_names(graph.names, 0) == graph.names


def test_every_column_has_a_name() -> None:
    names = neighbour_names(("fee", "size"), 2)
    assert names == ("fee", "size", "neighbours", "hop1_fee", "hop1_size", "hop2_fee", "hop2_size")
    graph = synthetic_transactions(0)
    for hops in range(4):
        found = neighbour_means(graph, Moment.ARRIVAL, hops)
        assert found.shape == (len(graph), len(neighbour_names(graph.names, hops)))


@st.composite
def tiny_graphs(draw: st.DrawFn) -> TransactionGraph:
    """Two steps with up to 7 transactions each, nulls, repeated edges and transactions without any."""
    first, second = draw(st.integers(1, 7)), draw(st.integers(0, 7))
    value = st.one_of(st.just(NAN), st.integers(-9, 9).map(float))
    columns = draw(
        st.lists(st.lists(value, min_size=2, max_size=2), min_size=first + second, max_size=first + second)
    )
    inside = st.one_of(
        *(
            st.tuples(st.integers(start, end - 1), st.integers(start, end - 1))
            for start, end in ((0, first), (first, first + second))
            if end > start
        )
    )
    edges = draw(st.lists(inside.filter(lambda edge: edge[0] != edge[1]), max_size=15)) if first > 1 else []
    return graph_of(np.repeat(ints(1, 2), [first, second]), columns, edges)


@given(tiny_graphs(), st.sampled_from(Moment), st.integers(1, 3))
def test_a_small_graph_gives_what_can_be_worked_out_by_hand(
    graph: TransactionGraph, moment: Moment, hops: int
) -> None:
    near = [set[int]() for _ in graph.time]
    for edge in range(len(graph.spent)):
        spent, spender = int(graph.spent[edge]), int(graph.spender[edge])
        near[spender].add(spent)
        if moment is Moment.CLOSE:
            near[spent].add(spender)
    rows = [[*row, float(len(others))] for row, others in zip(graph.columns.tolist(), near, strict=True)]
    last: list[list[float]] = graph.columns.tolist()
    for _ in range(hops):
        last = [[known_mean([last[one][column] for one in others]) for column in (0, 1)] for others in near]
        rows = [[*row, *means] for row, means in zip(rows, last, strict=True)]
    np.testing.assert_allclose(neighbour_means(graph, moment, hops), rows, rtol=1e-6, atol=1e-6)


def known_mean(values: list[float]) -> float:
    known = [value for value in values if not math.isnan(value)]
    return sum(known) / len(known) if known else NAN


@pytest.mark.parametrize("moment", Moment)
def test_the_later_steps_change_nothing(moment: Moment) -> None:
    graph = synthetic_transactions(1)
    whole, prefix = (neighbour_means(seen, moment, hops=2) for seen in (graph, graph.before(6)))
    np.testing.assert_array_equal(whole[: len(prefix)], prefix)


@pytest.mark.parametrize("moment", Moment)
def test_what_a_decision_may_not_see_does_not_move_its_means(moment: Moment) -> None:
    graph, timing = synthetic_transactions(2), Timing(moment=moment)
    rows = neighbour_means(graph, moment, hops=2)
    for target in some_targets_with_neighbours(graph):
        other = beyond(graph, timing, target)
        assert isinstance(other, TransactionGraph)
        np.testing.assert_array_equal(neighbour_means(other, moment, hops=2)[target], rows[target])


def some_targets_with_neighbours(graph: TransactionGraph) -> list[int]:
    spenders = np.unique(graph.spender)
    return spenders[np.random.default_rng(0).choice(len(spenders), 40, replace=False)].tolist()
