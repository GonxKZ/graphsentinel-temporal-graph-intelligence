"""What each stretch of time looks like, against values worked out by hand and against slow code."""

from collections.abc import Sequence
from dataclasses import asdict

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.events import EventLog, Vocabulary
from graphsentinel.contracts.labels import Labels
from graphsentinel.contracts.timing import Period
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.data.synthetic import DAY, START, synthetic_events, synthetic_transactions
from graphsentinel.graph.shape import Shape, homophily, shapes
from tests.unit.graph import tiny


def ints(*values: int) -> Ints:
    return np.array(values, dtype=np.int64)


def log_of(events: Sequence[tuple[int, int, int, bool | None]]) -> EventLog:
    """Each event is its minute, who pays, who is paid and its class."""
    minute, payer, payee = np.array([event[:3] for event in events], dtype=np.int64).T
    ones = np.ones(len(events), dtype=np.int64)
    labels = Labels.from_optional([event[3] for event in events], minute)
    words = Vocabulary(currencies=(), payment_formats=())
    return EventLog(minute, payer, payee, ones, ones, ones, ones, labels, 10, words)


def graph_of(
    step: list[int], edges: list[tuple[int, int]], illicit: list[bool | None] | None = None
) -> TransactionGraph:
    """Each edge goes from the transaction that is spent to the one that spends it."""
    return TransactionGraph(
        time=ints(*step),
        columns=np.zeros((len(step), 1), dtype=np.float32),
        names=("x",),
        spent=ints(*(spent for spent, _ in edges)),
        spender=ints(*(spender for _, spender in edges)),
        labels=Labels.from_optional(illicit or [None] * len(step), ints(*step)),
    )


def assert_same(found: Shape, expected: Shape) -> None:
    assert asdict(found) == pytest.approx(asdict(expected))


FIRST_DAY = [
    (10, 0, 1, True),  # 0 pays 1, who pays 2 later, and 2 pays 0 back
    (20, 1, 2, True),
    (30, 2, 0, False),
    (30, 0, 3, None),  # in the same minute as the last one, so it does not follow it
    (40, 4, 4, False),  # an account that only moves money to itself
]
SECOND_DAY = [
    (DAY + 5, 1, 0, False),  # both ways between 0 and 1
    (DAY + 5, 0, 1, False),  # the same pair as the day before
    (DAY + 9, 5, 6, True),
    (DAY + 9, 7, 8, True),
]


def test_two_days_of_operations_worked_out_by_hand() -> None:
    first, second = shapes(log_of(FIRST_DAY + SECOND_DAY), (), DAY)
    assert_same(
        first,
        Shape(
            start=0,
            nodes=5,
            edges=4,
            density=4 / 20,
            degree_median=2,
            degree_p90=2.6,
            degree_p99=2.96,
            degree_max=3,
            new_nodes=1,
            repeated_pairs=0,
            reciprocity=0,
            largest_component=4 / 5,
            longest_chain=3,
            illicit=2,
            illicit_groups=1,
            largest_illicit_group=2,
            # Accounts 0 and 2 have one of each class, and account 1 two illicit ones: 2 ends out of 6 agree.
            homophily=(1 / 3 - 5 / 9) / (4 / 9),
            degree_shift=None,
        ),
    )
    assert_same(
        second,
        Shape(
            start=DAY,
            nodes=6,
            edges=4,
            density=4 / 30,
            degree_median=1,
            degree_p90=2,
            degree_p99=2,
            degree_max=2,
            new_nodes=4 / 6,
            repeated_pairs=1 / 4,
            reciprocity=1 / 2,
            largest_component=2 / 6,
            longest_chain=1,
            illicit=2,
            illicit_groups=2,
            largest_illicit_group=1,
            homophily=None,
            degree_shift=None,
        ),
    )


def test_two_steps_of_transactions_worked_out_by_hand() -> None:
    """The longest chain is 5, 1, 2, 0: their order in the data does not say who spends from whom."""
    edges = [(5, 1), (1, 2), (2, 0), (5, 0), (3, 4)]
    graph = graph_of([1] * 7 + [3], edges, [True, True, False, True, True, None, True, None])
    first, last = shapes(graph, (), 1)
    assert_same(
        first,
        Shape(
            start=1,
            nodes=7,
            edges=5,
            density=5 / 42,
            degree_median=2,
            degree_p90=2,
            degree_p99=2,
            degree_max=2,
            new_nodes=None,
            repeated_pairs=0,
            reciprocity=0,
            largest_component=4 / 7,
            longest_chain=3,
            illicit=5,
            illicit_groups=4,
            largest_illicit_group=2,
            homophily=(1 / 3 - 5 / 9) / (4 / 9),
            degree_shift=None,
        ),
    )
    assert_same(
        last,
        Shape(
            start=3,
            nodes=1,
            edges=0,
            density=None,
            degree_median=0,
            degree_p90=0,
            degree_p99=0,
            degree_max=0,
            new_nodes=None,
            repeated_pairs=None,
            reciprocity=None,
            largest_component=1,
            longest_chain=0,
            illicit=0,
            illicit_groups=0,
            largest_illicit_group=0,
            homophily=None,
            degree_shift=None,
        ),
    )


def test_transactions_that_go_round_in_circles_have_no_longest_chain() -> None:
    (shape,) = shapes(graph_of([1] * 4, [(0, 1), (1, 2), (2, 1), (2, 3)]), (), 1)
    assert shape.longest_chain is None
    assert shape.reciprocity == 2 / 4


def test_spending_two_outputs_of_the_same_transaction_repeats_a_pair() -> None:
    (shape,) = shapes(graph_of([1] * 3, [(0, 1), (0, 1), (1, 2)]), (), 1)
    assert (shape.edges, shape.repeated_pairs, shape.density) == (3, 1 / 3, 2 / 6)


def test_homophily_leaves_out_what_chance_would_give() -> None:
    assert homophily(same=1, illicit=0.5) == 1
    assert homophily(same=0, illicit=0.5) == -1
    assert homophily(same=0.5, illicit=0.5) == 0
    # Nine pairs out of ten agree, and still fewer than by chance: almost everybody is of one class.
    assert homophily(same=0.9, illicit=0.05) == pytest.approx((0.9 - 0.905) / 0.095)
    assert homophily(same=1, illicit=0) is None  # with a single class there is nothing to compare


def test_a_day_without_pairs_says_so_instead_of_giving_zeros() -> None:
    (shape,) = shapes(log_of([(5, 3, 3, None)]), (), DAY)
    assert (shape.nodes, shape.edges, shape.longest_chain, shape.degree_max) == (1, 0, 0, 0)
    assert (shape.density, shape.repeated_pairs, shape.reciprocity, shape.homophily) == (None,) * 4


def test_nothing_gives_nothing() -> None:
    assert shapes(synthetic_events(1).log.before(0), (), DAY) == []
    assert shapes(synthetic_transactions(1).before(0), (), 1) == []


def longest_by_hand(events: list[tuple[int, int, int]], after: int = -1, account: int | None = None) -> int:
    """Try every chain in which each operation spends, some minutes later, what the one before paid."""
    follow = [event for event in events if event[0] > after and account in (None, event[1])]
    return max((1 + longest_by_hand(events, minute, payee) for minute, _, payee in follow), default=0)


def groups_by_hand(joined: list[tuple[int, int]]) -> list[set[int]]:
    groups: list[set[int]] = []
    for pair in joined:
        touched = [group for group in groups if group & set(pair)]
        groups = [group for group in groups if group not in touched] + [set(pair).union(*touched)]
    return groups


def agreement_by_hand(paid: list[tuple[int, int]], guilty: list[bool]) -> tuple[float, float] | None:
    """For each operation and each of its accounts: how many others of that account are of its class."""
    agree, ends = list[float](), list[bool]()
    for account in {account for pair in paid for account in pair}:
        own = [kind for pair, kind in zip(paid, guilty, strict=True) if account in pair]
        for place, kind in enumerate(own):
            others = own[:place] + own[place + 1 :]
            if others:
                agree.append(others.count(kind) / len(others))
                ends.append(kind)
    return (sum(agree) / len(agree), sum(ends) / len(ends)) if agree else None


@given(tiny.tiny_logs(largest=12), st.lists(st.booleans(), min_size=12, max_size=12))
def test_a_small_log_gives_what_slow_code_gives(log: EventLog, guilty: list[bool]) -> None:
    log = log.with_labels(Labels.from_optional(guilty[: len(log)], log.time))
    joined_before, seen_before = set[tuple[int, int]](), set[int]()
    found = shapes(log, (), 10)
    assert [shape.start for shape in found] == np.unique(log.time // 10 * 10).tolist()
    for shape in found:
        here = np.flatnonzero(log.time // 10 * 10 == shape.start).tolist()
        paid = [(int(log.payer[one]), int(log.payee[one])) for one in here]
        kinds = [guilty[one] for one in here]
        edges = [(int(log.time[one]), a, b) for one, (a, b) in zip(here, paid, strict=True) if a != b]
        nodes, pairs = {account for pair in paid for account in pair}, {(a, b) for _, a, b in edges}

        assert (shape.nodes, shape.edges) == (len(nodes), len(edges))
        assert shape.new_nodes == len(nodes - seen_before) / len(nodes)
        assert shape.degree_max == max(sum(node in edge[1:] for edge in edges) for node in nodes)
        assert shape.longest_chain == longest_by_hand(edges)
        assert shape.largest_component == max(map(len, groups_by_hand(paid))) / len(nodes)
        if len(nodes) > 1:
            assert shape.density == len(pairs) / (len(nodes) * (len(nodes) - 1))
        if edges:
            assert shape.reciprocity == sum((b, a) in pairs for a, b in pairs) / len(pairs)
            repeated = len(edges) - len(pairs - joined_before)
            assert shape.repeated_pairs == repeated / len(edges)

        bad = [pair for pair, kind in zip(paid, kinds, strict=True) if kind]
        sizes = [sum(payer in group for payer, _ in bad) for group in groups_by_hand(bad)]
        found_groups = (shape.illicit, shape.illicit_groups, shape.largest_illicit_group)
        assert found_groups == (len(bad), len(sizes), max(sizes, default=0))
        agreement = agreement_by_hand(paid, kinds)
        expected = homophily(*agreement) if agreement else None
        assert shape.homophily == (None if expected is None else pytest.approx(expected))
        joined_before |= pairs
        seen_before |= nodes


def largest_gap(one: Ints, other: Ints) -> float:
    """The distance of Kolmogorov and Smirnov, one value after another."""
    return max(abs(float((one <= value).mean() - (other <= value).mean())) for value in np.append(one, other))


def test_the_shift_compares_with_the_days_that_the_window_learns_from() -> None:
    log, days = synthetic_events(1).log, [START + day * DAY for day in range(10)]

    def degrees(day: int) -> Ints:
        here = log.time // DAY * DAY == day
        accounts = np.unique(np.concatenate([log.payer[here], log.payee[here]]))
        edges = here & ~log.self_transfer
        ends = np.concatenate([log.payer[edges], log.payee[edges]])
        return np.bincount(ends, minlength=log.accounts)[accounts]

    windows = tuple(
        Period(train_start=days[1], train_end=days[end], score_start=days[end], score_end=days[end + 2])
        for end in (4, 6)
    )
    found = {shape.start: shape.degree_shift for shape in shapes(log, windows, DAY)}
    expected = dict[int, float | None].fromkeys(days)
    for end in (4, 6):
        learnt = np.concatenate([degrees(day) for day in days[1:end]])
        for day in days[end : end + 2]:
            expected[day] = pytest.approx(largest_gap(degrees(day), learnt))
    assert found == expected


@pytest.mark.parametrize("world", [synthetic_events(2).log, synthetic_transactions(2)], ids=["log", "steps"])
def test_a_stretch_does_not_change_with_what_comes_later(world: EventLog | TransactionGraph) -> None:
    width, end = (DAY, START + 5 * DAY) if isinstance(world, EventLog) else (1, 6)
    whole, part = shapes(world, (), width), shapes(world.before(end), (), width)
    assert len(part) == 5
    assert whole[:5] == part


def test_an_unknown_class_is_not_taken_for_licit() -> None:
    """Two of the three operations of an account are illicit. Of the third one the class may be missing."""
    for kind, says in ((None, False), (False, True)):
        (shape,) = shapes(log_of([(1, 0, 1, True), (2, 0, 2, True), (3, 0, 3, kind)]), (), DAY)
        assert (shape.homophily is not None) is says
