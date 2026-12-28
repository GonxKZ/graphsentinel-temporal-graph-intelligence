"""The two worlds: operations between accounts, and steps of transactions that spend from others."""

from dataclasses import fields, replace

import numpy as np
import pytest

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.datasets import World
from graphsentinel.contracts.events import UNKNOWN, Currency, EventLog, Operation, Vocabulary
from graphsentinel.contracts.labels import Labels
from graphsentinel.contracts.transactions import TransactionGraph

VOCABULARY = Vocabulary(
    currencies=(
        Currency(name="Euro", minor_units=100, usd_cents=1.17),
        Currency(name="Shell", minor_units=1, usd_cents=None),
    ),
    payment_formats=("Cheque", "Wire"),
)


def ints(*values: int) -> Ints:
    return np.array(values, dtype=np.int64)


def event_log() -> EventLog:
    return EventLog(
        time=ints(5, 5, 7, 9),
        payer=ints(0, 1, 2, 0),
        payee=ints(1, 1, 0, 2),
        usd_cents=ints(100, 200, -1, 400),
        currency_paid=ints(1, 1, 2, 1),
        currency_received=ints(1, 1, 2, 1),
        payment_format=ints(1, 2, 1, 0),
        labels=Labels.from_optional([False, None, True, False], ints(5, 5, 7, 9)),
        accounts=3,
        vocabulary=VOCABULARY,
    )


def transaction_graph() -> TransactionGraph:
    return TransactionGraph(
        time=ints(1, 1, 2, 2),
        columns=np.arange(8, dtype=np.float32).reshape(4, 2),
        names=("a", "b"),
        spent=ints(0, 2),
        spender=ints(1, 3),
        labels=Labels.from_optional([False, True, None, True], ints(1, 1, 2, 2)),
    )


def arrays(world: World) -> dict[str, Ints]:
    assert isinstance(world, EventLog | TransactionGraph)
    found = {field.name: getattr(world, field.name) for field in fields(world)}
    return {name: value for name, value in found.items() if isinstance(value, np.ndarray)}


@pytest.mark.parametrize(("world", "instant", "left"), [(event_log(), 7, 2), (transaction_graph(), 2, 2)])
def test_before_leaves_nothing_of_that_instant_or_later(world: World, instant: int, left: int) -> None:
    past = world.before(instant)
    assert len(past) == len(past.labels) == left
    assert (past.time < instant).all()


@pytest.mark.parametrize(("world", "instant"), [(event_log(), 7), (transaction_graph(), 2)])
def test_what_was_cut_cannot_be_reached_from_what_is_left(world: World, instant: int) -> None:
    whole, past = arrays(world), arrays(world.before(instant))
    assert whole.keys() == past.keys()
    assert not any(np.shares_memory(whole[name], past[name]) for name in whole)


def test_the_edges_of_later_steps_go_away_with_their_transactions() -> None:
    past = transaction_graph().before(2)
    assert (past.spent.tolist(), past.spender.tolist()) == ([0], [1])


@pytest.mark.parametrize(("world", "expected"), [(event_log(), [0, 1, 2]), (transaction_graph(), [])])
def test_between_takes_the_start_and_leaves_the_end_out(world: World, expected: list[int]) -> None:
    assert world.between(5, 9).tolist() == expected


def test_other_classes_leave_the_rest_alone() -> None:
    log = event_log()
    hidden = log.with_labels(log.labels.hide(np.ones(4, dtype=np.bool_)))
    assert not hidden.labels.known().any()
    assert hidden.time is log.time


@pytest.mark.parametrize("world", [event_log(), transaction_graph()])
def test_targets_out_of_order_are_rejected(world: EventLog | TransactionGraph) -> None:
    with pytest.raises(ValueError, match="sorted"):
        replace(world, time=world.time[::-1])


@pytest.mark.parametrize(
    ("world", "column"),
    [(event_log(), "payee"), (event_log(), "labels"), (transaction_graph(), "columns")],
)
def test_columns_of_different_lengths_are_rejected(world: EventLog | TransactionGraph, column: str) -> None:
    value = getattr(world, column)
    shorter = value.take(np.arange(3)) if isinstance(value, Labels) else value[:3]
    with pytest.raises(ValueError, match=column):
        replace(world, **{column: shorter})


def test_an_edge_never_joins_two_steps() -> None:
    with pytest.raises(ValueError, match="two different steps"):
        replace(transaction_graph(), spent=ints(0, 1))


@pytest.mark.parametrize(
    ("spent", "spender"),
    [
        (ints(0), ints(0, 1)),  # NumPy would repeat the only one
        (ints(0, -1), ints(1, 3)),  # and it would count this one from the end
        (ints(0, 2), ints(1, -1)),
    ],
)
def test_an_edge_needs_its_two_transactions(spent: Ints, spender: Ints) -> None:
    with pytest.raises(ValueError, match="two transactions"):
        replace(transaction_graph(), spent=spent, spender=spender)


@pytest.mark.parametrize("side", ["payer", "payee"])
@pytest.mark.parametrize("account", [-1, 3])
def test_every_operation_names_two_accounts_of_the_log(side: str, account: int) -> None:
    with pytest.raises(ValueError, match=side):
        replace(event_log(), **{side: ints(0, 1, account, 2)})


def test_an_operation_is_read_as_it_was_stored() -> None:
    expected = Operation(
        minute=7, payer=2, payee=0, usd_cents=-1, currency_paid=2, currency_received=2, payment_format=1
    )
    assert event_log().operation(2) == expected
    assert event_log().self_transfer.tolist() == [False, True, False, False]


def test_the_codes_of_a_vocabulary_start_at_one() -> None:
    assert [VOCABULARY.currency(name) for name in ("Euro", "Shell", "Peso")] == [1, 2, UNKNOWN]
    assert [VOCABULARY.payment_format(name) for name in ("Cheque", "Wire", "Cash")] == [1, 2, UNKNOWN]


def test_an_amount_without_a_rate_is_unknown_and_never_zero() -> None:
    assert [VOCABULARY.usd_cents(1000, name) for name in ("Euro", "Shell", "Peso")] == [1170, -1, -1]
