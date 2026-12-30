"""The past that is read from the file is the one of the reference, for any order of arrival."""

import sqlite3
from collections.abc import Iterator, Sequence
from typing import NamedTuple

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from graphsentinel.contracts.events import UNKNOWN, Currency, EventLog, Vocabulary
from graphsentinel.contracts.history import Activity, Direction, HistoryView, PastEvent
from graphsentinel.contracts.labels import Labels
from graphsentinel.graph.memory import AccountIndex
from graphsentinel.store.history import SqliteHistory
from graphsentinel.store.schema import Store

ACCOUNTS = 4
VOCABULARY = Vocabulary(
    currencies=(
        Currency(name="Euro", minor_units=100, usd_cents=1.1),
        Currency(name="Yen", minor_units=1, usd_cents=0.6),
    ),
    payment_formats=("Wire", "Cash"),
)
CURRENCIES, FORMATS = ("Euro", "Yen", "Shell"), ("Wire", "Cash", "Barter")  # the last ones are not known
WINDOWS, LIMITS = (1, 3, 100), (0, 1, 3, 100)


class Arrival(NamedTuple):
    minute: int
    payer: int
    payee: int
    usd_cents: int
    currency: str
    payment_format: str


ARRIVALS = st.lists(
    st.builds(
        Arrival,
        minute=st.integers(0, 6),  # few minutes and few accounts, so that there are ties and repeated pairs
        payer=st.integers(0, ACCOUNTS - 1),
        payee=st.integers(0, ACCOUNTS - 1),
        usd_cents=st.integers(-1, 5),
        currency=st.sampled_from(CURRENCIES),
        payment_format=st.sampled_from(FORMATS),
    ),
    max_size=25,
)
SOME = st.frozensets(st.integers(1, 25), max_size=6)


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Store]:
    store = Store.open(tmp_path_factory.mktemp("store") / "store.sqlite3", VOCABULARY.currencies)
    with store.writing() as connection:
        numbers = [(account + 1, 0, str(account)) for account in range(ACCOUNTS)]
        connection.executemany("INSERT INTO account VALUES (?, ?, ?)", numbers)
    yield store
    store.close()


def fill(connection: sqlite3.Connection, arrivals: Sequence[Arrival]) -> None:
    connection.executemany(
        """INSERT INTO tx (tx_id, event_time, minute, received_at, payer_id, payee_id, amount_paid,
             currency_paid, amount_received, currency_received, payment_format, usd_cents)
           VALUES (:tx_id, :minute * 60000000 + 59999999, :minute, 0, :payer + 1, :payee + 1, 1,
             'Euro', 1, :currency, :payment_format, :usd_cents)""",
        [{"tx_id": str(place), **one._asdict()} for place, one in enumerate(arrivals)],
    )


def reference(arrivals: Sequence[Arrival], cut: int, graph_seq: int, hidden: frozenset[int]) -> HistoryView:
    """Build the view over arrays of what had arrived. It names the events by their place there."""
    order = canonical(arrivals, graph_seq)
    seen = [arrivals[seq - 1] for seq in order]
    columns = {
        "time": [one.minute for one in seen],
        "payer": [one.payer for one in seen],
        "payee": [one.payee for one in seen],
        "usd_cents": [one.usd_cents for one in seen],
        "currency_paid": [1 for _ in seen],
        "currency_received": [VOCABULARY.currency(one.currency) for one in seen],
        "payment_format": [VOCABULARY.payment_format(one.payment_format) for one in seen],
    }
    arrays = {name: np.array(values, dtype=np.int64) for name, values in columns.items()}
    labels = Labels.from_optional([None] * len(seen), arrays["time"])
    log = EventLog(**arrays, labels=labels, accounts=ACCOUNTS, vocabulary=VOCABULARY)
    places = frozenset(place for place, seq in enumerate(order) if seq in hidden)
    return AccountIndex.build(log).view(cut, places)


def canonical(arrivals: Sequence[Arrival], graph_seq: int) -> list[int]:
    """Order what had arrived by minute and, inside a minute, by arrival."""
    seqs = range(1, min(graph_seq, len(arrivals)) + 1)
    return sorted(seqs, key=lambda seq: (arrivals[seq - 1].minute, seq))


def answers(view: HistoryView, order: Sequence[int] | None = None) -> list[object]:
    """Ask everything that the port can be asked. With `order`, translate places into arrival numbers."""
    first = 0 if order is None else 1  # the file counts its accounts from 1

    def told(past: PastEvent | None) -> object:
        if past is None or order is None:
            return past
        return PastEvent(
            event=order[past.event],
            minute=past.minute,
            counterparty=past.counterparty + 1,
            direction=past.direction,
            usd_cents=past.usd_cents,
            currency_received=past.currency_received,
            payment_format=past.payment_format,
        )

    accounts = [account + 1 - first for account in range(ACCOUNTS)]
    return [
        view.cut,
        [[told(past) for past in view.recent(one, limit)] for one in accounts for limit in LIMITS],
        [told(view.last(one, way)) for one in accounts for way in Direction],
        [view.activity(one, way, size) for one in accounts for way in Direction for size in WINDOWS],
        [view.pair_events(one, two, size) for one in accounts for two in accounts for size in WINDOWS],
    ]


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    arrivals=ARRIVALS,
    cut=st.integers(0, 8),
    graph_seq=st.integers(0, 26),
    hidden=SOME,
    removed=SOME,
)
def test_it_answers_as_the_reference(
    store: Store,
    arrivals: list[Arrival],
    cut: int,
    graph_seq: int,
    hidden: frozenset[int],
    removed: frozenset[int],
) -> None:
    order = canonical(arrivals, graph_seq)
    with store.writing() as connection:
        fill(connection, arrivals)
        view = SqliteHistory(connection, VOCABULARY, cut, graph_seq, hidden)
        assert answers(view) == answers(reference(arrivals, cut, graph_seq, hidden), order)
        less = reference(arrivals, cut, graph_seq, hidden | removed)
        assert answers(view.without(removed)) == answers(less, order)
        connection.rollback()  # the next example starts from an empty history


def test_what_the_model_does_not_know_has_the_code_of_the_unknown(store: Store) -> None:
    with store.writing() as connection:
        fill(connection, [Arrival(1, 0, 1, 7, "Shell", "Barter")])
        (past,) = SqliteHistory(connection, VOCABULARY, 2, 1).recent(1, 5)
        connection.rollback()
    assert (past.currency_received, past.payment_format) == (UNKNOWN, UNKNOWN)


@pytest.mark.parametrize(("large", "events"), [(10**15, 1000), (2**62, 10)])  # the last ones need 66 bits
def test_large_amounts_are_added_without_losing_a_cent(large: int, events: int, store: Store) -> None:
    amounts = [large + one for one in range(events)]
    with store.writing() as connection:
        fill(connection, [Arrival(1, 0, 1, amount, "Euro", "Wire") for amount in (*amounts, -1)])
        found = SqliteHistory(connection, VOCABULARY, 2, events + 1).activity(1, Direction.SENT, 5)
        connection.rollback()
    assert found == Activity(events=events + 1, usd_cents=sum(amounts), counterparties=1)


def test_no_question_goes_to_the_table(store: Store) -> None:
    """The indexes hold every column that is read. With millions of operations the table is much slower."""
    asked: list[str] = []
    with store.reading() as connection:
        connection.set_trace_callback(asked.append)
        answers(SqliteHistory(connection, VOCABULARY, 5, 1, frozenset({3})))
        connection.set_trace_callback(None)
        plans = {
            query: [step["detail"] for step in connection.execute(f"EXPLAIN QUERY PLAN {query}")]
            for query in asked
        }
    searches = [step for plan in plans.values() for step in plan if " tx " in f"{step} "]
    assert len(plans) > 50
    assert searches
    assert all("USING COVERING INDEX tx_by_pay" in step for step in searches)
