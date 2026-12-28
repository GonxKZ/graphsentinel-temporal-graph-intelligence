"""The reference history, against values worked out by hand: everything else is compared with it."""

import numpy as np
import pytest

from graphsentinel.contracts.events import EventLog, Vocabulary
from graphsentinel.contracts.history import Activity, Direction, HistoryView
from graphsentinel.contracts.labels import Labels
from graphsentinel.graph.empty import NoHistory
from graphsentinel.graph.memory import AccountIndex

# minute, payer, payee, cents
EVENTS = np.array(
    [
        [10, 0, 1, 100],
        [10, 1, 0, 200],  # the same minute as the first one
        [20, 0, 0, 300],  # from an account to itself
        [20, 0, 1, -1],  # in a currency without a rate
        [30, 2, 0, 500],
        [40, 0, 2, 600],
    ]
)


def view(cut: int) -> HistoryView:
    minute, payer, payee, cents = EVENTS.T
    code = np.ones(len(EVENTS), dtype=np.int64)
    labels = Labels.from_optional([None] * len(EVENTS), minute)
    words = Vocabulary(currencies=(), payment_formats=())
    log = EventLog(minute, payer, payee, cents, code, code * 2, code * 3, labels, 3, words)
    return AccountIndex.build(log).view(cut)


def test_only_earlier_minutes_are_visible() -> None:
    assert [past.event for past in view(30).recent(0, 10)] == [3, 1, 0]
    assert [past.event for past in view(31).recent(0, 10)] == [4, 3, 1, 0]


def test_ties_go_backwards_by_position_and_the_limit_keeps_the_latest() -> None:
    assert [past.event for past in view(30).recent(0, 2)] == [3, 1]


def test_an_event_is_seen_from_the_account() -> None:
    sent, received = view(11).recent(0, 2)[::-1]
    assert (sent.counterparty, sent.direction, sent.minute, sent.usd_cents) == (1, Direction.SENT, 10, 100)
    assert (received.counterparty, received.direction, received.usd_cents) == (1, Direction.RECEIVED, 200)
    assert (sent.currency_received, sent.payment_format) == (2, 3)


def test_a_transfer_to_itself_is_history_and_never_a_neighbour() -> None:
    assert 2 not in {past.event for past in view(41).recent(0, 10)}
    last = view(30).last(0, Direction.RECEIVED)
    assert last is not None
    assert (last.event, last.counterparty) == (2, 0)


@pytest.mark.parametrize(
    ("direction", "minutes", "expected"),
    [
        (Direction.SENT, 20, Activity(events=3, usd_cents=400, counterparties=2)),
        (Direction.SENT, 10, Activity(events=2, usd_cents=300, counterparties=2)),
        (Direction.RECEIVED, 20, Activity(events=2, usd_cents=500, counterparties=2)),
        (Direction.RECEIVED, 5, Activity(events=0, usd_cents=0, counterparties=0)),
    ],
)
def test_a_window_starts_inside_and_ends_before_the_cut(
    direction: Direction, minutes: int, expected: Activity
) -> None:
    assert view(30).activity(0, direction, minutes) == expected


def test_a_pair_has_a_direction() -> None:
    assert [view(30).pair_events(0, 1, minutes) for minutes in (20, 10)] == [2, 1]
    assert view(30).pair_events(1, 0, 20) == 1


def test_removed_events_never_happened() -> None:
    less = view(30).without(frozenset({3}))
    last = less.last(0, Direction.SENT)
    assert last is not None
    assert last.event == 2
    assert less.pair_events(0, 1, 20) == 1
    assert [past.event for past in less.without(frozenset({1})).recent(0, 10)] == [0]


def test_an_account_without_a_past_is_like_no_history() -> None:
    empty, unused = NoHistory(10), view(10)
    for direction in Direction:
        assert empty.last(0, direction) is unused.last(0, direction) is None
        assert empty.activity(0, direction, 60) == unused.activity(0, direction, 60) == Activity(0, 0, 0)
    assert list(empty.recent(0, 5)) == list(unused.recent(0, 5)) == []
    assert empty.pair_events(0, 1, 60) == unused.pair_events(0, 1, 60) == 0
    assert empty.without(frozenset({1})).cut == empty.cut == 10
