"""The past corrected in memory, against a history where things really happened that way."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from graphsentinel.contracts.events import EventLog, Vocabulary
from graphsentinel.contracts.history import Activity, Direction, HistoryView, PastEvent
from graphsentinel.contracts.labels import Labels
from graphsentinel.explain.past import EditedPast
from graphsentinel.graph.columns import HistoryColumns
from graphsentinel.graph.memory import AccountIndex
from tests.support.worlds import tangled_log

ACCOUNTS, CUT = 4, 12
type Row = tuple[int, int, int, int]  # minute, payer, payee, cents

ACCOUNT = st.integers(0, ACCOUNTS - 1)
CENTS = st.sampled_from([-1, 0, 7, 500])
ROWS = st.lists(st.tuples(st.integers(0, CUT + 1), ACCOUNT, ACCOUNT, CENTS), min_size=1, max_size=20)


def history(rows: Mapping[int, Row]) -> tuple[HistoryView, list[int]]:
    """Store these events, and return the number that each one had."""
    order = sorted(rows, key=lambda event: (rows[event][0], event))
    minute, payer, payee, cents = np.array([rows[event] for event in order], dtype=np.int64).reshape(-1, 4).T
    code = np.ones(len(order), dtype=np.int64)
    labels = Labels.from_optional([None] * len(order), minute)
    words = Vocabulary(currencies=(), payment_formats=())
    log = EventLog(minute, payer, payee, cents, code, code, code, labels, ACCOUNTS, words)
    return AccountIndex.build(log).view(CUT), order


def answers(view: HistoryView, numbers: Sequence[int]) -> dict[tuple[object, ...], object]:
    """Return everything that can be asked, with each event under its own number."""

    def told(past: PastEvent) -> PastEvent:
        return replace(past, event=numbers[past.event])

    found = dict[tuple[object, ...], object]()
    for account in range(ACCOUNTS):
        for limit in (0, 2, 50):
            found["recent", account, limit] = [told(past) for past in view.recent(account, limit)]
        for direction in Direction:
            last = view.last(account, direction)
            found["last", account, direction] = None if last is None else told(last)
            for minutes in (4, 50):
                found["activity", account, direction, minutes] = view.activity(account, direction, minutes)
        for other, minutes in product(range(ACCOUNTS), (4, 50)):
            found["pair", account, other, minutes] = view.pair_events(account, other, minutes)
    return found


@settings(deadline=None)  # each example asks both histories a hundred questions
@given(ROWS, st.integers(1, 4), st.data())
def test_it_answers_like_a_history_where_that_really_happened(
    drawn: list[Row], limit: int, data: st.DataObject
) -> None:
    rows = dict(enumerate(sorted(drawn, key=lambda row: row[0])))
    stored, numbers = history(rows)
    edited = EditedPast.around(stored, {0, 1}, limit)
    known = [past.event for past in edited.events]
    moved = {
        event: (data.draw(st.integers(0, CUT - 1)), data.draw(CENTS))
        for event in data.draw(st.sets(st.sampled_from(known)) if known else st.just(set[int]()))
    }
    gone = data.draw(st.frozensets(st.sampled_from(sorted(rows))))

    def change(past: PastEvent) -> PastEvent:
        minute, cents = moved.get(past.event, (past.minute, past.usd_cents))
        return replace(past, minute=minute, usd_cents=cents)

    really = dict[int, Row]()
    for event in rows.keys() - gone:
        minute, payer, payee, cents = rows[event]
        minute, cents = moved.get(event, (minute, cents))
        really[event] = (minute, payer, payee, cents)
    other, names = history(really)
    assert answers(edited.retold(change).without(gone), numbers) == answers(other, names)


def test_it_knows_the_latest_events_of_each_account_once_and_in_order() -> None:
    log = tangled_log(0)
    event = int(np.flatnonzero((log.payer == log.payer[-1]) & ~log.self_transfer)[-1])
    operation, view = log.operation(event), AccountIndex.build(log).view(int(log.time[event]))
    accounts = (operation.payer, operation.payee)
    latest = [{past.event for past in view.recent(account, 20)} for account in accounts]
    assert latest[0] & latest[1]  # they had already traded
    known = EditedPast.around(view, accounts, 20).events
    assert [past.event for past in known] == sorted(latest[0] | latest[1])
    assert [past.minute for past in known] == log.time[[past.event for past in known]].tolist()


@dataclass(frozen=True, slots=True)
class Noted:
    """A history that writes down what it is asked."""

    view: HistoryView
    asked: list[tuple[object, ...]]
    gone: frozenset[int] = frozenset()

    @property
    def cut(self) -> int:
        return self.view.cut

    def recent(self, account: int, limit: int) -> Sequence[PastEvent]:
        self.asked.append(("recent", self.gone, account, limit))
        return self.view.recent(account, limit)

    def last(self, account: int, direction: Direction) -> PastEvent | None:
        self.asked.append(("last", self.gone, account, direction))
        return self.view.last(account, direction)

    def activity(self, account: int, direction: Direction, minutes: int) -> Activity:
        self.asked.append(("activity", self.gone, account, direction, minutes))
        return self.view.activity(account, direction, minutes)

    def pair_events(self, payer: int, payee: int, minutes: int) -> int:
        self.asked.append(("pair", self.gone, payer, payee, minutes))
        return self.view.pair_events(payer, payee, minutes)

    def without(self, events: frozenset[int]) -> "Noted":
        return Noted(self.view.without(events), self.asked, self.gone | events)


def test_the_stored_history_is_never_asked_the_same_thing_twice() -> None:
    log, columns, draw = tangled_log(0), HistoryColumns(), np.random.default_rng(0)
    operation = log.operation(len(log) - 1)
    stored = Noted(AccountIndex.build(log).view(int(log.time[-1])), [])
    past = EditedPast.around(stored, (operation.payer, operation.payee), 20)
    known = np.array([one.event for one in past.events])
    for _ in range(200):
        gone = frozenset(known[draw.random(len(known)) < 0.3].tolist())
        assert columns.row(operation, past.without(gone)) == columns.row(operation, stored.view.without(gone))
    assert len(stored.asked) == len(set(stored.asked))
