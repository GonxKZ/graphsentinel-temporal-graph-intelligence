"""The table used in training has to say exactly what the reference says, and nothing about the future."""

from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from graphsentinel.contracts.arrays import Columns, Ints
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.timing import Timing
from graphsentinel.graph.columns import DAY, WEEK, HistoryColumns
from graphsentinel.graph.history import history_table
from graphsentinel.graph.memory import AccountIndex
from tests.support.worlds import TIMINGS, beyond, some_targets, tangled_log
from tests.unit.graph import tiny


def by_reference(log: EventLog, targets: Ints, columns: HistoryColumns, cuts: Ints) -> Columns:
    index, pairs = AccountIndex.build(log), zip(targets.tolist(), cuts.tolist(), strict=True)
    rows = [columns.row(log.operation(event), index.view(cut, frozenset({event}))) for event, cut in pairs]
    return np.array(rows, dtype=np.float32)


@given(st.data(), tiny.tiny_logs(), tiny.TIMINGS)
def test_a_small_table_equals_the_reference(data: st.DataObject, log: EventLog, timing: Timing) -> None:
    windows = data.draw(st.lists(st.integers(1, 40), min_size=1, max_size=3, unique=True))
    targets = np.array(data.draw(st.lists(st.integers(0, len(log) - 1), min_size=1, max_size=12)))
    columns, cuts = HistoryColumns(tuple(windows)), timing.cuts(log.time[targets])
    expected = by_reference(log, targets, columns, cuts)
    np.testing.assert_array_equal(history_table(log, targets, columns, cuts), expected)


@pytest.mark.parametrize("name", TIMINGS)
@pytest.mark.parametrize("windows", [(DAY, WEEK), (60, 3 * DAY)])
@pytest.mark.parametrize("accounts", [60, 400])
def test_the_table_equals_the_reference(name: str, windows: tuple[int, ...], accounts: int) -> None:
    log, columns = tangled_log(accounts, accounts=accounts), HistoryColumns(windows)
    targets = some_targets(log, seed=0, count=300)
    assert log.self_transfer[targets].any()
    cuts = TIMINGS[name].cuts(log.time[targets])
    expected = by_reference(log, targets, columns, cuts)
    np.testing.assert_array_equal(history_table(log, targets, columns, cuts), expected)


@pytest.mark.parametrize("name", TIMINGS)
def test_a_shorter_log_gives_the_same_rows(name: str) -> None:
    log, columns = tangled_log(1), HistoryColumns()
    end = int(log.time[1800])
    cuts = TIMINGS[name].cuts(log.time)
    targets = np.flatnonzero((cuts <= end) & (log.time < end))
    whole, prefix = (history_table(seen, targets, columns, cuts[targets]) for seen in (log, log.before(end)))
    np.testing.assert_array_equal(whole, prefix)


@pytest.mark.parametrize("name", TIMINGS)
def test_nothing_from_the_cut_onwards_moves_a_row(name: str) -> None:
    log, columns, timing = tangled_log(2), HistoryColumns(), TIMINGS[name]
    for target in some_targets(log, seed=1, count=25).tolist():
        one, other = np.array([target]), beyond(log, timing, target)
        assert isinstance(other, EventLog)
        cut = timing.cuts(log.time[one])
        row = history_table(log, one, columns, cut)
        np.testing.assert_array_equal(history_table(other, one, columns, cut), row)


def test_a_daily_snapshot_knows_nothing_of_the_open_day() -> None:
    log, columns, timing = tangled_log(4), HistoryColumns(), Timing(snapshot=DAY)
    targets = some_targets(log, seed=2, count=40)
    snapshot = history_table(log, targets, columns, timing.cuts(log.time[targets]))
    for target, row in zip(targets.tolist(), snapshot, strict=True):
        kept = np.append(np.flatnonzero(log.time < log.time[target] // DAY * DAY), target)
        closed = taken(log, kept)  # what had happened when the day began, and the operation itself
        cut = timing.cuts(log.time[[target]])
        np.testing.assert_array_equal(history_table(closed, np.array([len(kept) - 1]), columns, cut)[0], row)
    arrival = history_table(log, targets, columns, log.time[targets])
    assert (arrival != snapshot).any(axis=1).mean() > 0.9  # the open day had something to hide


def taken(log: EventLog, kept: Ints) -> EventLog:
    names = ("time", "payer", "payee", "usd_cents", "currency_paid", "currency_received", "payment_format")
    return replace(log, **{name: getattr(log, name)[kept] for name in names}, labels=log.labels.take(kept))


def test_no_targets_give_an_empty_table() -> None:
    log, nothing = tangled_log(0), np.empty(0, dtype=np.int64)
    for seen in (log, log.before(0)):
        assert history_table(seen, nothing, HistoryColumns(), nothing).shape == (0, 39)
