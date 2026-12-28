"""The table used in training has to say exactly what the reference says, and nothing about the future."""

import numpy as np
import pytest

from graphsentinel.contracts.events import EventLog
from graphsentinel.graph.columns import DAY, WEEK, HistoryColumns
from graphsentinel.graph.history import history_table
from graphsentinel.graph.memory import AccountIndex
from tests.support.worlds import TIMINGS, beyond, some_targets, tangled_log


@pytest.mark.parametrize("name", TIMINGS)
@pytest.mark.parametrize("windows", [(DAY, WEEK), (60, 3 * DAY)])
@pytest.mark.parametrize("accounts", [60, 400])
def test_the_table_equals_the_reference(name: str, windows: tuple[int, ...], accounts: int) -> None:
    log, columns = tangled_log(accounts, accounts=accounts), HistoryColumns(windows)
    targets, index = some_targets(log, seed=0, count=300), AccountIndex.build(log)
    assert log.self_transfer[targets].any()
    cuts = TIMINGS[name].cuts(log.time[targets])
    pairs = zip(targets.tolist(), cuts.tolist(), strict=True)
    rows = [columns.row(log.operation(event), index.view(cut, frozenset({event}))) for event, cut in pairs]
    table = history_table(log, targets, columns, cuts)
    np.testing.assert_array_equal(table, np.array(rows, dtype=np.float32))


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


def test_no_targets_give_an_empty_table() -> None:
    log, nothing = tangled_log(0), np.empty(0, dtype=np.int64)
    for seen in (log, log.before(0)):
        assert history_table(seen, nothing, HistoryColumns(), nothing).shape == (0, 39)
