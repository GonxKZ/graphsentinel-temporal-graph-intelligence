"""The history columns have one definition: names, order and meaning."""

import math

import pytest

from graphsentinel.contracts.events import Operation
from graphsentinel.graph.columns import HistoryColumns, log_usd
from graphsentinel.graph.empty import NoHistory
from graphsentinel.graph.memory import AccountIndex
from tests.support.worlds import tangled_log


def test_every_value_has_its_own_name() -> None:
    log, columns = tangled_log(0), HistoryColumns((60, 1440, 10_080))
    row = columns.row(log.operation(900), AccountIndex.build(log).view(int(log.time[900])))
    assert len(row) == len(columns.names) == len(set(columns.names))


def test_the_columns_say_who_did_what_and_in_which_window() -> None:
    names = HistoryColumns().names
    assert len(names) == 39
    assert names[:5] == ("usd", "currency_paid", "currency_received", "payment_format", "self_transfer")
    assert {"payer_sent_usd_1440m", "payee_received_counterparties_10080m", "pair_events_1440m"} <= set(names)


def test_without_a_past_what_is_missing_is_not_a_zero() -> None:
    operation = Operation(100, 0, 1, 250, 1, 2, 3)
    columns = HistoryColumns()
    row = dict(zip(columns.names, columns.row(operation, NoHistory(100)), strict=True))
    assert row["usd"] == math.log1p(2.5)
    assert row["payer_sent_events_1440m"] == 0
    assert math.isnan(row["payer_sent_minutes_since_last"])
    assert math.isnan(row["payer_sent_last_usd"])


def test_an_amount_without_a_rate_is_missing() -> None:
    assert math.isnan(log_usd(-1))
    assert log_usd(0) == 0


@pytest.mark.parametrize("windows", [(), (0,), (-60, 1440), (1440, 1440)])
def test_every_window_has_a_length_of_its_own(windows: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="window"):
        HistoryColumns(windows)


def test_without_history_only_what_the_operation_says_is_left() -> None:
    operation = Operation(100, 0, 1, 250, 1, 2, 3)
    columns = HistoryColumns(history=False)
    assert columns.names == ("usd", "currency_paid", "currency_received", "payment_format", "self_transfer")
    assert columns.row(operation, NoHistory(100)) == [math.log1p(2.5), 1, 2, 3, False]
