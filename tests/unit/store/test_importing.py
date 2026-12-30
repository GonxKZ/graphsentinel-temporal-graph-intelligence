"""A data set becomes the history of the service, and it is the history that a model learnt from."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.datasets import LoadOptions
from graphsentinel.contracts.events import EventLog, RawOperations
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.data.sources.synthetic_events import SOURCE
from graphsentinel.graph.columns import HistoryColumns
from graphsentinel.graph.history import history_table
from graphsentinel.store.history import SqliteHistory
from graphsentinel.store.importing import import_history
from graphsentinel.store.operations import by_seq, find, insert, last_seq, scored
from graphsentinel.store.schema import Store, StoreError
from tests.unit.store.samples import MINUTE, NOW, VOCABULARY, raw

NOWHERE = Path("the synthetic operations need no files")
ALWAYS = 10**12  # a minute that never comes


def operations(until: int = ALWAYS) -> Iterator[RawOperations]:
    assert SOURCE.raw
    return SOURCE.raw(NOWHERE, until)


@pytest.fixture(scope="module")
def log() -> EventLog:
    return SOURCE.load(LoadOptions(root=NOWHERE))


@pytest.fixture(scope="module")
def full(log: EventLog, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Store]:
    store = Store.open(tmp_path_factory.mktemp("full") / "store.sqlite3", log.vocabulary.currencies)
    assert import_history(store, operations(), NOW) == len(log)
    yield store
    store.close()


@pytest.fixture(scope="module")
def targets(log: EventLog) -> Ints:
    chosen = np.random.default_rng(0).choice(len(log), 1000, replace=False)
    return np.sort(chosen).astype(np.int64)


@pytest.mark.parametrize("timing", [Timing(), Timing(moment=Moment.CLOSE, delay=360)])
def test_the_columns_read_from_the_file_are_those_of_training(
    full: Store, log: EventLog, targets: Ints, timing: Timing
) -> None:
    """The events arrive in canonical order, so the number of an operation is its position plus one."""
    cuts, columns = timing.cuts(log.time[targets]), HistoryColumns()
    known = len(log) if timing.moment is Moment.CLOSE else None
    with full.reading() as connection:
        found = by_seq(connection, (targets + 1).tolist())
        served = [
            columns.row(
                found[seq].coded(log.vocabulary),
                SqliteHistory(connection, log.vocabulary, cut, known or seq, frozenset({seq})),
            )
            for seq, cut in zip((targets + 1).tolist(), cuts.tolist(), strict=True)
        ]
    np.testing.assert_array_equal(
        np.array(served, dtype=np.float32), history_table(log, targets, columns, cuts)
    )


def test_every_amount_is_converted_as_in_training(full: Store, log: EventLog) -> None:
    with full.reading() as connection:
        rows = connection.execute("SELECT usd_cents, minute FROM tx ORDER BY seq").fetchall()
    np.testing.assert_array_equal(
        np.array([tuple(row) for row in rows]), np.stack([log.usd_cents, log.time], 1)
    )


def test_an_operation_keeps_what_the_data_set_tells(full: Store) -> None:
    told = next(operations())
    with full.reading() as connection:
        kept = find(connection, told.tx_id[7])
    assert kept is not None
    assert (kept.raw.payer.bank, kept.raw.payer.number) == (told.payer_bank[7], told.payer_number[7])
    assert (kept.raw.payee.bank, kept.raw.payee.number) == (told.payee_bank[7], told.payee_number[7])
    assert (kept.raw.amount_paid, kept.raw.currency_paid) == (told.amount_paid[7], told.currency_paid[7])
    assert (kept.raw.amount_received, kept.raw.currency_received) == (
        told.amount_received[7],
        told.currency_received[7],
    )
    assert kept.raw.payment_format == told.payment_format[7]
    assert kept.raw.event_time.timestamp() == told.minute[7] * 60
    assert kept.received_at == NOW


def test_nothing_that_was_imported_has_a_score(full: Store) -> None:
    with full.reading() as connection:
        assert connection.execute("SELECT count(*) FROM analysis").fetchone()[0] == 0
        found = scored(connection, 1, cut=ALWAYS, graph_seq=last_seq(connection), limit=10)
    assert len(found.events.event) == 0


def test_a_history_enters_whole_or_not_at_all(store: Store) -> None:
    def broken() -> Iterator[RawOperations]:
        yield next(operations())
        raise OSError("the disk was unplugged")

    with pytest.raises(OSError, match="unplugged"):
        import_history(store, broken(), NOW)
    with store.reading() as connection:
        assert last_seq(connection) == 0
    assert import_history(store, operations(), NOW) == 20_310


def test_only_an_empty_store_takes_a_history(store: Store) -> None:
    """After the first operation, the order of arrival would not be the canonical one of the data set."""
    with store.writing() as connection:
        insert(connection, raw(), 1100, NOW)
    with pytest.raises(StoreError, match="already has operations"):
        import_history(store, operations(), NOW)


def test_what_nobody_could_read_later_is_not_imported(store: Store) -> None:
    first = next(operations())
    unreadable = replace(first, tx_id=["not/a/name", *first.tx_id[1:]])
    with pytest.raises(ValueError, match="tx_id"):
        import_history(store, iter([unreadable]), NOW)


def test_an_unknown_currency_enters_without_an_amount_in_dollars(store: Store) -> None:
    first = next(operations())
    assert "A" not in {currency.name for currency in VOCABULARY.currencies}
    import_history(store, iter([first]), NOW + MINUTE)
    with store.reading() as connection:
        assert connection.execute("SELECT DISTINCT usd_cents FROM tx").fetchall()[0][0] == -1
