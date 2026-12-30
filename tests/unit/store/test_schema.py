"""The file of the service only grows, it opens as it was asked to, or it does not open."""

import sqlite3
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, closing
from pathlib import Path

import pytest

from graphsentinel.contracts.events import Currency
from graphsentinel.store.schema import READERS, Store, StoreError, usable

EURO = Currency(name="Euro", minor_units=100, usd_cents=1.1)
UNRATED = Currency(name="Token", minor_units=1, usd_cents=None)
HASH = b"\1" * 32

# One row that every table accepts, in an order that respects the references.
ROWS: dict[str, dict[str, object]] = {
    "account": {"account_id": 1, "bank": 7, "number": "A-1"},
    "tx": {
        "seq": 1,
        "tx_id": "t-1",
        "event_time": 120_000_000,
        "minute": 2,
        "received_at": 130_000_000,
        "payer_id": 1,
        "payee_id": 1,
        "amount_paid": 500,
        "currency_paid": "Euro",
        "amount_received": 500,
        "currency_received": "Euro",
        "payment_format": "Wire",
        "usd_cents": 550,
    },
    "model_release": {"model_version": "m-1", "manifest": "{}", "registered_at": 1},
    "analysis": {
        "analysis_id": 1,
        "tx_seq": 1,
        "cut": 2,
        "graph_seq": 1,
        "model_version": "m-1",
        "score": 0.5,
        "detail": "{}",
        "created_at": 1,
    },
    "explanation": {"analysis_id": 1, "method": "m", "detail": "{}", "created_at": 1},
    "review_case": {
        "analysis_id": 1,
        "tx_seq": 1,
        "source": "score",
        "blind": 0,
        "inclusion_probability": 1.0,
        "policy_version": "1",
        "queued_at": 1,
    },
    "review_event": {
        "event_id": 1,
        "analysis_id": 1,
        "version": 1,
        "reviewer": "ana",
        "verdict": "licit",
        "reason": "salary",
        "score_visible": 1,
        "idempotency_key": "k",
        "created_at": 1,
        "prev_hash": b"\0" * 32,
        "hash": HASH,
    },
    "audit_key": {"name": "k-1", "sha256": "0" * 64, "registered_at": 1},
    "drift_window": {
        "window_id": 1,
        "from_seq": 1,
        "to_seq": 1,
        "model_version": "m-1",
        "reference": "r",
        "metrics": "{}",
        "alert": 0,
        "created_at": 1,
    },
}
FILLED_AT_CREATION = "currency_rate"


def insert(
    connection: sqlite3.Connection, table: str, row: Mapping[str, object], verb: str = "INSERT"
) -> None:
    names, marks = ", ".join(row), ", ".join(f":{name}" for name in row)
    connection.execute(f"{verb} INTO {table} ({names}) VALUES ({marks})", row)


def rows(connection: sqlite3.Connection, table: str) -> list[dict[str, object]]:
    query = f"SELECT * FROM {table}"  # noqa: S608 - the names of the tables are written in this file
    return [dict(row) for row in connection.execute(query)]


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Store]:
    store = Store.open(tmp_path / "new" / "store.sqlite3", (EURO, UNRATED))
    yield store
    store.close()


@pytest.fixture
def full(store: Store) -> Store:
    with store.writing() as connection:
        for table, row in ROWS.items():
            insert(connection, table, row)
    return store


def test_every_table_is_strict_and_has_a_row_in_these_tests(full: Store) -> None:
    with full.reading() as connection:
        found = connection.execute("SELECT name, strict FROM pragma_table_list WHERE type = 'table'")
        strict = {name: bool(value) for name, value in found if not name.startswith("sqlite_")}
        assert strict == dict.fromkeys([*ROWS, FILLED_AT_CREATION], True)
        assert all(rows(connection, table) for table in strict)


@pytest.mark.parametrize("table", [*ROWS, FILLED_AT_CREATION])
def test_nothing_is_changed_removed_or_replaced(full: Store, table: str) -> None:
    with full.reading() as connection:
        before = rows(connection, table)
    column = next(iter(before[0]))
    for order in (("UPDATE", table, "SET", column, "=", column), ("DELETE", "FROM", table)):
        with pytest.raises(sqlite3.IntegrityError, match=table), full.writing() as connection:
            connection.execute(" ".join(order))
    with pytest.raises(sqlite3.IntegrityError, match=table), full.writing() as connection:
        insert(connection, table, before[0], "REPLACE")
    with full.reading() as connection:
        assert rows(connection, table) == before


def test_the_rates_are_fixed_when_the_file_is_created(store: Store) -> None:
    assert [store.usd_cents(500, name) for name in ("Euro", "Token", "Shell")] == [550, -1, -1]
    rate = {"name": "Dollar", "minor_units": 100, "usd_cents": 1.0}
    with pytest.raises(sqlite3.IntegrityError, match="fixed"), store.writing() as connection:
        insert(connection, "currency_rate", rate)


@pytest.mark.parametrize(
    ("table", "change"),
    [
        ("account", {"account_id": 2}),  # the same bank and number again
        ("account", {"account_id": 2, "number": "B", "bank": "seven"}),
        ("tx", {"seq": 2}),  # the same identifier again
        ("tx", {"seq": 2, "tx_id": "t-2", "payer_id": 9}),
        ("tx", {"seq": 2, "tx_id": "t-2", "amount_paid": -1}),
        ("tx", {"seq": 2, "tx_id": "t-2", "amount_received": 0.5}),
        ("tx", {"seq": 2, "tx_id": "t-2", "minute": 3}),  # not the minute of its instant
        ("tx", {"seq": 2, "tx_id": "t-2", "event_time": -60_000_000, "minute": -1}),
        ("tx", {"seq": 2, "tx_id": "t-2", "usd_cents": -2}),
        ("analysis", {"analysis_id": 2}),  # the same analysis again
        ("analysis", {"analysis_id": 2, "cut": 3, "graph_seq": 0}),  # before the operation arrived
        ("analysis", {"analysis_id": 2, "cut": 3, "score": 1.5}),
        ("analysis", {"analysis_id": 2, "cut": 3, "score": float("nan")}),
        ("analysis", {"analysis_id": 2, "cut": 3, "detail": "NaN"}),
        ("analysis", {"analysis_id": 2, "cut": 3, "model_version": "unknown"}),
        ("review_case", {"analysis_id": 2}),  # an operation has one case at most
        ("review_event", {"event_id": 2, "version": 2, "idempotency_key": "l", "verdict": "maybe"}),
        ("review_event", {"event_id": 2, "version": 2, "idempotency_key": "l", "reason": ""}),
        ("review_event", {"event_id": 2, "version": 2, "idempotency_key": "l"}),  # the same hash again
        ("review_event", {"event_id": 2, "idempotency_key": "l", "hash": b"\2" * 32}),  # the same version
        ("review_event", {"event_id": 2, "version": 2, "hash": b"\2" * 32}),  # the same key of a reviewer
    ],
)
def test_what_makes_no_sense_is_not_stored(full: Store, table: str, change: dict[str, object]) -> None:
    with full.writing() as connection:
        insert(connection, "analysis", {**ROWS["analysis"], "analysis_id": 2, "graph_seq": 2})
    with pytest.raises(sqlite3.IntegrityError), full.writing() as connection:
        insert(connection, table, {**ROWS[table], **change})


def test_a_transaction_keeps_everything_or_nothing(store: Store) -> None:
    def fail_after_writing() -> None:
        with store.writing() as connection:
            insert(connection, "account", ROWS["account"])
            raise ZeroDivisionError

    with pytest.raises(ZeroDivisionError):
        fail_after_writing()
    with store.writing() as connection:
        assert rows(connection, "account") == []
        insert(connection, "account", ROWS["account"])
    with store.reading() as connection:
        assert rows(connection, "account") == [ROWS["account"]]


def test_a_reader_sees_one_state_and_does_not_wait_for_the_writer(store: Store) -> None:
    with store.reading() as reader, store.writing() as writer:
        assert rows(reader, "account") == []
        insert(writer, "account", ROWS["account"])
        writer.commit()
        assert rows(reader, "account") == []
    with store.reading() as reader:
        assert rows(reader, "account") == [ROWS["account"]]


def test_a_reader_cannot_write(store: Store) -> None:
    with pytest.raises(sqlite3.OperationalError, match="readonly"), store.reading() as connection:
        insert(connection, "account", ROWS["account"])


def test_only_one_thread_writes_at_a_time(store: Store) -> None:
    def add(first: int) -> None:
        for number in range(first, first + 25):
            with store.writing() as connection:
                insert(connection, "account", {"bank": 1, "number": str(number)})

    threads = [threading.Thread(target=add, args=(100 * one,)) for one in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    with store.reading() as connection:
        assert len(rows(connection, "account")) == 200


@pytest.mark.parametrize("using", [Store.writing, Store.reading])
def test_it_is_closed_when_nobody_is_using_it(
    using: Callable[[Store], AbstractContextManager[sqlite3.Connection]], store: Store
) -> None:
    """SQLite would end the whole process if somebody closed a connection under the thread that uses it."""
    end = threading.Thread(target=store.close)
    with using(store) as connection:
        end.start()
        end.join(0.2)
        assert end.is_alive()
        assert rows(connection, "account") == []
    end.join(60)
    assert not end.is_alive()
    for _ in range(READERS + 1):  # and nobody is left waiting for a connection
        with pytest.raises(sqlite3.ProgrammingError, match="closed"), store.reading():
            pass


def test_every_connection_works_as_it_was_asked_to(store: Store) -> None:
    query = """SELECT * FROM pragma_journal_mode, pragma_synchronous, pragma_foreign_keys,
      pragma_recursive_triggers, pragma_cache_size, pragma_query_only"""
    with store.writing() as writer, store.reading() as reader:
        assert tuple(writer.execute(query).fetchone()) == ("wal", 2, 1, 1, -65536, 0)
        assert tuple(reader.execute(query).fetchone()) == ("wal", 2, 1, 1, -65536, 1)


def test_it_does_not_open_when_sqlite_ignores_what_is_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def in_memory(*_: object, **options: object) -> sqlite3.Connection:  # there it cannot be in WAL mode
        return real(":memory:", isolation_level=None, check_same_thread=False)

    real = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", in_memory)
    with pytest.raises(StoreError, match="journal_mode"):
        Store.open(tmp_path / "store.sqlite3", (EURO,))


@pytest.mark.parametrize("version", [(3, 46, 1), (3, 51, 2)])
def test_it_does_not_open_with_a_sqlite_that_can_corrupt_it(
    version: tuple[int, int, int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sqlite3, "sqlite_version_info", version)
    monkeypatch.setattr(sqlite3, "sqlite_version", ".".join(map(str, version)))
    with pytest.raises(StoreError, match=f"{version[0]}.{version[1]}.{version[2]}.*Python of uv"):
        Store.open(tmp_path / "store.sqlite3", (EURO,))
    assert list(tmp_path.iterdir()) == []


def test_it_opens_again_with_the_same_rates_and_not_with_others(tmp_path: Path) -> None:
    path = tmp_path / "store.sqlite3"
    Store.open(path, (EURO, UNRATED)).close()
    Store.open(path, (UNRATED, EURO)).close()  # the order belongs to each model
    Store.open(path).close()  # whoever only looks does not know them
    for others in ((EURO,), (EURO.model_copy(update={"usd_cents": 1.2}), UNRATED)):
        with pytest.raises(StoreError, match="converted with other rates"):
            Store.open(path, others)


def test_whoever_only_looks_does_not_create_it(tmp_path: Path) -> None:
    with pytest.raises(StoreError, match="does not exist"):
        Store.open(tmp_path / "store.sqlite3")
    assert list(tmp_path.iterdir()) == []


def test_only_its_owner_can_read_the_account_numbers(store: Store, tmp_path: Path) -> None:
    store.copy(tmp_path / "copy.sqlite3")
    with store.writing() as connection:
        insert(connection, "account", ROWS["account"])
    files = [path for path in tmp_path.rglob("*") if path.is_file()]
    assert {path.name for path in files} > {"store.sqlite3", "store.sqlite3-wal", "copy.sqlite3"}
    assert {path.stat().st_mode & 0o777 for path in files} == {0o600}


@pytest.mark.parametrize(
    "orders",
    [
        None,  # it is not even a database
        ["CREATE TABLE notes (text)"],
        ["CREATE TABLE notes (text)", "PRAGMA user_version = 1"],  # the same number as ours
        ["PRAGMA application_id = 7"],  # still empty, but somebody has signed it
        ["PRAGMA user_version = 7"],
    ],
)
def test_the_file_of_another_program_is_left_as_it_is(orders: list[str] | None, tmp_path: Path) -> None:
    path = tmp_path / "theirs"
    if orders is None:
        path.write_text("x" * 5000, encoding="utf-8")
    else:
        with closing(sqlite3.connect(path)) as connection:
            for order in orders:
                connection.execute(order)
    content = path.read_bytes()
    for currencies in ((EURO,), None):
        with pytest.raises(StoreError, match="theirs is not a store"):
            Store.open(path, currencies)
        assert path.read_bytes() == content


def test_a_store_of_a_later_version_is_not_opened(tmp_path: Path) -> None:
    path = tmp_path / "later.sqlite3"
    Store.open(path, (EURO,)).close()
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("PRAGMA user_version = 99")
    content = path.read_bytes()
    with pytest.raises(StoreError, match="is not a store of this version"):
        Store.open(path, (EURO,))
    assert path.read_bytes() == content


def test_a_mistake_of_this_program_is_not_told_as_one_of_the_file(store: Store) -> None:
    """In one line, nobody would know where to look for it."""
    with (
        pytest.raises(sqlite3.OperationalError, match="no such table"),
        usable(store.path),
        store.reading() as connection,
    ):
        connection.execute("SELECT * FROM missing")


def test_a_copy_made_while_it_works_is_whole(full: Store, tmp_path: Path) -> None:
    copy = tmp_path / "copies" / "monday.sqlite3"
    with full.writing() as connection:
        insert(connection, "account", {"account_id": 2, "bank": 7, "number": "A-2"})
        full.copy(copy)  # what nobody has confirmed yet is not in it
    assert [path.name for path in copy.parent.iterdir()] == ["monday.sqlite3"]
    other = Store.open(copy)
    with full.reading() as one, other.reading() as two:
        for table in (*ROWS, FILLED_AT_CREATION):
            confirmed = [ROWS["account"]] if table == "account" else rows(one, table)
            assert rows(two, table) == confirmed
    other.close()
    with pytest.raises(StoreError, match="already exists"):
        full.copy(copy)
