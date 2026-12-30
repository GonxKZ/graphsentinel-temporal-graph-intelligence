"""The file of the service: how it is made, how it is opened and who writes in it."""

import sqlite3
import threading
from collections.abc import Generator, Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from queue import LifoQueue
from typing import Final, Self

from graphsentinel.contracts.events import Currency, Vocabulary
from graphsentinel.errors import UserError
from graphsentinel.store import wal_is_safe

APPLICATION: Final = 0x4753454E  # "GSEN": SQLite keeps in each file the number of the program that made it
VERSION: Final = 1  # of the tables; it goes up when they change
READERS: Final = 4  # each one can keep 64 MB of the file in memory

# Instants are microseconds since 1970, UTC. Minutes too are counted since 1970.
_TABLES: Final = """
CREATE TABLE account (
  account_id INTEGER PRIMARY KEY,
  bank       INTEGER NOT NULL,
  number     TEXT    NOT NULL,
  UNIQUE (bank, number)
) STRICT;

CREATE TABLE currency_rate (
  name        TEXT PRIMARY KEY,
  minor_units INTEGER NOT NULL CHECK (minor_units > 0),
  usd_cents   REAL CHECK (usd_cents > 0)  -- cents of a dollar in each smallest unit; NULL when nobody knows
) STRICT;

CREATE TABLE tx (
  seq               INTEGER PRIMARY KEY,  -- order of arrival, and the version of the graph that it makes
  tx_id             TEXT    NOT NULL UNIQUE,
  event_time        INTEGER NOT NULL CHECK (event_time >= 0),  -- as the sender tells it
  minute            INTEGER NOT NULL CHECK (minute = event_time / 60000000),  -- what decides what is seen
  received_at       INTEGER NOT NULL,
  payer_id          INTEGER NOT NULL REFERENCES account (account_id),
  payee_id          INTEGER NOT NULL REFERENCES account (account_id),
  amount_paid       INTEGER NOT NULL CHECK (amount_paid >= 0),  -- smallest units of the currency
  currency_paid     TEXT    NOT NULL,
  amount_received   INTEGER NOT NULL CHECK (amount_received >= 0),
  currency_received TEXT    NOT NULL,
  payment_format    TEXT    NOT NULL,
  usd_cents         INTEGER NOT NULL CHECK (usd_cents >= -1)  -- of what was paid; -1 without a rate
) STRICT;

-- Every question about the past is answered from these two, without going to the table.
CREATE INDEX tx_by_payer ON tx
  (payer_id, minute, seq, payee_id, usd_cents, currency_received, payment_format);

CREATE INDEX tx_by_payee ON tx
  (payee_id, minute, seq, payer_id, usd_cents, currency_received, payment_format);

CREATE VIEW operation AS
  SELECT tx.*, payer.bank AS payer_bank, payer.number AS payer_number,
    payee.bank AS payee_bank, payee.number AS payee_number
  FROM tx JOIN account AS payer ON payer.account_id = payer_id
    JOIN account AS payee ON payee.account_id = payee_id;

-- The same operation, as its payer sees it and as its payee does.
CREATE VIEW sent AS
  SELECT payer_id AS account_id, 'sent' AS direction, minute, seq, payee_id AS counterparty,
    usd_cents, currency_received, payment_format FROM tx;

CREATE VIEW received AS
  SELECT payee_id AS account_id, 'received' AS direction, minute, seq, payer_id AS counterparty,
    usd_cents, currency_received, payment_format FROM tx;

CREATE VIEW movement AS SELECT * FROM sent UNION ALL SELECT * FROM received;

CREATE TABLE model_release (
  model_version TEXT PRIMARY KEY,
  manifest      TEXT    NOT NULL CHECK (json_valid(manifest)),
  registered_at INTEGER NOT NULL
) STRICT;

CREATE TABLE analysis (
  analysis_id   INTEGER PRIMARY KEY,
  tx_seq        INTEGER NOT NULL REFERENCES tx (seq),
  cut           INTEGER NOT NULL,                              -- it saw what happened before this minute
  graph_seq     INTEGER NOT NULL CHECK (graph_seq >= tx_seq),  -- among what had arrived until this one
  model_version TEXT    NOT NULL REFERENCES model_release (model_version),
  score         REAL    NOT NULL CHECK (score BETWEEN 0 AND 1),  -- calibrated probability
  detail        TEXT    NOT NULL CHECK (json_valid(detail)),
  created_at    INTEGER NOT NULL,
  UNIQUE (tx_seq, cut, graph_seq, model_version)
) STRICT;

CREATE TABLE explanation (
  analysis_id INTEGER NOT NULL REFERENCES analysis (analysis_id),
  method      TEXT    NOT NULL,
  detail      TEXT    NOT NULL CHECK (json_valid(detail)),
  created_at  INTEGER NOT NULL,
  PRIMARY KEY (analysis_id, method)
) STRICT;

CREATE TABLE review_case (  -- why an operation reached a person
  analysis_id           INTEGER PRIMARY KEY REFERENCES analysis (analysis_id),
  tx_seq                INTEGER NOT NULL UNIQUE REFERENCES tx (seq),  -- nobody judges an operation twice
  source                TEXT    NOT NULL CHECK (source IN ('score', 'audit')),
  blind                 INTEGER NOT NULL CHECK (blind IN (0, 1)),  -- whether it is judged without the score
  inclusion_probability REAL    NOT NULL CHECK (inclusion_probability > 0 AND inclusion_probability <= 1),
  policy_version        TEXT    NOT NULL,
  queued_at             INTEGER NOT NULL
) STRICT;

CREATE TABLE review_event (
  event_id        INTEGER PRIMARY KEY,
  analysis_id     INTEGER NOT NULL REFERENCES review_case (analysis_id),
  version         INTEGER NOT NULL CHECK (version >= 1),
  reviewer        TEXT    NOT NULL,
  verdict         TEXT    NOT NULL CHECK (verdict IN ('illicit', 'licit', 'undetermined')),
  reason          TEXT    NOT NULL CHECK (length(reason) BETWEEN 1 AND 2000),
  score_visible   INTEGER NOT NULL CHECK (score_visible IN (0, 1)),
  idempotency_key TEXT    NOT NULL,
  created_at      INTEGER NOT NULL,
  prev_hash       BLOB    NOT NULL CHECK (length(prev_hash) = 32),
  hash            BLOB    NOT NULL UNIQUE CHECK (length(hash) = 32),
  UNIQUE (analysis_id, version),
  UNIQUE (reviewer, idempotency_key)
) STRICT;

CREATE VIEW current_verdict AS
  SELECT analysis_id, version, reviewer, verdict, reason, score_visible, created_at
  FROM review_event AS one
  WHERE version = (SELECT max(version) FROM review_event WHERE analysis_id = one.analysis_id);

-- Operations that somebody has to judge without their score, and has not judged yet.
CREATE VIEW blind_tx AS
  SELECT tx_seq FROM review_case AS one
  WHERE blind = 1 AND NOT EXISTS (SELECT 1 FROM review_event WHERE analysis_id = one.analysis_id);

CREATE TABLE audit_key (  -- which key has drawn the cases, and not the key
  name          TEXT PRIMARY KEY,
  sha256        TEXT    NOT NULL CHECK (length(sha256) = 64),
  registered_at INTEGER NOT NULL
) STRICT;

CREATE TABLE drift_window (
  window_id     INTEGER PRIMARY KEY,
  from_seq      INTEGER NOT NULL,
  to_seq        INTEGER NOT NULL CHECK (to_seq >= from_seq),
  model_version TEXT    NOT NULL REFERENCES model_release (model_version),
  reference     TEXT    NOT NULL,  -- SHA-256 of the reference file
  metrics       TEXT    NOT NULL CHECK (json_valid(metrics)),
  alert         INTEGER NOT NULL CHECK (alert IN (0, 1)),
  created_at    INTEGER NOT NULL,
  UNIQUE (from_seq, to_seq, model_version, reference)
) STRICT;
"""

_FIXED_RATES: Final = """
CREATE TRIGGER currency_rate_no_insert BEFORE INSERT ON currency_rate
  BEGIN SELECT RAISE(ABORT, 'the rates of currency_rate are fixed when the file is created'); END;
"""

_SETTINGS: Final[dict[str, str | int]] = {
    "journal_mode": "wal",  # who reads does not wait for who writes
    "synchronous": 2,  # FULL: with less, a power cut could undo what was already confirmed
    "foreign_keys": 1,
    "recursive_triggers": 1,  # without it, REPLACE removes a row and no trigger notices
    "cache_size": -65536,  # KiB
}
_ANSWER: Final = """SELECT * FROM pragma_journal_mode, pragma_synchronous, pragma_foreign_keys,
  pragma_recursive_triggers, pragma_cache_size, pragma_query_only"""


# What SQLite answers when the file, its folder or its disk does not let it work.
_OUT_OF_REACH: Final = frozenset(
    {
        sqlite3.SQLITE_BUSY,
        sqlite3.SQLITE_CANTOPEN,
        sqlite3.SQLITE_FULL,
        sqlite3.SQLITE_IOERR,
        sqlite3.SQLITE_PERM,
        sqlite3.SQLITE_PROTOCOL,
        sqlite3.SQLITE_READONLY,
    }
)


class StoreError(UserError):
    """The file is not one that this program can use."""


def out_of_reach(error: Exception) -> bool:
    """Tell whether SQLite cannot use a file now, because somebody has locked it or its disk is full."""
    return _code(error) in _OUT_OF_REACH


def _code(error: Exception) -> int:
    """Return what SQLite answered, without its details, or 0 if it was not SQLite who failed."""
    return int(getattr(error, "sqlite_errorcode", 0)) & 0xFF


@contextmanager
def usable(path: Path, otherwise: str | None = None) -> Generator[None]:
    """Tell in one line, and not with a traceback, that a file cannot be used, or its folder or its disk.

    If they can and SQLite refuses what the file has inside, `otherwise` says what that means.
    """
    try:
        yield
    except OSError as error:
        raise StoreError(f"{error.filename or path}: {error.strerror or error}") from error
    except sqlite3.DatabaseError as error:
        if out_of_reach(error):
            closed = _code(error) in {sqlite3.SQLITE_CANTOPEN, sqlite3.SQLITE_READONLY}
            why = ". SQLite has to write in it and in its folder, even to read" if closed else ""
            raise StoreError(f"{path}: {error}{why}") from error
        if otherwise is None:
            raise
        raise StoreError(f"{path} {otherwise}: {error}") from error


class Store:
    """One connection that writes, one thread at a time, and a few that only read."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._writer = _connect(path, reader=False)
        self._readers = [_connect(path, reader=True) for _ in range(READERS)]
        self._idle = LifoQueue[sqlite3.Connection]()
        for reader in self._readers:
            self._idle.put(reader)

    @classmethod
    def open(cls, path: Path, currencies: Sequence[Currency] | None = None) -> Self:
        """Open the file. With the rates of a model, make it if it is not there and refuse any other rates."""
        if not wal_is_safe(sqlite3.sqlite_version_info):
            raise StoreError(
                f"SQLite {sqlite3.sqlite_version} can corrupt a database in WAL mode: use the Python of uv"
            )
        with usable(path):
            if currencies is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch(mode=0o600)  # it holds account numbers; SQLite gives its other files the same mode
            elif not path.exists():
                raise StoreError(f"{path} does not exist")
            with usable(path, "is not a store"):
                if _version(path) not in ({VERSION} if currencies is None else {VERSION, None}):
                    raise StoreError(f"{path} is not a store of this version of the program")
                store = cls(path)
            if currencies is not None:
                store._create(currencies)
            store._read_rates()
        if currencies is not None:
            store.check_rates(currencies)
        return store

    def _create(self, currencies: Sequence[Currency]) -> None:
        with self.writing() as connection:
            if connection.execute("SELECT 1 FROM sqlite_schema").fetchone():
                return
            for statement in _TABLES.split(";\n\n"):
                connection.execute(statement)
            connection.executemany(
                "INSERT INTO currency_rate (name, minor_units, usd_cents) VALUES (?, ?, ?)",
                [(one.name, one.minor_units, one.usd_cents) for one in currencies],
            )
            tables = connection.execute("SELECT name FROM sqlite_schema WHERE type = 'table'").fetchall()
            guards = [guard for (table,) in tables if "sqlite" not in table for guard in _guards(table)]
            signed = f"PRAGMA application_id = {APPLICATION}", f"PRAGMA user_version = {VERSION}"
            for statement in (*guards, _FIXED_RATES, *signed):
                connection.execute(statement)

    def _read_rates(self) -> None:
        with self.reading() as connection:
            rows = connection.execute("SELECT * FROM currency_rate ORDER BY name").fetchall()
        currencies = tuple(Currency(**dict(row)) for row in rows)
        self._rates = Vocabulary(currencies=currencies, payment_formats=())

    def check_rates(self, currencies: Sequence[Currency]) -> None:
        """Refuse a model that learnt from amounts converted with other rates."""
        mine, theirs = ({one.name: one for one in some} for some in (self._rates.currencies, currencies))
        other = {name for name in {*mine, *theirs} if mine.get(name) != theirs.get(name)}
        if other:
            raise StoreError(
                f"the amounts of {self.path} were converted with other rates ({', '.join(sorted(other))}): "
                "this model needs another store, with the history imported again"
            )

    def usd_cents(self, amount: int, currency: str) -> int:
        """Convert an amount with the rates of the file, or return -1 if its currency has none."""
        return self._rates.usd_cents(amount, currency)

    @contextmanager
    def reading(self) -> Generator[sqlite3.Connection]:
        """Lend a connection that sees the file as it is now, whatever others write meanwhile."""
        connection = self._idle.get()
        try:
            connection.execute("BEGIN")
            try:
                yield connection
            finally:
                connection.rollback()
        finally:
            self._idle.put(connection)

    @contextmanager
    def writing(self) -> Generator[sqlite3.Connection]:
        """Run one transaction, alone: when it ends everything is in the disk, or nothing is."""
        with self._lock:
            self._writer.execute("BEGIN IMMEDIATE")
            try:
                yield self._writer
                self._writer.commit()
            finally:
                self._writer.rollback()  # it does nothing after a commit

    def copy(self, path: Path) -> None:
        """Copy the file while it is being used. The copy appears whole, or it does not appear."""
        with usable(path):
            if path.exists():
                raise StoreError(f"{path} already exists, and a copy is never written over another file")
            path.parent.mkdir(parents=True, exist_ok=True)
            unfinished = path.with_name(f"{path.name}.unfinished")
            unfinished.touch(mode=0o600)
            try:
                with self.reading() as source, closing(sqlite3.connect(unfinished)) as target:
                    source.backup(target)  # in one step: by parts, each write of others would start it again
                unfinished.rename(path)
            finally:
                unfinished.unlink(missing_ok=True)  # the disk may be full

    def check(self) -> None:
        """Read the whole file, and refuse it if it is damaged or if something points to what is not there."""
        with usable(self.path, "is damaged"), self.reading() as connection:
            wrong = [one for (one,) in connection.execute("PRAGMA integrity_check") if one != "ok"]
            lost = connection.execute("PRAGMA foreign_key_check").fetchall()
        if wrong or lost:
            told = (*wrong, *(f"a row of {row['table']} points to nothing" for row in lost))
            raise StoreError(f"{self.path} is damaged: {told[0]}")

    def close(self) -> None:
        """Wait for those who are using it: closing a connection under a thread ends the whole process."""
        for _ in self._readers:
            self._idle.get()
        with self._lock:
            for connection in (*self._readers, self._writer):
                connection.close()
        for reader in self._readers:
            self._idle.put(reader)  # whoever asks now gets an error, and does not wait for ever


def _version(path: Path) -> int | None:
    """Return the version of its tables, or None if nobody has written in it. Another program may have."""
    query = """SELECT EXISTS (SELECT 1 FROM sqlite_schema), application_id, user_version
      FROM pragma_application_id, pragma_user_version"""
    with closing(sqlite3.connect(path)) as connection:
        used, application, version = connection.execute(query).fetchone()
    if not (used or application or version):
        return None
    if application != APPLICATION:
        raise StoreError(f"{path} is not a store: another program has made it")
    return int(version)


def _guards(table: str) -> Iterator[str]:
    for action in ("UPDATE", "DELETE"):
        yield f"""CREATE TRIGGER {table}_no_{action.lower()} BEFORE {action} ON {table}
          BEGIN SELECT RAISE(ABORT, '{table} only grows'); END"""


def _connect(path: Path, *, reader: bool) -> sqlite3.Connection:
    """Ask for the settings and look at what SQLite answers: it ignores what it cannot do."""
    connection = sqlite3.connect(path, timeout=10, isolation_level=None, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    asked = {**_SETTINGS, "query_only": int(reader)}
    connection.executescript(";".join(f"PRAGMA {name} = {value}" for name, value in asked.items()))
    found = dict(zip(asked, connection.execute(_ANSWER).fetchone(), strict=True))
    if found != asked:
        connection.close()
        wrong = ", ".join(f"{name} is {found[name]}" for name in asked if found[name] != asked[name])
        raise StoreError(f"SQLite does not work with {path} as it is asked to: {wrong}")
    return connection
