"""Operations, and what the models said about them. Each thing is written once."""

import json
import re
import sqlite3
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated, Final

import numpy as np
from pydantic import AwareDatetime, BeforeValidator, Field, StringConstraints, TypeAdapter, field_validator

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.events import Operation, Vocabulary
from graphsentinel.contracts.explanations import Explanation
from graphsentinel.contracts.signals import ScoredEvents
from graphsentinel.contracts.timing import Strict
from graphsentinel.store.schema import StoreError

EPOCH: Final = datetime(1970, 1, 1, tzinfo=UTC)
# Nine times the largest of IBM. An account needs thousands of operations like it to overflow a sum.
AMOUNT_LIMIT: Final = 10**15
EXACT: Final = 2**53 - 1  # the largest whole number that every reader of JSON keeps as it is


def _written(value: object) -> object:
    """Refuse a number: nobody knows whether it counts seconds or milliseconds."""
    if isinstance(value, datetime) or (isinstance(value, str) and re.match(r"\d{4}-\d\d-\d\d[Tt ]", value)):
        return value
    raise ValueError("an instant is written like 2026-12-28T10:30:00Z")


# It goes in the path of a URL, so it holds nothing that would have to be escaped there.
type Name = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._~:-]{0,99}$")]
type Label = Annotated[str, StringConstraints(pattern=r"^[^\x00-\x1f\x7f]{1,50}$")]
type Bank = Annotated[int, Field(ge=0, le=EXACT)]
type Amount = Annotated[int, Field(strict=True, ge=0, le=AMOUNT_LIMIT)]
type Instant = Annotated[AwareDatetime, BeforeValidator(_written)]


def microseconds(moment: datetime) -> int:
    return (moment - EPOCH) // timedelta(microseconds=1)


def instant(microseconds: int) -> datetime:
    return EPOCH + timedelta(microseconds=microseconds)


class Account(Strict):
    """An account, by the names that people use."""

    bank: Annotated[Bank, Field(strict=True)]
    number: Name


class RawOperation(Strict):
    """One operation as whoever sends it tells it. Amounts are whole numbers of the smallest unit."""

    tx_id: Name
    event_time: Instant
    payer: Account
    payee: Account
    amount_paid: Amount
    currency_paid: Label
    amount_received: Amount
    currency_received: Label
    payment_format: Label

    @field_validator("event_time")
    @classmethod
    def _in_utc(cls, moment: datetime) -> datetime:
        if moment < EPOCH:
            raise ValueError("an operation cannot be earlier than 1970")
        return moment.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class StoredOperation:
    seq: int  # order of arrival
    minute: int
    payer_id: int
    payee_id: int
    usd_cents: int
    received_at: int
    raw: RawOperation

    def coded(self, vocabulary: Vocabulary) -> Operation:
        """Return it as a model reads it."""
        return Operation(
            minute=self.minute,
            payer=self.payer_id,
            payee=self.payee_id,
            usd_cents=self.usd_cents,
            currency_paid=vocabulary.currency(self.raw.currency_paid),
            currency_received=vocabulary.currency(self.raw.currency_received),
            payment_format=vocabulary.payment_format(self.raw.payment_format),
        )


INSERT_ACCOUNT: Final = """
INSERT INTO account (bank, number) VALUES (?, ?) ON CONFLICT (bank, number) DO NOTHING
"""
INSERT_OPERATION: Final = """
INSERT INTO tx (tx_id, event_time, minute, received_at, payer_id, payee_id, amount_paid, currency_paid,
  amount_received, currency_received, payment_format, usd_cents)
VALUES (:tx_id, :event_time, :event_time / 60000000, :received_at,
  (SELECT account_id FROM account WHERE bank = :payer_bank AND number = :payer_number),
  (SELECT account_id FROM account WHERE bank = :payee_bank AND number = :payee_number),
  :amount_paid, :currency_paid, :amount_received, :currency_received, :payment_format, :usd_cents)
"""


def insert(connection: sqlite3.Connection, raw: RawOperation, usd_cents: int, now: int) -> StoredOperation:
    payer, payee = raw.payer, raw.payee
    connection.executemany(INSERT_ACCOUNT, [(payer.bank, payer.number), (payee.bank, payee.number)])
    values = raw.model_dump(exclude={"payer", "payee", "event_time"})
    done = connection.execute(
        INSERT_OPERATION,
        {
            **values,
            "event_time": microseconds(raw.event_time),
            "received_at": now,
            "payer_bank": payer.bank,
            "payer_number": payer.number,
            "payee_bank": payee.bank,
            "payee_number": payee.number,
            "usd_cents": usd_cents,
        },
    )
    seq = done.lastrowid or 0
    return by_seq(connection, [seq])[seq]


def find(connection: sqlite3.Connection, tx_id: str) -> StoredOperation | None:
    row = connection.execute("SELECT * FROM operation WHERE tx_id = ?", (tx_id,)).fetchone()
    return None if row is None else _operation(row)


def by_seq(connection: sqlite3.Connection, seqs: Collection[int]) -> dict[int, StoredOperation]:
    query = "SELECT * FROM operation WHERE seq IN (SELECT value FROM json_each(?))"
    rows = connection.execute(query, (json.dumps(list(seqs)),))
    return {row["seq"]: _operation(row) for row in rows}


def _operation(row: sqlite3.Row) -> StoredOperation:
    raw = RawOperation(
        tx_id=row["tx_id"],
        event_time=instant(row["event_time"]),
        payer=Account(bank=row["payer_bank"], number=row["payer_number"]),
        payee=Account(bank=row["payee_bank"], number=row["payee_number"]),
        amount_paid=row["amount_paid"],
        currency_paid=row["currency_paid"],
        amount_received=row["amount_received"],
        currency_received=row["currency_received"],
        payment_format=row["payment_format"],
    )
    names = ("seq", "minute", "payer_id", "payee_id", "usd_cents", "received_at")
    return StoredOperation(**{name: row[name] for name in names}, raw=raw)


def last_seq(connection: sqlite3.Connection) -> int:
    """Return the version of the graph: how many operations have arrived."""
    return int(connection.execute("SELECT coalesce(max(seq), 0) FROM tx").fetchone()[0])


def find_account(connection: sqlite3.Connection, bank: int, number: str) -> int | None:
    query = "SELECT account_id FROM account WHERE bank = ? AND number = ?"
    row = connection.execute(query, (bank, number)).fetchone()
    return None if row is None else int(row[0])


class Context(Strict):
    """How much history the two accounts had, among the latest operations of each one."""

    events: int
    truncated: bool  # some of the two had more


class Risk(Strict):
    risk: float
    interval: tuple[float, float]
    events: int  # scored operations that it comes from: without them it is only the prior
    withheld: int  # those left out because somebody has to judge them without knowing their score


class Relation(Strict):
    risk: float
    earlier_events: int


class Group(Strict):
    """Risky operations joined by the accounts that they share, with this one among them."""

    events: tuple[int, ...]
    accounts: int
    expected_illicit: float
    density: float
    first_minute: int
    last_minute: int
    usd_cents: int
    truncated: bool


class Signals(Strict):
    """The risk of what is around an operation, before it."""

    payer: Risk
    payee: Risk
    relation: Relation
    group: Group | None  # None: the operation is not risky enough to be in one


class Detail(Strict):
    """What an analysis says besides its probability."""

    interval: tuple[float, float]  # lowest and highest seed
    logits: tuple[float, ...]
    inputs: Mapping[str, Annotated[float | None, BeforeValidator(lambda x: None if x != x else x)]]
    warnings: tuple[str, ...]
    context: Context
    signals: Signals


@dataclass(frozen=True, slots=True)
class StoredAnalysis:
    analysis_id: int
    tx_seq: int
    cut: int
    graph_seq: int
    model_version: str
    score: float
    detail: Detail
    created_at: int


def register(connection: sqlite3.Connection, model_version: str, manifest: str, now: int) -> None:
    """Write down which model it is. A version that already means another one is refused."""
    query = "INSERT INTO model_release VALUES (?, ?, ?) ON CONFLICT (model_version) DO NOTHING"
    connection.execute(query, (model_version, manifest, now))
    query = "SELECT manifest FROM model_release WHERE model_version = ?"
    if connection.execute(query, (model_version,)).fetchone()[0] != manifest:
        raise StoreError(f"another model has already scored operations under the name {model_version}")


def save_analysis(
    connection: sqlite3.Connection,
    tx_seq: int,
    model_version: str,
    score: float,
    detail: Detail,
    now: int,
    *,
    cut: int,
    graph_seq: int,
) -> StoredAnalysis:
    done = connection.execute(
        """INSERT INTO analysis (tx_seq, cut, graph_seq, model_version, score, detail, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (tx_seq, cut, graph_seq, model_version, score, detail.model_dump_json(), now),
    )
    return StoredAnalysis(done.lastrowid or 0, tx_seq, cut, graph_seq, model_version, score, detail, now)


def analyses(connection: sqlite3.Connection, tx_seq: int) -> list[StoredAnalysis]:
    """Return the analyses of an operation. The first one is the one that counts for its accounts."""
    query = "SELECT * FROM analysis WHERE tx_seq = ? ORDER BY analysis_id"
    return [_analysis(row) for row in connection.execute(query, (tx_seq,))]


def _analysis(row: sqlite3.Row) -> StoredAnalysis:
    return StoredAnalysis(
        analysis_id=row["analysis_id"],
        tx_seq=row["tx_seq"],
        cut=row["cut"],
        graph_seq=row["graph_seq"],
        model_version=row["model_version"],
        score=row["score"],
        detail=Detail.model_validate_json(row["detail"]),
        created_at=row["created_at"],
    )


_EXPLANATION: Final = TypeAdapter(Explanation)


def save_explanation(
    connection: sqlite3.Connection, analysis_id: int, explanation: Explanation, now: int
) -> None:
    connection.execute(
        "INSERT INTO explanation VALUES (?, ?, ?, ?) ON CONFLICT (analysis_id, method) DO NOTHING",
        (analysis_id, explanation.method, _EXPLANATION.dump_json(explanation).decode(), now),
    )


def explanation(connection: sqlite3.Connection, analysis_id: int) -> Explanation | None:
    query = "SELECT detail FROM explanation WHERE analysis_id = ? ORDER BY rowid DESC LIMIT 1"
    row = connection.execute(query, (analysis_id,)).fetchone()
    return None if row is None else _EXPLANATION.validate_json(row["detail"])


@dataclass(frozen=True, slots=True)
class Scored:
    events: ScoredEvents
    withheld: int  # operations left out because somebody has to judge them without knowing their score


# A transfer from an account to itself is sent and received, and counts once. The history that was
# imported has no scores, and an account can have thousands of operations there: they are skipped.
_SCORED: Final = """
SELECT seq, minute, usd_cents, score,
  CASE direction WHEN 'sent' THEN account_id ELSE counterparty END AS payer,
  CASE direction WHEN 'sent' THEN counterparty ELSE account_id END AS payee,
  EXISTS (SELECT 1 FROM blind_tx WHERE blind_tx.tx_seq = seq) AS blind
FROM movement
JOIN analysis ON analysis_id = (SELECT min(analysis_id) FROM analysis WHERE tx_seq = seq)
WHERE account_id = :account AND minute >= :since AND minute < :cut AND seq <= :graph_seq
  AND seq >= (SELECT min(tx_seq) FROM analysis) AND score >= :at_least
  AND (direction = 'sent' OR counterparty <> account_id)
ORDER BY minute DESC, seq DESC LIMIT :limit
"""


def scored(
    connection: sqlite3.Connection,
    account: int,
    *,
    cut: int,
    graph_seq: int,
    limit: int,
    since: int = 0,
    at_least: float = 0,
) -> Scored:
    """Return the latest scored operations of an account, in canonical order, with their first score."""
    asked = {"account": account, "cut": cut, "graph_seq": graph_seq, "limit": limit}
    rows = connection.execute(_SCORED, {**asked, "since": since, "at_least": at_least}).fetchall()[::-1]
    known = [row for row in rows if not row["blind"]]

    def whole(name: str) -> Ints:
        return np.array([row[name] for row in known], dtype=np.int64)

    return Scored(
        ScoredEvents(
            event=whole("seq"),
            minute=whole("minute"),
            payer=whole("payer"),
            payee=whole("payee"),
            usd_cents=whole("usd_cents"),
            probability=np.array([row["score"] for row in known], dtype=np.float64),
        ),
        withheld=len(rows) - len(known),
    )
