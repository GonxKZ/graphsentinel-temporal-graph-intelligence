"""Cases that reach a person, and what people decided. Each decision seals the ones before it."""

import hmac
import json
import sqlite3
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from typing import Annotated, Final

from pydantic import Field, StringConstraints

from graphsentinel.contracts.releases import ReviewPolicy
from graphsentinel.contracts.timing import Strict
from graphsentinel.store.operations import StoredAnalysis
from graphsentinel.store.schema import StoreError

# Lines and tabs are allowed. SQLite would cut the text at a NUL, and the rest cannot be read.
type Reason = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=2000, pattern=r"^[^\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+$"
    ),
]


class Source(StrEnum):
    SCORE = "score"  # its probability passed the threshold
    AUDIT = "audit"  # it did not, and it was drawn to find out what the model misses


class Verdict(StrEnum):
    ILLICIT = "illicit"
    LICIT = "licit"
    UNDETERMINED = "undetermined"


class State(StrEnum):
    OPEN = "open"
    DECIDED = "decided"


@dataclass(frozen=True, slots=True)
class Draw:
    """Why an operation reaches a person."""

    source: Source
    blind: bool  # whether its score is hidden from whoever judges it
    inclusion_probability: float  # how likely it was that it did


def draw(policy: ReviewPolicy, key: bytes, tx_id: str, probability: float, *, first: bool) -> Draw | None:
    """Say whether a person has to look at an operation. Whoever has the key can repeat it and check it.

    Only the first analysis can open an audit, or a blind case. After it the score has been in sight,
    and hiding it would be of no use.
    """

    def lot(label: str) -> float:
        return int.from_bytes(hmac.digest(key, f"{label}{tx_id}".encode(), "sha256")) / 2**256

    if probability >= policy.threshold:
        return Draw(Source.SCORE, first and lot("blind") < policy.blind_probability, 1)
    if first and lot("audit") < policy.audit_probability:
        return Draw(Source.AUDIT, True, policy.audit_probability)
    return None


def register_key(connection: sqlite3.Connection, name: str, key: bytes, now: int) -> None:
    """Write down the SHA-256 of the key. With another one, nobody could repeat the draws of before."""
    told = sha256(key).hexdigest()
    query = "INSERT INTO audit_key VALUES (?, ?, ?) ON CONFLICT (name) DO NOTHING"
    connection.execute(query, (name, told, now))
    (known,) = connection.execute("SELECT sha256 FROM audit_key WHERE name = ?", (name,)).fetchone()
    if known != told:
        raise StoreError(f"the cases of this store are drawn with another key under the name {name}")


@dataclass(frozen=True, slots=True)
class Case:
    analysis_id: int
    tx_seq: int
    tx_id: str
    source: Source
    blind: bool
    inclusion_probability: float
    policy_version: str
    queued_at: int
    version: int  # how many decisions it has
    verdict: Verdict | None  # the one of the last decision
    hidden: bool  # it is blind and nobody has decided it, so its score is not told yet


class Decision(Strict):
    """What a person sends. Who it is comes with the request, never here."""

    expected_version: Annotated[int, Field(strict=True, ge=0)]  # how many decisions they had in front
    verdict: Verdict
    reason: Reason


@dataclass(frozen=True, slots=True)
class Review:
    """A decision, as it is kept."""

    event_id: int
    analysis_id: int
    version: int
    reviewer: str
    verdict: Verdict
    reason: str
    score_visible: bool
    idempotency_key: str
    created_at: int


class UnknownCaseError(LookupError):
    """There is no such case."""


class StaleVersionError(Exception):
    """Somebody decided before, and whoever decides now had not seen it."""

    def __init__(self, current: int) -> None:
        super().__init__(f"the case is already in version {current}")
        self.current = current


class ReusedKeyError(Exception):
    """The same person used the same key for another decision."""


_CASES: Final = """
SELECT review_case.*, tx_id, coalesce(version, 0) AS version, verdict,
  EXISTS (SELECT 1 FROM blind_tx WHERE blind_tx.tx_seq = review_case.tx_seq) AS hidden
FROM review_case JOIN tx ON seq = tx_seq LEFT JOIN current_verdict USING (analysis_id)
"""


def open_case(
    connection: sqlite3.Connection, analysis: StoredAnalysis, draw: Draw, policy_version: str, now: int
) -> Case:
    connection.execute(
        "INSERT INTO review_case VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            analysis.analysis_id,
            analysis.tx_seq,
            draw.source,
            draw.blind,
            draw.inclusion_probability,
            policy_version,
            now,
        ),
    )
    return _known(connection, analysis.analysis_id)


def find_case(connection: sqlite3.Connection, analysis_id: int) -> Case | None:
    row = connection.execute(f"{_CASES} WHERE analysis_id = ?", (analysis_id,)).fetchone()
    return None if row is None else _case(row)


def case_of(connection: sqlite3.Connection, tx_seq: int) -> Case | None:
    row = connection.execute(f"{_CASES} WHERE tx_seq = ?", (tx_seq,)).fetchone()
    return None if row is None else _case(row)


def queue(connection: sqlite3.Connection, *, state: State | None, after: int, limit: int) -> list[Case]:
    """Return the cases after that one, from the oldest. Any other order would tell something of the score."""
    chosen = {State.OPEN: "AND version IS NULL", State.DECIDED: "AND version IS NOT NULL", None: ""}[state]
    query = f"{_CASES} WHERE analysis_id > ? {chosen} ORDER BY analysis_id LIMIT ?"
    return [_case(row) for row in connection.execute(query, (after, limit))]


def _known(connection: sqlite3.Connection, analysis_id: int) -> Case:
    case = find_case(connection, analysis_id)
    if case is None:
        raise UnknownCaseError(f"there is no case {analysis_id}")
    return case


def _case(row: sqlite3.Row) -> Case:
    return Case(
        analysis_id=row["analysis_id"],
        tx_seq=row["tx_seq"],
        tx_id=row["tx_id"],
        source=Source(row["source"]),
        blind=bool(row["blind"]),
        inclusion_probability=row["inclusion_probability"],
        policy_version=row["policy_version"],
        queued_at=row["queued_at"],
        version=row["version"],
        verdict=None if row["verdict"] is None else Verdict(row["verdict"]),
        hidden=bool(row["hidden"]),
    )


_DECIDE: Final = """
INSERT INTO review_event (event_id, analysis_id, version, reviewer, verdict, reason, score_visible,
  idempotency_key, created_at, prev_hash, hash)
VALUES (:event_id, :analysis_id, :version, :reviewer, :verdict, :reason, :score_visible,
  :idempotency_key, :created_at, :prev_hash, :hash)
"""


def decide(
    connection: sqlite3.Connection, analysis_id: int, reviewer: str, key: str, decision: Decision, now: int
) -> tuple[Review, bool]:
    """Add a decision and tell that it is new, or return the one that the same request already made."""
    case = _known(connection, analysis_id)
    query = "SELECT * FROM review_event WHERE reviewer = ? AND idempotency_key = ?"
    if repeated := connection.execute(query, (reviewer, key)).fetchone():
        asked = (analysis_id, decision.expected_version + 1, decision.verdict, decision.reason)
        if asked != tuple(repeated[name] for name in ("analysis_id", "version", "verdict", "reason")):
            raise ReusedKeyError(f"{reviewer} already used that key for another decision")
        return _review(repeated), False
    if decision.expected_version != case.version:
        raise StaleVersionError(case.version)
    last = connection.execute("SELECT event_id, hash FROM review_event ORDER BY event_id DESC").fetchone()
    event_id, previous = (0, _START) if last is None else last
    content: dict[str, str | int] = {
        "event_id": event_id + 1,
        "analysis_id": analysis_id,
        "version": case.version + 1,
        "reviewer": reviewer,
        "verdict": decision.verdict,
        "reason": decision.reason,
        "score_visible": int(not case.hidden),
        "idempotency_key": key,
        "created_at": now,
    }
    connection.execute(_DECIDE, {**content, "prev_hash": previous, "hash": _seal(previous, content)})
    return decisions(connection, analysis_id)[-1], True


def decisions(connection: sqlite3.Connection, analysis_id: int) -> list[Review]:
    query = "SELECT * FROM review_event WHERE analysis_id = ? ORDER BY version"
    return [_review(row) for row in connection.execute(query, (analysis_id,))]


def _review(row: sqlite3.Row) -> Review:
    return Review(
        event_id=row["event_id"],
        analysis_id=row["analysis_id"],
        version=row["version"],
        reviewer=row["reviewer"],
        verdict=Verdict(row["verdict"]),
        reason=row["reason"],
        score_visible=bool(row["score_visible"]),
        idempotency_key=row["idempotency_key"],
        created_at=row["created_at"],
    )


_START: Final = bytes(32)  # what the first decision seals


def _seal(previous: bytes, content: dict[str, str | int]) -> bytes:
    """Return SHA-256(previous seal, content). The content is JSON in ASCII, without spaces, in order."""
    text = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return sha256(previous + text.encode()).digest()


def seals(connection: sqlite3.Connection) -> list[str]:
    """Walk through every decision and return its seal. One that was edited or removed stops the walk.

    Whoever can write in the file can also seal everything again, or remove the last decisions. Only
    a seal that was kept somewhere else shows that.
    """
    found, previous = list[str](), _START
    for place, row in enumerate(connection.execute("SELECT * FROM review_event ORDER BY event_id"), start=1):
        content = {name: value for name, value in dict(row).items() if name not in {"prev_hash", "hash"}}
        seal = _seal(previous, content)
        if (row["event_id"], row["prev_hash"], row["hash"]) != (place, previous, seal):
            raise StoreError(f"decision {row['event_id']} is not the one that was sealed")
        found.append(seal.hex())
        previous = seal
    return found
