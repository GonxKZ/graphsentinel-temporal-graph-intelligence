"""The history port over the file of the service."""

import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Final

from graphsentinel.contracts.events import Vocabulary
from graphsentinel.contracts.history import Activity, Direction, PastEvent


def _both(query: str) -> dict[Direction, str]:
    """Ask the same about what an account sent and about what it received."""
    return {Direction.SENT: query, Direction.RECEIVED: query.replace("FROM sent", "FROM received")}


_RECENT: Final = """
SELECT * FROM movement
WHERE account_id = :account AND counterparty <> :account AND minute < :cut AND seq <= :graph_seq
  AND seq NOT IN (SELECT value FROM json_each(:hidden))
ORDER BY minute DESC, seq DESC LIMIT :limit
"""
_LAST: Final = _both("""
SELECT * FROM sent
WHERE account_id = :account AND minute < :cut AND seq <= :graph_seq
  AND seq NOT IN (SELECT value FROM json_each(:hidden))
ORDER BY minute DESC, seq DESC LIMIT 1
""")
# The sum of SQLite stops at 2^63, and an account can go past it. Its two halves cannot.
_ACTIVITY: Final = _both("""
SELECT count(*), count(DISTINCT counterparty), coalesce(sum(max(usd_cents, 0) >> 32), 0),
  coalesce(sum(max(usd_cents, 0) & 4294967295), 0) FROM sent
WHERE account_id = :account AND minute >= :since AND minute < :cut AND seq <= :graph_seq
  AND seq NOT IN (SELECT value FROM json_each(:hidden))
""")
_PAIR: Final = """
SELECT count(*) FROM sent
WHERE account_id = :payer AND counterparty = :payee AND minute >= :since AND minute < :cut
  AND seq <= :graph_seq AND seq NOT IN (SELECT value FROM json_each(:hidden))
"""


@dataclass(frozen=True, slots=True)
class SqliteHistory:
    """What happened before `cut`, among what had arrived until `graph_seq`.

    The file only grows, so with the same two numbers it gives the same answers
    for ever: that is how what an analysis saw is read again months later.
    """

    connection: sqlite3.Connection
    vocabulary: Vocabulary  # of the model that asks: the file keeps the names, not its codes
    cut: int
    graph_seq: int
    hidden: frozenset[int] = frozenset()

    def _ask(self, query: str, **values: int) -> sqlite3.Cursor:
        seen = {"cut": self.cut, "graph_seq": self.graph_seq, "hidden": json.dumps(sorted(self.hidden))}
        return self.connection.execute(query, {**seen, **values})

    def _told(self, row: sqlite3.Row) -> PastEvent:
        return PastEvent(
            event=row["seq"],
            minute=row["minute"],
            counterparty=row["counterparty"],
            direction=Direction(row["direction"]),
            usd_cents=row["usd_cents"],
            currency_received=self.vocabulary.currency(row["currency_received"]),
            payment_format=self.vocabulary.payment_format(row["payment_format"]),
        )

    def recent(self, account: int, limit: int) -> Sequence[PastEvent]:
        return [self._told(row) for row in self._ask(_RECENT, account=account, limit=limit)]

    def last(self, account: int, direction: Direction) -> PastEvent | None:
        row = self._ask(_LAST[direction], account=account).fetchone()
        return None if row is None else self._told(row)

    def activity(self, account: int, direction: Direction, minutes: int) -> Activity:
        since = self.cut - minutes
        found = self._ask(_ACTIVITY[direction], account=account, since=since).fetchone()
        events, counterparties, high, low = found
        return Activity(events, (high << 32) + low, counterparties)

    def pair_events(self, payer: int, payee: int, minutes: int) -> int:
        found = self._ask(_PAIR, payer=payer, payee=payee, since=self.cut - minutes).fetchone()
        return int(found[0])

    def without(self, events: frozenset[int]) -> "SqliteHistory":
        return replace(self, hidden=self.hidden | events)
