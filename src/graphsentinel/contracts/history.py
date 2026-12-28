"""The past as seen from one decision: the only door from the models to the stored operations."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, Self


class Direction(StrEnum):
    SENT = "sent"
    RECEIVED = "received"


@dataclass(frozen=True, slots=True)
class PastEvent:
    """An earlier operation of an account, seen from that account."""

    event: int  # position in the log, or arrival number in the service
    minute: int
    counterparty: int
    direction: Direction
    usd_cents: int
    currency_received: int
    payment_format: int


@dataclass(frozen=True, slots=True)
class Activity:
    """What an account did in one direction during a stretch of time."""

    events: int
    usd_cents: int
    counterparties: int


class HistoryView(Protocol):
    """Operations with a minute strictly before `cut`, among those that had already arrived.

    Implementations never return anything else, and never the operation that is
    being scored. Transfers from an account to itself count in `last`,
    `activity` and `pair_events`, and never appear in `recent`.
    """

    @property
    def cut(self) -> int: ...

    def recent(self, account: int, limit: int) -> Sequence[PastEvent]:
        """Return up to `limit` events, the latest first; ties follow the canonical order backwards."""
        ...

    def last(self, account: int, direction: Direction) -> PastEvent | None: ...

    def activity(self, account: int, direction: Direction, minutes: int) -> Activity:
        """Summarise the events with `cut - minutes <= minute < cut`."""
        ...

    def pair_events(self, payer: int, payee: int, minutes: int) -> int: ...

    def without(self, events: frozenset[int]) -> Self:
        """Return the same view as if `events` had never happened. Explanations are built on this."""
        ...
