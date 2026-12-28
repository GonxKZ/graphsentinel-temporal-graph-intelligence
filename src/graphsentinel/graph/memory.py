"""The history port over arrays: short and obvious, it is the reference for the other implementations."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Self

import numpy as np

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.history import Activity, Direction, PastEvent


@dataclass(frozen=True, slots=True)
class AccountIndex:
    """Positions of the events of each account, in canonical order."""

    log: EventLog
    sent: tuple[Ints, ...]
    received: tuple[Ints, ...]

    @classmethod
    def build(cls, log: EventLog) -> Self:
        def group(accounts: Ints) -> tuple[Ints, ...]:
            order = np.argsort(accounts, kind="stable")
            ends = np.cumsum(np.bincount(accounts, minlength=log.accounts))
            return tuple(np.split(order, ends[:-1]))

        return cls(log, group(log.payer), group(log.payee))

    def view(self, cut: int, hidden: frozenset[int] = frozenset()) -> "MemoryHistory":
        return MemoryHistory(self, cut, hidden)


@dataclass(frozen=True, slots=True)
class MemoryHistory:
    index: AccountIndex
    cut: int
    hidden: frozenset[int]

    def _events(self, account: int, direction: Direction, since: int | None = None) -> Ints:
        events = (self.index.sent if direction is Direction.SENT else self.index.received)[account]
        minute = self.index.log.time[events]
        first = 0 if since is None else int(np.searchsorted(minute, since, side="left"))
        found = events[first : int(np.searchsorted(minute, self.cut, side="left"))]
        return found[~np.isin(found, list(self.hidden))] if self.hidden else found

    def _seen_from(self, account: int, event: int, direction: Direction) -> PastEvent:
        log = self.index.log
        other = log.payee if direction is Direction.SENT else log.payer
        return PastEvent(
            event=event,
            minute=int(log.time[event]),
            counterparty=int(other[event]),
            direction=direction,
            usd_cents=int(log.usd_cents[event]),
            currency_received=int(log.currency_received[event]),
            payment_format=int(log.payment_format[event]),
        )

    def recent(self, account: int, limit: int) -> Sequence[PastEvent]:
        loops = self.index.log.self_transfer
        found = [(int(e), d) for d in Direction for e in self._events(account, d) if not loops[e]]
        return [
            self._seen_from(account, event, direction)
            for event, direction in sorted(found, reverse=True)[:limit]
        ]

    def last(self, account: int, direction: Direction) -> PastEvent | None:
        events = self._events(account, direction)
        return self._seen_from(account, int(events[-1]), direction) if len(events) else None

    def activity(self, account: int, direction: Direction, minutes: int) -> Activity:
        log = self.index.log
        events = self._events(account, direction, self.cut - minutes)
        other = log.payee if direction is Direction.SENT else log.payer
        cents = log.usd_cents[events]
        return Activity(len(events), int(cents[cents > 0].sum()), len(np.unique(other[events])))

    def pair_events(self, payer: int, payee: int, minutes: int) -> int:
        events = self._events(payer, Direction.SENT, self.cut - minutes)
        return int(np.count_nonzero(self.index.log.payee[events] == payee))

    def without(self, events: frozenset[int]) -> "MemoryHistory":
        return replace(self, hidden=self.hidden | events)
