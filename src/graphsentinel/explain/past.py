"""The past of one decision, corrected in memory for the events that are taken out of it or changed.

Explaining a score asks for almost the same past a hundred times, and an account can have thousands
of events. Here each question reaches the stored history only once.
"""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from typing import Self

from graphsentinel.contracts.history import Activity, Direction, HistoryView, PastEvent

type _Ends = Mapping[tuple[int, Direction], tuple[PastEvent, ...]]  # each event is told by its two accounts


class _Stored:
    """The stored history, with the answers that it has already given."""

    def __init__(self, view: HistoryView) -> None:
        def last(account: int, direction: Direction, gone: frozenset[int]) -> PastEvent | None:
            return view.without(gone).last(account, direction)

        self.view = view
        self.recent = cache(view.recent)
        self.last = cache(last)
        self.activity = cache(view.activity)
        self.pair_events = cache(view.pair_events)


@dataclass(frozen=True, slots=True)
class EditedPast:
    """Answers what the stored history would, had the events that it knows been other ones, or none."""

    _stored: _Stored
    _was: _Ends  # the events that it knows, as they were stored
    _now: _Ends  # and as they are told here

    @classmethod
    def around(cls, view: HistoryView, accounts: Iterable[int], limit: int) -> Self:
        """Know the `limit` latest events of each account."""
        ends = defaultdict[tuple[int, Direction], dict[int, PastEvent]](dict)
        for account in accounts:
            for past in view.recent(account, limit):
                opposite = Direction.SENT if past.direction is Direction.RECEIVED else Direction.RECEIVED
                other = replace(past, counterparty=account, direction=opposite)
                ends[account, past.direction][past.event] = past
                ends[past.counterparty, opposite][past.event] = other
        told = {end: tuple(events.values()) for end, events in ends.items()}
        return cls(_Stored(view), told, told)

    @property
    def cut(self) -> int:
        return self._stored.view.cut

    @property
    def events(self) -> tuple[PastEvent, ...]:
        """The events that it knows, seen from who paid, in canonical order."""
        sent = [past for (_, side), told in self._now.items() if side is Direction.SENT for past in told]
        return tuple(sorted(sent, key=_canonical))

    def retold(self, change: Callable[[PastEvent], PastEvent]) -> Self:
        """Change the minute or the amount of the events that it knows. The cut stays after all of them."""
        return replace(self, _now={end: tuple(map(change, told)) for end, told in self._now.items()})

    def without(self, events: frozenset[int]) -> Self:
        unknown = events - {past.event for told in self._was.values() for past in told}
        stored = _Stored(self._stored.view.without(unknown)) if unknown else self._stored
        now = {end: tuple(one for one in told if one.event not in events) for end, told in self._now.items()}
        return replace(self, _stored=stored, _now=now)

    def recent(self, account: int, limit: int) -> Sequence[PastEvent]:
        was, now = (
            [*ends.get((account, Direction.SENT), ()), *ends.get((account, Direction.RECEIVED), ())]
            for ends in (self._was, self._now)
        )
        known = {past.event for past in was}
        rest = [past for past in self._stored.recent(account, limit + len(was)) if past.event not in known]
        return sorted([*rest, *now], key=_canonical, reverse=True)[:limit]

    def last(self, account: int, direction: Direction) -> PastEvent | None:
        known = {past.event for past in self._was.get((account, direction), ())}
        latest = max(self._now.get((account, direction), ()), key=_canonical, default=None)
        gone = frozenset[int]()
        while (found := self._stored.last(account, direction, gone)) is not None:
            if latest is not None and _canonical(latest) >= _canonical(found):
                break
            if found.event not in known:
                return found
            gone |= {found.event}
        return latest

    def activity(self, account: int, direction: Direction, minutes: int) -> Activity:
        stored = self._stored.activity(account, direction, minutes)
        was, now = self._lately(account, direction, minutes)
        before, after = ({past.counterparty for past in told} for told in (was, now))
        counterparties = stored.counterparties
        for other in before ^ after:
            pair = (account, other) if direction is Direction.SENT else (other, account)
            if self._stored.pair_events(*pair, minutes) == _with(was, other):  # no more than those known
                counterparties += 1 if other in after else -1
        return Activity(
            stored.events + len(now) - len(was),
            stored.usd_cents + _cents(now) - _cents(was),
            counterparties,
        )

    def pair_events(self, payer: int, payee: int, minutes: int) -> int:
        was, now = self._lately(payer, Direction.SENT, minutes)
        return self._stored.pair_events(payer, payee, minutes) + _with(now, payee) - _with(was, payee)

    def _lately(
        self, account: int, direction: Direction, minutes: int
    ) -> tuple[list[PastEvent], list[PastEvent]]:
        since = self.cut - minutes
        was, now = (ends.get((account, direction), ()) for ends in (self._was, self._now))
        return [past for past in was if past.minute >= since], [past for past in now if past.minute >= since]


def _canonical(past: PastEvent) -> tuple[int, int]:
    return past.minute, past.event


def _with(events: Iterable[PastEvent], counterparty: int) -> int:
    return sum(past.counterparty == counterparty for past in events)


def _cents(events: Iterable[PastEvent]) -> int:
    return sum(max(past.usd_cents, 0) for past in events)
