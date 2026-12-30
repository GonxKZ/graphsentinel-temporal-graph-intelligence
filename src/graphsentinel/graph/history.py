"""The history columns for many operations at once. Must agree with `HistoryColumns.row`, column by column."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Self

import numpy as np

from graphsentinel.contracts.arrays import Columns, Floats, Ints, Mask
from graphsentinel.contracts.events import EventLog
from graphsentinel.graph.columns import HistoryColumns


@dataclass(frozen=True, slots=True)
class _Side:
    """The events of every account in one direction, sorted by account and then by canonical order.

    An instant of an account is a single number, `account * span + minute`, so
    that one binary search counts the events of many accounts at once.
    """

    span: int
    key: Ints  # increasing
    event: Ints
    cents: Ints  # running total with a zero in front
    leaves: Mapping[int, Ints]  # by window, increasing: when each event stops counting for its counterparty

    @classmethod
    def build(
        cls, account: Ints, other: Ints, minute: Ints, cents: Ints, span: int, windows: Sequence[int]
    ) -> Self:
        order = np.argsort(account, kind="stable")
        # A counterparty counts through its latest event: until the next one between both, or until it is old.
        pair = np.lexsort((other, account))
        again = (account[pair][1:] == account[pair][:-1]) & (other[pair][1:] == other[pair][:-1])
        following = np.full(len(account), span - 1, dtype=np.int64)
        following[pair[:-1][again]] = minute[pair[1:][again]]
        return cls(
            span,
            account[order] * span + minute[order],
            order,
            np.concatenate([[0], np.cumsum(np.maximum(cents[order], 0))]),
            {w: np.sort(account * span + np.minimum(following, minute + w)) for w in windows},
        )

    def until(self, account: Ints, minute: Ints | int) -> Ints:
        """Count the events of each account strictly before `minute`, plus those of smaller accounts."""
        return np.searchsorted(self.key, account * self.span + np.maximum(minute, 0), side="left")

    def gone(self, account: Ints, cut: Ints, window: int) -> Ints:
        """Count the events that no longer bring their counterparty, plus those of smaller accounts."""
        return np.searchsorted(self.leaves[window], account * self.span + cut, side="left")


@dataclass(frozen=True, slots=True)
class _Asked:
    """One account for each target, in the order of the index: near questions then read near memory."""

    account: Ints
    cut: Ints
    target: Ints
    cents: Ints  # of the target
    wait: Ints  # minutes from the target to its cut
    pair_events: Mapping[int, Ints]  # by window, and with the target when it is in its own window


def history_table(log: EventLog, targets: Ints, columns: HistoryColumns, cut: Ints) -> Columns:
    """Return one row per target, with what happened strictly before its cut and without the target.

    `graphsentinel.graph.cache` keeps what this function returns: over millions of events it takes minutes.
    """
    table = np.empty((len(targets), len(columns.names)), dtype=np.float32)
    cents, transfer = log.usd_cents[targets], log.payer[targets] == log.payee[targets]
    codes = (log.currency_paid, log.currency_received, log.payment_format)
    for place, own in enumerate((_log_usd(cents), *(code[targets] for code in codes), transfer)):
        table[:, place] = own
    if not columns.history or not len(targets):
        return table
    log, targets = _of_their_accounts(log, targets)
    origin = min(int(log.time[0]), int(cut.min()))
    minute, cut = log.time - origin, cut - origin
    span = max(int(minute[-1]), int(cut.max())) + max(columns.windows) + 2
    wait = cut - minute[targets]  # negative when the target falls in a stretch that is still open
    pair_events = _pair_events(log, minute, targets, cut, span, columns.windows)
    ends = (log.payer, log.payee)
    sides = [
        (own, _Side.build(own, other, minute, log.usd_cents, span, columns.windows))
        for own, other in (ends, ends[::-1])
    ]
    place = 5
    for account in (log.payer[targets], log.payee[targets]):
        order = np.argsort(account * span + cut, kind="stable")
        by_window = {window: count[order] for window, count in pair_events.items()}
        asked = _Asked(account[order], cut[order], targets[order], cents[order], wait[order], by_window)
        for own, side in sides:
            # At close the target itself is already in the past: it is one of the events of this side.
            mine = (asked.wait > 0) & (own[asked.target] == asked.account)
            for values in _past(log, minute, side, asked, mine, columns.windows):
                table[order, place] = values
                place += 1
    for window, count in pair_events.items():
        table[:, place] = count - ((wait > 0) & (wait <= window))
        place += 1
    return table


def _of_their_accounts(log: EventLog, targets: Ints) -> tuple[EventLog, Ints]:
    """Leave out the events between accounts that nobody asks about, unless they are few."""
    asked = np.zeros(log.accounts, dtype=np.bool_)
    asked[log.payer[targets]] = asked[log.payee[targets]] = True
    kept = np.flatnonzero(asked[log.payer] | asked[log.payee])
    if len(kept) > len(log) // 2:  # the copy would cost more than it saves
        return log, targets
    short = replace(
        log,
        time=log.time[kept],
        payer=log.payer[kept],
        payee=log.payee[kept],
        usd_cents=log.usd_cents[kept],
        currency_paid=log.currency_paid[kept],
        currency_received=log.currency_received[kept],
        payment_format=log.payment_format[kept],
        labels=log.labels.take(kept),
    )
    return short, np.searchsorted(kept, targets)


def _past(
    log: EventLog, minute: Ints, side: _Side, asked: _Asked, mine: Mask, windows: Sequence[int]
) -> Iterator[Floats | Ints]:
    """Give the columns of one side: the last event, and what there is in each window."""
    start, end = side.until(asked.account, 0), side.until(asked.account, asked.cut)
    last = _latest_other(side.event, start, end, np.where(mine, asked.target, -1))
    yield np.where(last >= 0, asked.cut - minute[last], np.nan)
    yield np.where(last >= 0, _log_usd(log.usd_cents[last]), np.nan)
    for window in windows:
        inside = mine & (asked.wait <= window)
        low = side.until(asked.account, asked.cut - window)
        yield end - low - inside
        yield _log_usd(side.cents[end] - side.cents[low] - np.where(inside, np.maximum(asked.cents, 0), 0))
        alone = inside & (asked.pair_events[window] == 1)  # nobody else brings that counterparty
        yield end - side.gone(asked.account, asked.cut, window) - alone


def _pair_events(
    log: EventLog, minute: Ints, targets: Ints, cut: Ints, span: int, windows: Sequence[int]
) -> dict[int, Ints]:
    """Count, by window, the operations with the payer and the payee of each target, itself included."""
    pair = np.unique(log.payer * log.accounts + log.payee, return_inverse=True)[1]
    key = np.sort(pair * span + minute)
    order = np.argsort(pair[targets] * span + cut, kind="stable")
    asked, until = pair[targets][order] * span, cut[order]
    end, found = np.searchsorted(key, asked + until, side="left"), dict[int, Ints]()
    for window in windows:
        found[window] = np.empty_like(end)
        low = np.searchsorted(key, asked + np.maximum(until - window, 0), side="left")
        found[window][order] = end - low
    return found


def _latest_other(event: Ints, start: Ints, end: Ints, own: Ints) -> Ints:
    """Return the last event before `end` that is not `own`, or -1."""
    latest = np.where(end > start, event[np.maximum(end - 1, 0)], -1)
    end = np.where((latest == own) & (latest >= 0), end - 1, end)
    return np.where(end > start, event[np.maximum(end - 1, 0)], -1)


def _log_usd(cents: Ints) -> Floats:
    return np.where(cents < 0, np.nan, np.log1p(np.maximum(cents, 0) / 100))
