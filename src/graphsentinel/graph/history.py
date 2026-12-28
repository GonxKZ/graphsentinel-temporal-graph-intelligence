"""The history columns for many operations at once. Must agree with `HistoryColumns.row`, column by column."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np

from graphsentinel.contracts.arrays import Columns, Floats, Ints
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

    def until(self, account: Ints, minute: Ints) -> Ints:
        """Count the events of each account strictly before `minute`, plus those of smaller accounts."""
        return np.searchsorted(self.key, account * self.span + np.maximum(minute, 0), side="left")

    def counterparties(self, account: Ints, start: Ints, cut: Ints, end: Ints, window: int) -> Ints:
        """Count the different ones in the window, from the events of the account up to the cut."""
        leaves = self.leaves[window]
        gone = np.searchsorted(leaves, account * self.span + cut, side="left")
        return (end - start) - (gone - np.searchsorted(leaves, account * self.span, side="left"))


def history_table(log: EventLog, targets: Ints, columns: HistoryColumns, cut: Ints) -> Columns:
    """Return one row per target, with what happened strictly before its cut and without the target."""
    if not len(targets):
        return np.empty((0, len(columns.names)), dtype=np.float32)
    origin = min(int(log.time[0]), int(cut.min()))
    minute, cut = log.time - origin, cut - origin
    span = max(int(minute[-1]), int(cut.max())) + max(columns.windows) + 2
    wait = cut - minute[targets]  # negative when the target falls in a stretch that is still open
    seen = wait > 0  # at close, the target itself is already in the past
    cents = log.usd_cents[targets]
    found: list[Floats] = [
        _log_usd(cents),
        log.currency_paid[targets].astype(np.float64),
        log.currency_received[targets].astype(np.float64),
        log.payment_format[targets].astype(np.float64),
        log.self_transfer[targets].astype(np.float64),
    ]
    pair = np.unique(log.payer * log.accounts + log.payee, return_inverse=True)[1]
    order = np.argsort(pair, kind="stable")
    pair_key, own_pair = pair[order] * span + minute[order], pair[targets] * span
    pair_events = {  # with the target, when it is in its own window
        w: np.searchsorted(pair_key, own_pair + cut, side="left")
        - np.searchsorted(pair_key, own_pair + np.maximum(cut - w, 0), side="left")
        for w in columns.windows
    }
    sides = [
        (own, _Side.build(own, other, minute, log.usd_cents, span, columns.windows))
        for own, other in ((log.payer, log.payee), (log.payee, log.payer))
    ]
    for account in (log.payer[targets], log.payee[targets]):
        for own, side in sides:
            mine = seen & (own[targets] == account)  # the target is one of the events of this side
            start, end = side.until(account, np.zeros_like(cut)), side.until(account, cut)
            last = _latest_other(side.event, start, end, np.where(mine, targets, -1))
            found.append(np.where(last >= 0, cut - minute[last], np.nan))
            found.append(np.where(last >= 0, _log_usd(log.usd_cents[last]), np.nan))
            for window in columns.windows:
                inside = mine & (wait <= window)
                low = side.until(account, cut - window)
                usd = side.cents[end] - side.cents[low] - np.where(inside, np.maximum(cents, 0), 0)
                distinct = side.counterparties(account, start, cut, end, window)
                alone = inside & (pair_events[window] == 1)  # nobody else brings that counterparty
                found.append((end - low - inside).astype(np.float64))
                found.append(_log_usd(usd))
                found.append((distinct - alone).astype(np.float64))
    found += [(count - (seen & (wait <= w))).astype(np.float64) for w, count in pair_events.items()]
    return np.stack(found, axis=1).astype(np.float32)


def _latest_other(event: Ints, start: Ints, end: Ints, own: Ints) -> Ints:
    """Return the last event before `end` that is not `own`, or -1."""
    latest = np.where(end > start, event[np.maximum(end - 1, 0)], -1)
    end = np.where((latest == own) & (latest >= 0), end - 1, end)
    return np.where(end > start, event[np.maximum(end - 1, 0)], -1)


def _log_usd(cents: Ints) -> Floats:
    return np.where(cents < 0, np.nan, np.log1p(np.maximum(cents, 0) / 100))
