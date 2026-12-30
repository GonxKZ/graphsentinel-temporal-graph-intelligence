"""The neighbourhood that a network reads for each decision, as a tree of earlier events."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.history import Direction, HistoryView, PastEvent

type Pick = Literal["latest", "uniform"]


@dataclass(frozen=True, slots=True)
class EventTree:
    """Copies of accounts joined by earlier events. Each root has its own tree, cut at its own instant.

    Link `i` brings the copy `roots + i`. Nothing here depends on the log, so the
    service can build the same object from the stored history.
    """

    roots: int
    account: Tensor  # [roots + links]
    parent: Tensor  # [links] copy that receives the message
    event: Tensor  # [links]
    outgoing: Tensor  # [links] the parent was the payer
    age: Tensor  # [links] minutes from the event to the cut of its root
    usd_cents: Tensor  # [links]
    currency: Tensor  # [links] the one received
    payment_format: Tensor  # [links]


class TemporalIndex:
    """Finds the latest events of many accounts at once. The same code runs on the CPU and on the GPU."""

    def __init__(self, log: EventLog, device: torch.device | str = "cpu") -> None:
        kept = torch.as_tensor(~log.self_transfer).nonzero().squeeze(1)
        payer, payee, time = (torch.as_tensor(a)[kept].to(device) for a in (log.payer, log.payee, log.time))
        self._log = [
            torch.as_tensor(a).to(device) for a in (log.usd_cents, log.currency_received, log.payment_format)
        ]
        self._origin, last = (int(log.time[0]), int(log.time[-1])) if len(log) else (0, 0)
        self._span = last - self._origin + 2
        # Both ends of an event stay together, so ties are broken as in the service: by position, backwards.
        account = torch.stack([payer, payee], 1).flatten()
        order = torch.argsort(account, stable=True)
        self._other = torch.stack([payee, payer], 1).flatten()[order]
        self._event = kept.to(device).repeat_interleave(2)[order]
        self._time = time.repeat_interleave(2)[order] - self._origin
        self._outgoing = (order % 2) == 0
        self._key = account[order] * self._span + self._time
        self._start = torch.searchsorted(account[order], torch.arange(log.accounts, device=order.device))

    def tree(
        self,
        accounts: Tensor,
        cut: Tensor,
        fanouts: Sequence[int],
        pick: Pick = "latest",
        generator: torch.Generator | None = None,
    ) -> EventTree:
        copies, parents, places, ages = (
            [accounts],
            list[Tensor](),
            list[Tensor](),
            list[Tensor](),
        )
        front, base = (accounts, cut - self._origin), 0
        for fanout in fanouts:
            row, place = self._hop(*front, fanout, pick, generator)
            parents.append(base + row)
            places.append(place)
            ages.append(front[1][row] - self._time[place])
            base += len(front[0])
            front = (self._other[place], front[1][row])
            copies.append(front[0])
        place = torch.cat(places)
        event = self._event[place]
        return EventTree(
            len(accounts),
            torch.cat(copies),
            torch.cat(parents),
            event,
            self._outgoing[place],
            torch.cat(ages),
            *(values[event] for values in self._log),
        )

    def _hop(
        self,
        account: Tensor,
        cut: Tensor,
        limit: int,
        pick: Pick,
        generator: torch.Generator | None,
    ) -> tuple[Tensor, Tensor]:
        """Return up to `limit` places per account, always before its cut and from the latest backwards."""
        first = self._start[account]
        until = cut.clamp(0, self._span - 1)  # a later instant would run into the next account
        found = torch.searchsorted(self._key, account * self._span + until) - first
        step = torch.arange(limit, device=account.device).expand(len(account), limit)
        back = step
        if pick == "uniform":  # systematic sampling: every event is chosen with probability limit / found
            shift = torch.rand(
                len(account),
                1,
                device=account.device,
                dtype=torch.float64,
                generator=generator,
            )
            spread = ((step + shift) * found[:, None] / limit).floor().long()
            spread = spread.minimum(found[:, None] - 1)  # rounding could reach the first event not yet seen
            back = torch.where(found[:, None] > limit, spread, step)
        valid = step < found[:, None]
        row = torch.arange(len(account), device=account.device)[:, None].expand_as(step)
        return row[valid], (first[:, None] + found[:, None] - 1 - back)[valid]


def tree_from_view(accounts: Sequence[int], view: HistoryView, fanouts: Sequence[int]) -> EventTree:
    """Build the tree of one decision from the stored history. Must equal `TemporalIndex.tree`."""
    copies, parents, links = list(accounts), list[int](), list[PastEvent]()
    front, base = list(accounts), 0
    for fanout in fanouts:
        found = [(base + row, past) for row, one in enumerate(front) for past in view.recent(one, fanout)]
        base += len(front)
        front = [past.counterparty for _, past in found]
        copies += front
        parents += [parent for parent, _ in found]
        links += [past for _, past in found]
    return EventTree(
        len(accounts),
        torch.tensor(copies),
        torch.tensor(parents, dtype=torch.long),
        torch.tensor([past.event for past in links], dtype=torch.long),
        torch.tensor([past.direction is Direction.SENT for past in links], dtype=torch.bool),
        torch.tensor([view.cut - past.minute for past in links], dtype=torch.long),
        torch.tensor([past.usd_cents for past in links], dtype=torch.long),
        torch.tensor([past.currency_received for past in links], dtype=torch.long),
        torch.tensor([past.payment_format for past in links], dtype=torch.long),
    )
