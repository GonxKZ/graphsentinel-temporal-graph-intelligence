"""The history columns: one definition for training, for the service and for the explanations."""

import math
from dataclasses import dataclass
from typing import Final

from graphsentinel.contracts.events import Operation
from graphsentinel.contracts.history import Direction, HistoryView

DAY: Final = 1440
WEEK: Final = 7 * DAY


@dataclass(frozen=True, slots=True)
class HistoryColumns:
    """Names, order and meaning of the columns for a set of windows, in minutes."""

    windows: tuple[int, ...] = (DAY, WEEK)
    history: bool = True  # without it only what the operation says about itself is left

    def __post_init__(self) -> None:
        if not self.windows or min(self.windows) <= 0 or len(set(self.windows)) < len(self.windows):
            raise ValueError(
                f"every window needs a length of its own, in minutes, and they are {self.windows}"
            )

    @property
    def names(self) -> tuple[str, ...]:
        found = [
            "usd",
            "currency_paid",
            "currency_received",
            "payment_format",
            "self_transfer",
        ]
        if not self.history:
            return tuple(found)
        for role in ("payer", "payee"):
            for direction in Direction:
                prefix = f"{role}_{direction.value}"
                found += [f"{prefix}_minutes_since_last", f"{prefix}_last_usd"]
                for window in self.windows:
                    found += [f"{prefix}_{what}_{window}m" for what in ("events", "usd", "counterparties")]
        return (*found, *(f"pair_events_{window}m" for window in self.windows))

    def row(self, operation: Operation, view: HistoryView) -> list[float]:
        """Read one row through the port. The vectorised version has to give the same numbers."""
        values: list[float] = [
            log_usd(operation.usd_cents),
            operation.currency_paid,
            operation.currency_received,
            operation.payment_format,
            operation.payer == operation.payee,
        ]
        if not self.history:
            return values
        for account in (operation.payer, operation.payee):
            for direction in Direction:
                last = view.last(account, direction)
                values += (
                    [math.nan, math.nan]
                    if last is None
                    else [view.cut - last.minute, log_usd(last.usd_cents)]
                )
                for window in self.windows:
                    past = view.activity(account, direction, window)
                    values += [
                        past.events,
                        log_usd(past.usd_cents),
                        past.counterparties,
                    ]
        return [
            *values,
            *(view.pair_events(operation.payer, operation.payee, window) for window in self.windows),
        ]


def log_usd(cents: int) -> float:
    """Amounts span eight orders of magnitude. A negative amount means that the rate is unknown."""
    return math.nan if cents < 0 else math.log1p(cents / 100)
