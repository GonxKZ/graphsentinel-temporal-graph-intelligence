"""Operations between accounts, the kind of data that the service also receives."""

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from typing import Annotated, Final, Self

import numpy as np
from pydantic import Field

from graphsentinel.contracts.arrays import Ints, Mask
from graphsentinel.contracts.labels import Labels
from graphsentinel.contracts.timing import Strict

UNKNOWN: Final = 0  # every vocabulary keeps code 0 for values never seen in training


class Currency(Strict):
    """A currency and its fixed rate. Amounts are whole numbers of its smallest unit."""

    name: str
    minor_units: int = Field(gt=0)  # how many make one unit: 100 cents, or a million parts of a bitcoin
    # Cents of a dollar in each smallest unit; None when the rate is unknown.
    usd_cents: Annotated[float, Field(gt=0)] | None


class Vocabulary(Strict):
    """Currencies and payment formats that a model knows. Codes start at 1, in this order."""

    currencies: tuple[Currency, ...]
    payment_formats: tuple[str, ...]

    def currency(self, name: str) -> int:
        return _code([currency.name for currency in self.currencies], name)

    def payment_format(self, name: str) -> int:
        return _code(self.payment_formats, name)

    def usd_cents(self, amount: int, currency: str) -> int:
        """Convert an amount in smallest units, or return -1. Training and serving both use this rule."""
        code = self.currency(currency)
        rate = None if code == UNKNOWN else self.currencies[code - 1].usd_cents
        return -1 if rate is None else int(np.rint(amount * rate))


def _code(names: Sequence[str], name: str) -> int:
    return names.index(name) + 1 if name in names else UNKNOWN


@dataclass(frozen=True, slots=True)
class Operation:
    """One operation to score, with the same units and codes as `EventLog`."""

    minute: int
    payer: int
    payee: int
    usd_cents: int
    currency_paid: int
    currency_received: int
    payment_format: int


@dataclass(frozen=True, slots=True)
class EventLog:
    """Operations in canonical order: by minute and, inside a minute, by a hash of their content.

    An event is named by its position. The position inside a minute means
    nothing, so nothing may be learnt from it.
    """

    time: Ints  # minutes since 1970, UTC
    payer: Ints  # account index
    payee: Ints
    usd_cents: Ints  # -1 when the currency has no rate
    currency_paid: Ints  # codes of `vocabulary`
    currency_received: Ints
    payment_format: Ints
    labels: Labels
    accounts: int
    vocabulary: Vocabulary

    def __post_init__(self) -> None:
        for name in (*_PER_EVENT, "labels"):
            if len(getattr(self, name)) != len(self.time):
                raise ValueError(f"{name} does not have one value for each event")
        if np.any(np.diff(self.time) < 0):
            raise ValueError("events must be sorted by time")
        for name in ("payer", "payee"):
            account = getattr(self, name)
            if np.any((account < 0) | (account >= self.accounts)):
                raise ValueError(f"{name} names an account that is not one of the {self.accounts}")

    def __len__(self) -> int:
        return len(self.time)

    def before(self, instant: int) -> Self:
        end = int(np.searchsorted(self.time, instant, side="left"))
        columns = {name: getattr(self, name)[:end].copy() for name in _PER_EVENT}
        labels = self.labels.take(np.arange(end))
        return type(self)(**columns, labels=labels, accounts=self.accounts, vocabulary=self.vocabulary)

    def between(self, start: int, end: int) -> Ints:
        first, last = np.searchsorted(self.time, [start, end], side="left")
        return np.arange(first, last, dtype=np.int64)

    def with_labels(self, labels: Labels) -> Self:
        return replace(self, labels=labels)

    def operation(self, event: int) -> Operation:
        values = {
            ("minute" if name == "time" else name): int(getattr(self, name)[event]) for name in _PER_EVENT
        }
        return Operation(**values)

    @property
    def self_transfer(self) -> Mask:
        """Operations from an account to itself: part of its history, never an edge."""
        return self.payer == self.payee


@dataclass(frozen=True, slots=True)
class RawOperations:
    """Operations with their original names, in canonical order: what fills the history of the service."""

    tx_id: Sequence[str]
    minute: Ints
    payer_bank: Ints
    payer_number: Sequence[str]
    payee_bank: Ints
    payee_number: Sequence[str]
    amount_paid: Ints  # smallest units of the currency
    currency_paid: Sequence[str]
    amount_received: Ints
    currency_received: Sequence[str]
    payment_format: Sequence[str]


@dataclass(frozen=True, slots=True)
class Attempts:
    """Known laundering schemes. They also tell what has not happened yet."""

    event: Ints  # positions in the log
    attempt: Ints  # scheme of each of those events
    kind: tuple[str, ...]  # shape of each scheme

    def __post_init__(self) -> None:
        if len(self.event) != len(self.attempt):
            raise ValueError("every event needs its attempt")


@dataclass(frozen=True, slots=True)
class Truth:
    """What only the evaluation may read."""

    attempts: Attempts
    owner: Ints  # holder of each account


_PER_EVENT = tuple(f.name for f in fields(EventLog) if f.name not in {"labels", "accounts", "vocabulary"})
