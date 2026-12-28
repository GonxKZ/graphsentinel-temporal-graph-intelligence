"""Synthetic operations and transactions, small enough for the tests and for the demonstration."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Final

import numpy as np

from graphsentinel.contracts.arrays import Ints, Mask
from graphsentinel.contracts.events import Attempts, Currency, EventLog, RawOperations, Truth, Vocabulary
from graphsentinel.contracts.labels import Labels
from graphsentinel.contracts.transactions import TransactionGraph

DAY: Final = 1440
START: Final = 1_700_000_000 // 60 // DAY * DAY
SHAPES: Final = (
    "fan_out",
    "fan_in",
    "cycle",
    "gather_scatter",
    "scatter_gather",
    "chain",
)
CURRENCIES: Final = (("A", 1.0), ("B", 2.0), ("C", 4.0))  # cents of a dollar in each smallest unit


@dataclass(frozen=True, slots=True)
class SyntheticEvents:
    log: EventLog
    truth: Truth
    amounts: Ints  # in smallest units of the currency paid
    trap: Mask  # payments made after the crime: a causal model cannot use them


def synthetic_events(
    seed: int, *, accounts: int = 2000, events: int = 20_000, days: int = 10
) -> SyntheticEvents:
    """Mix everyday operations with laundering schemes, each one followed by a payment that gives it away."""
    rng = np.random.default_rng(seed)
    span = days * DAY
    born = np.sort(np.where(rng.random(accounts) < 0.8, 0, rng.integers(0, span, accounts)))
    minute = np.sort(rng.integers(0, span, events))
    alive = np.searchsorted(born, minute, side="right")
    payer, payee = ((rng.random(events) ** 2 * alive).astype(np.int64) for _ in range(2))
    loop = rng.random(events) < 0.1
    payee[loop] = payer[loop]
    zeros = np.zeros(events, dtype=np.int64)
    # Columns: minute, payer, payee, cents, illicit, scheme (-1 for none) and whether it is the trap.
    rows = [np.column_stack([minute, payer, payee, _cents(rng, events), zeros, zeros - 1, zeros])]
    free = rng.permutation(np.arange(accounts // 2, accounts)).tolist()
    kinds: list[str] = []
    for shape in SHAPES * 7:
        members, free = free[:6], free[6:]
        if len(members) < 6:
            break
        first = max(int(born[members].max()), DAY)
        if first > span - 2100:
            continue
        now = int(rng.integers(first, span - 2000))
        for source, target in _edges(shape, members):
            now += int(rng.integers(1, 200))
            rows.append(np.array([[now, source, target, _cents(rng, 1)[0], 1, len(kinds), 0]]))
            later = now + int(rng.integers(1, 31))
            rows.append(np.array([[later, target, int(rng.integers(0, accounts // 4)), 1, 0, -1, 1]]))
        kinds.append(shape)
    table = np.concatenate(rows).astype(np.int64)
    table = table[rng.permutation(len(table))]  # stands for the hash that breaks ties in real data
    table = table[np.argsort(table[:, 0], kind="stable")]
    unknown = rng.random(accounts) < 0.3
    illicit = [None if unknown[row[1]] else bool(row[4]) for row in table]
    when = table[:, 0] + START
    currency = 1 + (table[:, 1] % 3)
    rate = np.array([rate for _, rate in CURRENCIES])[currency - 1]
    amounts = np.maximum(np.rint(table[:, 3] / rate), 1).astype(np.int64)
    log = EventLog(
        time=when,
        payer=table[:, 1],
        payee=table[:, 2],
        usd_cents=np.rint(amounts * rate).astype(np.int64),
        currency_paid=currency,
        currency_received=currency,
        payment_format=1 + (table[:, 3] % 4),
        labels=Labels.from_optional(illicit, when),
        accounts=accounts,
        vocabulary=Vocabulary(
            currencies=tuple(
                Currency(name=name, minor_units=100, usd_cents=rate) for name, rate in CURRENCIES
            ),
            payment_formats=("W", "X", "Y", "Z"),
        ),
    )
    laundering = np.flatnonzero(table[:, 5] >= 0)
    attempts = Attempts(laundering, table[laundering, 5], tuple(kinds))
    return SyntheticEvents(log, Truth(attempts, np.arange(accounts) // 2), amounts, table[:, 6] == 1)


def raw_operations(data: SyntheticEvents, chosen: Ints) -> RawOperations:
    """Give back the original names, as a sender would write them."""
    log = data.log
    currencies = [currency.name for currency in log.vocabulary.currencies]
    return RawOperations(
        tx_id=[f"synthetic-{event:06d}" for event in chosen.tolist()],
        minute=log.time[chosen],
        payer_bank=log.payer[chosen] % 7,
        payer_number=[f"S{account:06d}" for account in log.payer[chosen].tolist()],
        payee_bank=log.payee[chosen] % 7,
        payee_number=[f"S{account:06d}" for account in log.payee[chosen].tolist()],
        amount_paid=data.amounts[chosen],
        currency_paid=_names(log.currency_paid[chosen], currencies),
        amount_received=data.amounts[chosen],
        currency_received=_names(log.currency_received[chosen], currencies),
        payment_format=_names(log.payment_format[chosen], log.vocabulary.payment_formats),
    )


def _names(codes: Ints, names: Sequence[str]) -> list[str]:
    return [names[int(code) - 1] for code in codes.tolist()]


def _cents(rng: np.random.Generator, size: int) -> Ints:
    return np.round(rng.lognormal(5, 1.5, size) * 100).astype(np.int64)


def _edges(shape: str, s: list[int]) -> list[tuple[int, int]]:
    """Who pays whom among the six accounts of a scheme, in the order in which it happens."""
    match shape:
        case "fan_out":
            return [(s[0], other) for other in s[1:]]
        case "fan_in":
            return [(other, s[0]) for other in s[1:]]
        case "cycle":
            return [(s[i], s[(i + 1) % len(s)]) for i in range(len(s))]
        case "gather_scatter":
            return [(s[0], s[2]), (s[1], s[2]), (s[2], s[3]), (s[2], s[4])]
        case "scatter_gather":
            return [(s[0], s[1]), (s[0], s[2]), (s[1], s[3]), (s[2], s[3])]
        case _:
            return list(pairwise(s))


def synthetic_transactions(
    seed: int, *, steps: int = 12, size: int = 150, columns: int = 8
) -> TransactionGraph:
    """Each transaction spends from earlier ones of its step; being illicit is passed on along the edges."""
    rng = np.random.default_rng(seed)
    count = steps * size
    step = np.repeat(np.arange(1, steps + 1), size)
    spent, spender = [np.empty(0, dtype=np.int64)], [np.empty(0, dtype=np.int64)]
    illicit = rng.random(count) < 0.05
    for node in range(count):
        place = node % size
        parents = (
            np.unique(rng.integers(0, place, min(place, int(rng.integers(0, 4)))))
            if place
            else np.empty(0, np.int64)
        )
        parents = parents.astype(np.int64) + node - place
        illicit[node] |= bool(illicit[parents].any()) and bool(rng.random() < 0.6)
        spent.append(parents)
        spender.append(np.full(len(parents), node, dtype=np.int64))
    values = rng.standard_normal((count, columns))
    values[:, 0] += 1.5 * illicit
    known = rng.random(count) < 0.4
    classes = [bool(value) if seen else None for value, seen in zip(illicit, known, strict=True)]
    return TransactionGraph(
        time=step.astype(np.int64),
        columns=values.astype(np.float32),
        names=tuple(f"c{i}" for i in range(columns)),
        spent=np.concatenate(spent),
        spender=np.concatenate(spender),
        labels=Labels.from_optional(classes, step.astype(np.int64)),
    )
