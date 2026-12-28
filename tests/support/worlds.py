"""Small worlds with the cases that are easy to get wrong."""

from dataclasses import replace

import numpy as np

from graphsentinel.contracts.arrays import Ints, Mask
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.data.synthetic import DAY, synthetic_events

TIMINGS = {
    "arrival": Timing(),
    "hourly": Timing(snapshot=60),
    "daily": Timing(snapshot=DAY),
    "close": Timing(moment=Moment.CLOSE, delay=720),
    "late-close": Timing(moment=Moment.CLOSE, delay=2 * DAY),
}


def tangled_log(seed: int, *, accounts: int = 60) -> EventLog:
    """Few accounts, half-hour ties, transfers from an account to itself and amounts without a rate."""
    log = synthetic_events(seed, accounts=accounts, events=2500, days=6).log
    cents = np.where(np.arange(len(log)) % 11 == 0, -1, log.usd_cents)
    return replace(log, time=log.time // 30 * 30, usd_cents=cents)


def some_targets(log: EventLog, seed: int, count: int) -> Ints:
    return np.random.default_rng(seed).choice(len(log), count, replace=False).astype(np.int64)


def altered(log: EventLog, which: Mask) -> EventLog:
    """Change everything about some events but the instant: who, to whom, how much and how."""
    rng = np.random.default_rng(0)
    others = rng.integers(0, log.accounts, (2, len(log)))
    return replace(
        log,
        payer=np.where(which, others[0], log.payer),
        payee=np.where(which, others[1], log.payee),
        usd_cents=np.where(which, log.usd_cents * 100 + 7, log.usd_cents),
        currency_received=np.where(which, 1 + log.currency_received % 3, log.currency_received),
        payment_format=np.where(which, 1 + log.payment_format % 4, log.payment_format),
    )
