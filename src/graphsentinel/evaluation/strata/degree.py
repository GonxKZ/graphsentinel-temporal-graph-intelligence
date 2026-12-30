"""How much the busiest account of an operation had already moved."""

from typing import Final

import numpy as np

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.events import EventLog
from graphsentinel.evaluation.strata import Scene, Stratum
from graphsentinel.evaluation.strata._counts import named, placed

STARTS: Final = (1, 10, 100, 1000)


def _split(log: EventLog, targets: Ints, _: Scene) -> Ints:
    """Count the operations of earlier minutes. One between an account and itself counts once."""
    minute = log.time - log.time[0]
    span = int(minute[-1]) + 1
    paid, received = (account * span + minute for account in (log.payer, log.payee))
    moved: Ints = np.sort(np.concatenate([paid, received[~log.self_transfer]]))

    def earlier(account: Ints) -> Ints:
        first = account[targets] * span
        end, start = (np.searchsorted(moved, one) for one in (first + minute[targets], first))
        return np.asarray(end - start, dtype=np.int64)

    return placed(np.maximum(earlier(log.payer), earlier(log.payee)), STARTS)


STRATUM = Stratum(_split, named(STARTS), EventLog)
