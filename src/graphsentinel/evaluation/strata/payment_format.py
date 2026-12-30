"""ACH, which carries almost all the known laundering, and the other formats."""

import numpy as np

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.events import UNKNOWN, EventLog
from graphsentinel.evaluation.strata import Scene, Stratum


def _split(log: EventLog, targets: Ints, _: Scene) -> Ints:
    ach, used = log.vocabulary.payment_format("ACH"), log.payment_format[targets]
    return np.where((used == ach) & (used != UNKNOWN), 0, 1).astype(np.int64)


STRATUM = Stratum(_split, ("ACH", "other"), EventLog)
