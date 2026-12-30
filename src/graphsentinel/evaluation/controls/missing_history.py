"""One earlier operation in five never arrived when it had to be read."""

import numpy as np

from graphsentinel.contracts.events import EventLog
from graphsentinel.evaluation.controls import Control
from graphsentinel.evaluation.controls._absent import present, without


def _apply(log: EventLog, _: int) -> EventLog:
    """Lose the same operations whatever the seed, so that every seed scores the same targets."""
    return without(log, np.random.default_rng(0).random(len(log)) < 0.2)


CONTROL = Control(_apply, "scoring", EventLog, present)
