"""One account in ten is never seen in training, to measure what happens with new ones."""

import numpy as np

from graphsentinel.contracts.arrays import Ints, Mask
from graphsentinel.contracts.events import EventLog
from graphsentinel.evaluation.controls import Control
from graphsentinel.evaluation.controls._absent import without


def held_out(accounts: Ints) -> Mask:
    """Choose them by a hash of their number (SplitMix64): they are always the same ones."""
    mixed = accounts.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    for shift, factor in ((30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)):
        mixed = (mixed ^ (mixed >> np.uint64(shift))) * np.uint64(factor)
    return (mixed ^ (mixed >> np.uint64(31))) % np.uint64(10) == 0


def _apply(log: EventLog, _: int) -> EventLog:
    return without(log, held_out(log.payer) | held_out(log.payee))


CONTROL = Control(_apply, "training", EventLog)
