"""Which targets share a stretch of time, and which ones share their luck."""

from typing import Final

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.datasets import World
from graphsentinel.contracts.events import EventLog, Truth

DAY: Final = 1440


def stretches(world: World, targets: Ints) -> Ints:
    """Number the step of each target or, when time goes by the minute, its day."""
    time = world.time[targets]
    return time // DAY if isinstance(world, EventLog) else time


def blocks(world: World, targets: Ints, truth: Truth | None) -> Ints:
    """Name what is drawn again as a whole when an interval is computed.

    Transactions of one step rise and fall together. Among accounts, the operations of a laundering
    scheme do, and otherwise those of the account that pays.
    """
    if not isinstance(world, EventLog):
        return stretches(world, targets)
    block = world.payer.copy()
    if truth is not None:
        block[truth.attempts.event] = world.accounts + truth.attempts.attempt
    return block[targets]
