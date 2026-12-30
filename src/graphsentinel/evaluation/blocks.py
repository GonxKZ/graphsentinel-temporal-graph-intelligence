"""Which targets share a stretch of time, and which ones share their luck."""

from datetime import date, timedelta
from typing import Final

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.datasets import World
from graphsentinel.contracts.events import EventLog, Truth
from graphsentinel.contracts.timing import Period

DAY: Final = 1440


def length(world: type[World]) -> int:
    """Return how long a stretch is: one step or, when time goes by the minute, one day."""
    return DAY if world is EventLog else 1


def stretches(world: World, targets: Ints) -> Ints:
    """Number the step or the day of each target."""
    return world.time[targets] // length(type(world))


def span(world: type[World], period: Period) -> str:
    """Tell which steps or which days a window scores."""
    first, last = (time // length(world) for time in (period.score_start, period.score_end - 1))
    if world is not EventLog:
        return f"step {first}" if first == last else f"steps {first} to {last}"
    start, end = (date(1970, 1, 1) + timedelta(days=day) for day in (first, last))
    return f"{start}" if first == last else f"{start} to {end}"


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
