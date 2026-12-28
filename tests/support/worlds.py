"""Small worlds with the cases that are easy to get wrong."""

from dataclasses import replace

import numpy as np

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.datasets import World
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.labels import Labels
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.contracts.transactions import TransactionGraph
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


def beyond(world: World, timing: Timing, target: int) -> World:
    """Return the world with everything that the decision on `target` may not see changed, or gone."""
    cut = int(timing.cuts(world.time[[target]])[0])
    if isinstance(world, EventLog):
        return _crowded(world, target, cut)
    if isinstance(world, TransactionGraph) and timing.moment is Moment.ARRIVAL:
        return _without_heirs(world, target)
    return world.before(cut + 1)


def _crowded(log: EventLog, target: int, cut: int) -> EventLog:
    """Move every event from the cut onwards to the cut itself, and to the accounts of the target.

    They stay as close as they can be without being visible: whoever looks at
    one minute too many finds thousands of large operations there.
    """
    later = log.time >= cut
    later[target] = False  # what the operation says about itself is known
    time = np.where(later, cut, log.time)
    time[target + 1 :] = np.maximum(time[target + 1 :], log.time[target])  # with snapshots it comes later
    return replace(
        log,
        time=time,
        payer=np.where(later, log.payer[target], log.payer),
        payee=np.where(later, log.payee[target], log.payee),
        usd_cents=np.where(later, 10**9, log.usd_cents),
        currency_received=np.where(later, 1 + log.currency_received % 3, log.currency_received),
        payment_format=np.where(later, 1 + log.payment_format % 4, log.payment_format),
    )


def _without_heirs(graph: TransactionGraph, target: int) -> TransactionGraph:
    """Change every transaction but the target and those it spends from, directly or not."""
    seen = {target}
    for spent, spender in zip(graph.spent[::-1].tolist(), graph.spender[::-1].tolist(), strict=True):
        if spender in seen:
            seen.add(spent)
    unseen = ~np.isin(np.arange(len(graph)), list(seen))
    noise = np.random.default_rng(0).normal(5, 1, graph.columns.shape).astype(np.float32)
    kept = ~unseen[graph.spender]
    return replace(
        graph,
        columns=np.where(unseen[:, None], noise, graph.columns),
        spent=graph.spent[kept],
        spender=graph.spender[kept],
    )


def poisoned(world: World, usable_before: int) -> World:
    """Lie about every class that may not be used: those still unknown and those known too late."""
    known, illicit = world.labels.select(np.arange(len(world)))
    classes = np.ones(len(world), dtype=np.bool_)  # behind an unknown class, always a guilty one
    classes[known] = illicit ^ (world.time[known] >= usable_before)
    labels = Labels.from_optional(classes.tolist(), world.time)  # both worlds know a class at once
    return world.with_labels(labels.hide(~world.labels.known()))
