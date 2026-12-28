"""The signals of every account at once. The place in each array is the number of the account."""

from dataclasses import dataclass

import numpy as np

from graphsentinel.contracts.arrays import Floats, Ints, Mask
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.signals import RiskSettings, ScoredEvents
from graphsentinel.signals.risk import Belief


@dataclass(frozen=True, slots=True)
class AccountRisks:
    """What `account_risk` says of each account, without repeating a search for every one."""

    belief: Belief
    events: Ints

    @property
    def risk(self) -> Floats:
        return self.belief.risk

    def interval(self) -> tuple[Floats, Floats]:
        """Return the lower and the upper limits. They cost much more than the risks."""
        return self.belief.interval()


def account_risks(scored: ScoredEvents, accounts: int, now: int, settings: RiskSettings) -> AccountRisks:
    account, event = _taken_part(scored, now)
    order = np.lexsort((event, account))
    account, event = account[order], event[order]
    following = np.searchsorted(account, account, side="right") - np.arange(len(account))
    kept = following <= settings.last_events
    account, event = account[kept], event[kept]
    weight = 0.5 ** ((now - scored.minute[event]) / settings.half_life_minutes)
    total = np.bincount(account, weight, accounts)
    risky = np.bincount(account, weight * scored.probability[event], accounts)
    return AccountRisks(Belief.after(total, risky, settings), np.bincount(account, minlength=accounts))


def highest(scored: ScoredEvents, accounts: int, now: int, prior_risk: float) -> Floats:
    """Return the largest risk among the operations of each account, or the prior if it has none."""
    account, event = _taken_part(scored, now)
    found = np.full(accounts, -1.0)
    np.maximum.at(found, account, scored.probability[event])
    return np.where(found < 0, prior_risk, found)


def latest(scored: ScoredEvents, accounts: int, now: int, prior_risk: float) -> Floats:
    """Return the risk of the last operation of each account, or the prior if it has none."""
    account, event = _taken_part(scored, now)
    last = np.full(accounts, -1, dtype=np.int64)
    np.maximum.at(last, account, event)
    return np.append(scored.probability, prior_risk)[last]


def fell_before(log: EventLog, now: int, label_delay: int) -> Mask:
    """Tell which accounts took part in laundering that was already known at `now`."""
    past = np.arange(np.searchsorted(log.time, now), dtype=np.int64)
    known, illicit = log.labels.select(past, now - label_delay)
    found = np.zeros(log.accounts, dtype=np.bool_)
    found[log.payer[known[illicit]]] = True
    found[log.payee[known[illicit]]] = True
    return found


def _taken_part(scored: ScoredEvents, now: int) -> tuple[Ints, Ints]:
    """Pair every account with its operations before `now`. A transfer to itself is only one."""
    past = np.flatnonzero(scored.minute < now)
    crossed = past[scored.payer[past] != scored.payee[past]]
    return np.concatenate([scored.payer[past], scored.payee[crossed]]), np.concatenate([past, crossed])
