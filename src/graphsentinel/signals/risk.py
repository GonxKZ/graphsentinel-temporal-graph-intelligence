"""Formulas that turn the scores of operations into the risk of accounts, relations and groups."""

from dataclasses import dataclass, fields
from typing import Self

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import beta

from graphsentinel.contracts.arrays import Floats, Ints, Mask
from graphsentinel.contracts.signals import (
    AccountRisk,
    RelationRisk,
    RiskSettings,
    ScoredEvents,
    SubgraphRisk,
)


@dataclass(frozen=True, slots=True)
class Belief:
    """What is thought of one or more accounts: a beta distribution for each, prior included."""

    illicit: Floats  # weight of what speaks of laundering
    licit: Floats

    @classmethod
    def after(cls, weight: Floats, risky: Floats, settings: RiskSettings) -> Self:
        """Add the weight of the operations of each account, and the part of it that is at risk."""
        prior = settings.prior_events * settings.prior_risk
        return cls(prior + risky, settings.prior_events - prior + weight - risky)

    @property
    def risk(self) -> Floats:
        return self.illicit / (self.illicit + self.licit)

    def interval(self) -> tuple[Floats, Floats]:
        """Return the limits between which the risk lies nine times out of ten."""
        # Plain quantiles leave the mean outside when `illicit` < 1, which is the usual case here.
        return beta.ppf(0.05, self.illicit, self.licit + 1), beta.ppf(0.95, self.illicit + 1, self.licit)


def account_risk(scored: ScoredEvents, account: int, now: int, settings: RiskSettings) -> AccountRisk:
    """Average the risk of its operations: recent ones weigh more, and few of them count as the prior."""
    taken_part = (scored.payer == account) | (scored.payee == account)
    mine = np.flatnonzero(taken_part & (scored.minute < now))[-settings.last_events :]
    weight = 0.5 ** ((now - scored.minute[mine]) / settings.half_life_minutes)
    risky = weight @ scored.probability[mine]
    belief = Belief.after(weight.sum(keepdims=True), np.array([risky]), settings)
    low, high = belief.interval()
    return AccountRisk(account, float(belief.risk[0]), (float(low[0]), float(high[0])), len(mine))


def relation_risk(payer: AccountRisk, payee: AccountRisk, earlier_events: int) -> RelationRisk:
    """Most guilty pairs never traded before, so the risk has to come from both ends."""
    risk = 1 - (1 - payer.risk) * (1 - payee.risk)
    return RelationRisk(payer.account, payee.account, risk, earlier_events)


def groups_at(scored: ScoredEvents, now: int, settings: RiskSettings) -> tuple[SubgraphRisk, ...]:
    """Group the operations of the last days before `now`, and only those."""
    lately = (scored.minute >= now - settings.group_minutes) & (scored.minute < now)
    return risky_groups(only(scored, lately), settings.group_threshold)


def risky_groups(scored: ScoredEvents, threshold: float) -> tuple[SubgraphRisk, ...]:
    """Join the operations above `threshold` that share an account. The caller chooses since when."""
    kept = np.flatnonzero(scored.probability >= threshold)
    group = joined(scored.payer[kept], scored.payee[kept])
    order = np.argsort(group, kind="stable")
    insides = np.split(kept[order], np.cumsum(np.bincount(group))[:-1]) if len(kept) else []
    return tuple(
        sorted((_group(scored, inside) for inside in insides), key=lambda one: -one.expected_illicit)
    )


def joined(payer: Ints, payee: Ints) -> Ints:
    """Number the operations so that two get the same number if a chain of shared accounts joins them."""
    if not len(payer):
        return np.empty(0, dtype=np.int64)
    accounts, code = np.unique(np.concatenate([payer, payee]), return_inverse=True)
    first, second = code[: len(payer)], code[len(payer) :]
    links = sparse.coo_array((np.ones(len(payer)), (first, second)), shape=(len(accounts), len(accounts)))
    return connected_components(links, directed=False)[1][first].astype(np.int64)


def only(scored: ScoredEvents, chosen: Mask | Ints) -> ScoredEvents:
    return ScoredEvents(*(getattr(scored, column.name)[chosen] for column in fields(scored)))


def _group(scored: ScoredEvents, inside: Ints) -> SubgraphRisk:
    expected = float(scored.probability[inside].sum())
    accounts = np.unique(np.concatenate([scored.payer[inside], scored.payee[inside]]))
    return SubgraphRisk(
        events=tuple(scored.event[inside].tolist()),
        accounts=tuple(accounts.tolist()),
        expected_illicit=expected,
        density=expected / len(inside),
        first_minute=int(scored.minute[inside].min()),
        last_minute=int(scored.minute[inside].max()),
        usd_cents=int(np.maximum(scored.usd_cents[inside], 0).sum()),
    )
