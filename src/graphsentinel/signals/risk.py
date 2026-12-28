"""Formulas that turn the scores of operations into the risk of accounts, relations and groups."""

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import beta

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.signals import (
    AccountRisk,
    RelationRisk,
    RiskSettings,
    ScoredEvents,
    SubgraphRisk,
)


def account_risk(scored: ScoredEvents, account: int, now: int, settings: RiskSettings) -> AccountRisk:
    """Average the risk of its operations: recent ones weigh more, and few of them count as the prior."""
    taken_part = (scored.payer == account) | (scored.payee == account)
    mine = np.flatnonzero(taken_part & (scored.minute < now))[-settings.last_events :]
    weight = 0.5 ** ((now - scored.minute[mine]) / settings.half_life_minutes)
    risky = float(weight @ scored.probability[mine])
    a = settings.prior_events * settings.prior_risk + risky
    b = settings.prior_events * (1 - settings.prior_risk) + float(weight.sum()) - risky
    # Plain Beta(a, b) quantiles leave the mean outside when a < 1, which is the usual case here.
    low, high = float(beta.ppf(0.05, a, b + 1)), float(beta.ppf(0.95, a + 1, b))
    return AccountRisk(account, a / (a + b), (low, high), len(mine))


def relation_risk(payer: AccountRisk, payee: AccountRisk, earlier_events: int) -> RelationRisk:
    """Most guilty pairs never traded before, so the risk has to come from both ends."""
    risk = 1 - (1 - payer.risk) * (1 - payee.risk)
    return RelationRisk(payer.account, payee.account, risk, earlier_events)


def risky_groups(scored: ScoredEvents, threshold: float) -> tuple[SubgraphRisk, ...]:
    """Join the operations above `threshold` that share an account. The caller chooses since when."""
    kept = np.flatnonzero(scored.probability >= threshold)
    if not len(kept):
        return ()
    ends = np.concatenate([scored.payer[kept], scored.payee[kept]])
    accounts, code = np.unique(ends, return_inverse=True)
    payer, payee = code[: len(kept)], code[len(kept) :]
    links = sparse.coo_array((np.ones(len(kept)), (payer, payee)), shape=(len(accounts), len(accounts)))
    count, group = connected_components(links, directed=False)
    found = [_group(scored, kept[group[payer] == number]) for number in range(count)]
    return tuple(sorted(found, key=lambda one: -one.expected_illicit))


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
