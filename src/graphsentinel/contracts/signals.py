"""Risk of accounts, relations and groups of operations, derived from scored operations."""

from dataclasses import dataclass

from pydantic import Field

from graphsentinel.contracts.arrays import Floats, Ints
from graphsentinel.contracts.timing import Strict


@dataclass(frozen=True, slots=True)
class ScoredEvents:
    """Operations with the probability that they had when they were analysed, in canonical order."""

    event: Ints
    minute: Ints
    payer: Ints
    payee: Ints
    usd_cents: Ints
    probability: Floats


class RiskSettings(Strict):
    """Constants of the derived signals, chosen on validation data and kept with the release."""

    half_life_minutes: float = Field(default=2 * 1440, gt=0)
    prior_events: float = Field(default=5, gt=0)  # how many average operations the prior is worth
    prior_risk: float = Field(default=0.001, gt=0, lt=1)
    last_events: int = Field(default=500, ge=1)  # per account, so that a very busy one stays cheap to serve
    group_threshold: float = Field(default=0.05, ge=0, le=1)  # operations below it do not join a group
    group_minutes: int = Field(default=7 * 1440, gt=0)


@dataclass(frozen=True, slots=True)
class AccountRisk:
    account: int
    risk: float
    interval: tuple[float, float]  # wide when the account has little history
    events: int


@dataclass(frozen=True, slots=True)
class RelationRisk:
    payer: int
    payee: int
    risk: float
    earlier_events: int


@dataclass(frozen=True, slots=True)
class SubgraphRisk:
    events: tuple[int, ...]
    accounts: tuple[int, ...]
    expected_illicit: float
    density: float
    first_minute: int
    last_minute: int
    usd_cents: int
