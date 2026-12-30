"""Every account at once, against `account_risk` and against rules written as loops."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.events import EventLog, Vocabulary
from graphsentinel.contracts.labels import Labels
from graphsentinel.contracts.signals import RiskSettings, ScoredEvents
from graphsentinel.signals.accounts import account_risks, fell_before, highest, latest
from graphsentinel.signals.risk import account_risk
from tests.unit.signals.worlds import ACCOUNTS, scored_events


@settings(deadline=None)
@given(
    scored_events(),
    st.integers(-5, 60),
    st.floats(0.5, 100),
    st.floats(0.01, 50),
    st.floats(1e-4, 0.9999),
    st.integers(1, 6),
)
def test_every_account_at_once_is_the_same_as_one_by_one(
    scored: ScoredEvents, now: int, half_life: float, prior_events: float, prior_risk: float, last: int
) -> None:
    settings = RiskSettings(
        half_life_minutes=half_life, prior_events=prior_events, prior_risk=prior_risk, last_events=last
    )
    found = account_risks(scored, ACCOUNTS, now, settings)
    low, high = found.interval()
    assert len(found.risk) == len(found.events) == ACCOUNTS
    for account in range(ACCOUNTS):
        one = account_risk(scored, account, now, settings)
        assert found.events[account] == one.events
        assert found.risk[account] == pytest.approx(one.risk, rel=1e-12)
        assert (low[account], high[account]) == pytest.approx(one.interval, rel=1e-9, abs=1e-12)


@settings(deadline=None)
@given(scored_events(), st.integers(-5, 60))
def test_the_simple_rules_read_the_same_past(scored: ScoredEvents, now: int) -> None:
    largest, last = highest(scored, ACCOUNTS, now, 0.25), latest(scored, ACCOUNTS, now, 0.25)
    for account in range(ACCOUNTS):
        past = [
            probability
            for minute, payer, payee, probability in zip(
                scored.minute, scored.payer, scored.payee, scored.probability, strict=True
            )
            if minute < now and account in {payer, payee}
        ]
        assert largest[account] == max(past, default=0.25)
        assert last[account] == (past[-1] if past else 0.25)


def log_of(minute: Ints, payer: Ints, payee: Ints, illicit: list[bool | None]) -> EventLog:
    zeros = np.zeros(len(minute), dtype=np.int64)
    return EventLog(
        time=minute,
        payer=payer,
        payee=payee,
        usd_cents=zeros + 100,
        currency_paid=zeros + 1,
        currency_received=zeros + 1,
        payment_format=zeros + 1,
        labels=Labels.from_optional(illicit, minute),
        accounts=ACCOUNTS,
        vocabulary=Vocabulary(currencies=(), payment_formats=()),
    )


def test_an_account_fell_before_only_if_it_was_already_known() -> None:
    log = log_of(
        np.array([10, 20, 30, 40, 50]),
        np.array([0, 1, 2, 3, 0]),
        np.array([0, 2, 3, 4, 5]),
        [False, True, None, True, True],
    )
    # At 50 only what happened before 40 has a class, and the unknown one accuses nobody.
    assert np.flatnonzero(fell_before(log, 50, label_delay=10)).tolist() == [1, 2]
    assert np.flatnonzero(fell_before(log, 50, label_delay=0)).tolist() == [1, 2, 3, 4]
    assert np.flatnonzero(fell_before(log, 51, label_delay=0)).tolist() == [0, 1, 2, 3, 4, 5]
    assert not fell_before(log, 0, label_delay=0).any()
