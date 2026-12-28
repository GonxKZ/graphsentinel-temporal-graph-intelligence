"""The risk of accounts, relations and groups, against values worked out by hand."""

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from graphsentinel.contracts.signals import AccountRisk, RiskSettings, ScoredEvents
from graphsentinel.signals.risk import account_risk, relation_risk, risky_groups

SETTINGS = RiskSettings(half_life_minutes=100, prior_events=2, prior_risk=0.1)


def scored(*rows: tuple[int, int, int, int, float]) -> ScoredEvents:
    """Each row: minute, payer, payee, cents and probability."""
    minute, payer, payee, cents = np.array([row[:4] for row in rows], dtype=np.int64).reshape(-1, 4).T
    probability = np.array([row[4] for row in rows], dtype=np.float64)
    return ScoredEvents(np.arange(len(rows)) + 10, minute, payer, payee, cents, probability)


def test_an_account_averages_its_operations_and_the_old_ones_weigh_less() -> None:
    events = scored((100, 0, 1, 1, 0.5), (200, 2, 0, 1, 0.9), (200, 1, 2, 1, 1.0))
    found = account_risk(events, 0, now=200, settings=SETTINGS)
    assert found.events == 1  # what happens in that very minute is not earlier
    assert found.risk == pytest.approx((2 * 0.1 + 0.5 * 0.5) / (2 + 0.5))  # one half-life ago
    later = account_risk(events, 0, now=300, settings=SETTINGS)
    assert later.events == 2
    assert later.risk == pytest.approx((2 * 0.1 + 0.25 * 0.5 + 0.5 * 0.9) / (2 + 0.25 + 0.5))


def test_only_the_last_events_count() -> None:
    events = scored(*((minute, 0, 1, 1, 1.0) for minute in range(5)), (5, 0, 1, 1, 0.0))
    settings = SETTINGS.model_copy(update={"last_events": 1})
    found = account_risk(events, 0, now=6, settings=settings)
    assert found.events == 1
    assert found.risk < 0.1


def test_an_account_without_operations_has_the_prior() -> None:
    found = account_risk(scored((1, 0, 1, 1, 0.9)), 7, now=10, settings=SETTINGS)
    assert (found.risk, found.events) == (pytest.approx(0.1), 0)
    assert found.interval[0] < 0.01 < 0.5 < found.interval[1]


@given(
    st.lists(st.tuples(st.integers(0, 5000), st.floats(0, 1)), max_size=40),
    st.floats(1e-4, 0.9999),
    st.floats(0.01, 50),
)
@example(events=[], prior_risk=0.001, prior_events=5)  # the plain quantiles leave the risk above both
@example(events=[], prior_risk=0.999, prior_events=1)  # and here below both
def test_the_interval_always_holds_the_risk(
    events: list[tuple[int, float]], prior_risk: float, prior_events: float
) -> None:
    rows = [(minute, 0, 1, 1, probability) for minute, probability in sorted(events)]
    settings = RiskSettings(prior_events=prior_events, prior_risk=prior_risk)
    found = account_risk(scored(*rows), 0, now=5001, settings=settings)
    assert 0 <= found.interval[0] <= found.risk <= found.interval[1] <= 1


def test_a_relation_is_as_risky_as_its_two_ends_together() -> None:
    payer, payee = AccountRisk(3, 0.5, (0, 1), 4), AccountRisk(8, 0.2, (0, 1), 9)
    found = relation_risk(payer, payee, earlier_events=2)
    assert (found.payer, found.payee, found.earlier_events) == (3, 8, 2)
    assert found.risk == pytest.approx(1 - 0.5 * 0.8)


def test_risky_operations_that_share_an_account_form_a_group() -> None:
    events = scored(
        (1, 0, 1, 100, 0.6),
        (2, 1, 2, -1, 0.5),  # without a rate: it adds nothing to the amount
        (3, 2, 3, 900, 0.01),  # under the threshold: it does not join 3 to the rest
        (4, 5, 6, 300, 0.9),
        (5, 6, 6, 50, 0.7),
    )
    first, second = risky_groups(events, 0.05)
    assert (first.events, first.accounts) == ((13, 14), (5, 6))
    assert first.expected_illicit == pytest.approx(1.6)
    assert (second.events, second.accounts) == ((10, 11), (0, 1, 2))
    assert (second.first_minute, second.last_minute, second.usd_cents) == (1, 2, 100)
    assert second.density == pytest.approx(0.55)


def test_without_risky_operations_there_are_no_groups() -> None:
    assert risky_groups(scored((1, 0, 1, 100, 0.01)), 0.05) == ()
