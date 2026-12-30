"""Groups of risky operations, against a search made by hand, and the stretch that they look at."""

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from graphsentinel.contracts.signals import RiskSettings, ScoredEvents
from graphsentinel.signals.risk import groups_at, risky_groups
from tests.unit.signals.worlds import scored, scored_events


def by_hand(events: ScoredEvents, threshold: float) -> set[frozenset[int]]:
    """Start with every risky operation alone and keep joining those that share an account."""
    ends = {
        event: {payer, payee}
        for event, payer, payee, probability in zip(
            events.event.tolist(),
            events.payer.tolist(),
            events.payee.tolist(),
            events.probability.tolist(),
            strict=True,
        )
        if probability >= threshold
    }
    groups = [({event}, accounts) for event, accounts in ends.items()]
    joined = True
    while joined:
        joined = False
        for one in groups:
            other = next((two for two in groups if two is not one and one[1] & two[1]), None)
            if other is not None:
                groups.remove(other)
                one[0].update(other[0])
                one[1].update(other[1])
                joined = True
                break
    return {frozenset(events) for events, _ in groups}


@settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(scored_events(most=14), st.sampled_from([0.0, 0.01, 0.3, 0.9]))
def test_the_groups_are_those_of_a_search_by_hand(events: ScoredEvents, threshold: float) -> None:
    found = risky_groups(events, threshold)
    assert {frozenset(group.events) for group in found} == by_hand(events, threshold)
    accounts = [account for group in found for account in group.accounts]
    assert len(accounts) == len(set(accounts))
    expected = [group.expected_illicit for group in found]
    assert expected == sorted(expected, reverse=True)
    for group in found:
        inside = [place for place, event in enumerate(events.event.tolist()) if event in group.events]
        ends = {int(end[place]) for place in inside for end in (events.payer, events.payee)}
        assert set(group.accounts) == ends
        assert group.usd_cents == sum(max(int(events.usd_cents[place]), 0) for place in inside)
        assert (group.first_minute, group.last_minute) == (
            events.minute[inside].min(),
            events.minute[inside].max(),
        )


def test_a_group_never_holds_the_minute_of_the_question_nor_what_is_too_old() -> None:
    events = scored(
        (99, 0, 1, 1, 0.9),  # one minute too old
        (100, 1, 2, 1, 0.9),
        (150, 2, 3, 1, 0.9),
        (199, 3, 4, 1, 0.9),
        (200, 4, 5, 1, 0.9),  # the minute of the question
        (201, 5, 6, 1, 0.9),
    )
    settings = RiskSettings(group_minutes=100, group_threshold=0.5)
    (found,) = groups_at(events, now=200, settings=settings)
    assert found.events == (11, 12, 13)
    assert groups_at(events, now=100, settings=settings)[0].events == (10,)
    assert groups_at(events, now=99, settings=settings) == ()


@settings(deadline=None)
@given(scored_events(), st.integers(-5, 60), st.integers(1, 60))
def test_what_happens_from_the_question_on_changes_no_group(
    events: ScoredEvents, now: int, minutes: int
) -> None:
    settings = RiskSettings(group_minutes=minutes, group_threshold=0.01)
    seen = [event for group in groups_at(events, now, settings) for event in group.events]
    minute = dict(zip(events.event.tolist(), events.minute.tolist(), strict=True))
    assert all(now - minutes <= minute[event] < now for event in seen)
    risky = [event for event, p in zip(events.event, events.probability, strict=True) if p >= 0.01]
    assert set(seen) == {event for event in risky if now - minutes <= minute[event] < now}
