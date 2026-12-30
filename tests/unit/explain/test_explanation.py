"""What a served explanation says besides the effect of each event: how far it can be trusted."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from graphsentinel.contracts.events import Operation
from graphsentinel.contracts.history import Direction, HistoryView, PastEvent
from graphsentinel.contracts.releases import Assessment
from graphsentinel.explain.cases import HistoryCase
from graphsentinel.explain.comparison import fidelity
from graphsentinel.explain.occlusion import CANDIDATES_PER_ACCOUNT, NOTES, explain
from graphsentinel.graph.empty import NoHistory
from graphsentinel.graph.memory import AccountIndex
from tests.support.worlds import tangled_log
from tests.unit.explain.toys import ByEvent, ByRule

LOG = tangled_log(0)
EVENT = len(LOG) - 1
OPERATION, VIEW = LOG.operation(EVENT), AccountIndex.build(LOG).view(int(LOG.time[EVENT]))
PAST = HistoryCase.of(ByEvent(LOG, {}), OPERATION, VIEW, CANDIDATES_PER_ACCOUNT).events
OLDER = next(past.event for past in VIEW.recent(OPERATION.payer, 1000) if past.event not in PAST)

WEIGHT = st.floats(-0.3, 0.3).map(lambda weight: round(weight, 3))
WEIGHTS = st.dictionaries(st.sampled_from(PAST[-6:]), WEIGHT, max_size=6)
PAIRS = st.dictionaries(st.frozensets(st.sampled_from(PAST[-6:]), min_size=2, max_size=2), WEIGHT, max_size=4)
SMALL = st.floats(-0.045, 0.045).map(lambda weight: round(weight, 3))


@settings(deadline=None)
@given(WEIGHTS, PAIRS, st.floats(0.05, 0.6))
def test_without_the_counterfactual_there_is_no_alert_and_with_any_of_it_back_there_is(
    weights: dict[int, float], pairs: dict[frozenset[int], float], threshold: float
) -> None:
    model = ByEvent(LOG, weights, threshold, pairs)
    found = explain(model, OPERATION, VIEW)

    def score(*gone: int) -> float:
        return model.assess(OPERATION, VIEW.without(frozenset(gone))).probability

    raising = [one.event for one in found.events if one.delta > 0]
    if found.counterfactual is None:
        prefixes = [raising[:count] for count in range(1, len(raising) + 1)]
        assert score() < threshold or all(score(*gone) >= threshold for gone in prefixes)
        return
    assert score() >= threshold > score(*found.counterfactual)
    assert found.counterfactual
    assert set(found.counterfactual) <= set(raising)  # none of them was lowering the score
    if len(found.counterfactual) > 1:
        for back in found.counterfactual:
            assert score(*(one for one in found.counterfactual if one != back)) >= threshold


def test_an_event_that_the_others_make_unnecessary_is_not_in_the_counterfactual() -> None:
    # The second and the third cover for each other, so each one seems small. The first one falls before
    # them, and once both are out nobody needed it.
    weights, pairs = {PAST[0]: 0.2, PAST[1]: 0.35, PAST[2]: 0.34}, {frozenset(PAST[1:3]): -0.3}
    found = explain(ByEvent(LOG, weights, 0.35, pairs), OPERATION, VIEW)
    assert [one.event for one in found.events[:3]] == [PAST[0], PAST[1], PAST[2]]
    assert found.counterfactual == (PAST[1], PAST[2])


def test_of_two_ways_to_end_the_alert_the_one_with_the_largest_effects_stays() -> None:
    weights, pairs = {PAST[0]: 0.06, PAST[1]: 0.05, PAST[2]: 0.15}, {frozenset(PAST[:2]): 0.11}
    found = explain(ByEvent(LOG, weights, 0.2, pairs), OPERATION, VIEW)
    assert [one.event for one in found.events[:3]] == list(PAST[:3])
    # Without the second and the third there is no alert either.
    assert found.counterfactual == (PAST[0], PAST[2])


def test_an_event_that_lowers_the_score_stays_even_if_the_alert_would_end_without_it() -> None:
    # Any of the two is enough for an alert, and both together score less than the second one alone.
    weights, pairs = {PAST[0]: 0.35, PAST[1]: 0.5}, {frozenset(PAST[:2]): -0.45}
    model = ByEvent(LOG, weights, 0.3, pairs)
    found = explain(model, OPERATION, VIEW)
    assert [(one.event, one.delta) for one in found.events[:2]] == [
        (PAST[0], pytest.approx(-0.1)),
        (PAST[1], pytest.approx(0.05)),
    ]
    assert model.assess(OPERATION, VIEW.without(frozenset(PAST[:2]))).probability < 0.3
    assert found.counterfactual is None


def test_a_score_right_at_the_threshold_is_still_an_alert() -> None:
    model = ByEvent(LOG, {PAST[0]: 0.25, PAST[1]: 0.25}, threshold=0.1 + 0.25)  # what is left with one
    assert explain(model, OPERATION, VIEW).counterfactual == (PAST[0], PAST[1])


def test_the_fidelity_is_that_of_the_first_five_events_of_the_list() -> None:
    model = ByEvent(LOG, {event: 0.02 * place for place, event in enumerate(PAST[:8])})
    found, case = (
        explain(model, OPERATION, VIEW),
        HistoryCase.of(model, OPERATION, VIEW, CANDIDATES_PER_ACCOUNT),
    )
    first = [one.event for one in found.events[:5]]
    assert first == list(PAST[7:2:-1])
    assert found.fidelity == fidelity(case, np.isin(case.events, first))
    assert found.fidelity is not None
    assert (found.fidelity.size, found.fidelity.necessity) == (5, pytest.approx(0.02 * 25))
    assert found.fidelity.sufficiency == pytest.approx(0.02 * 3)


def test_the_list_is_stable_when_the_model_does_not_read_the_numbers() -> None:
    model = ByEvent(LOG, {event: 0.02 * place for place, event in enumerate(PAST[:8])})
    assert explain(model, OPERATION, VIEW).stability == 1


def test_the_list_is_not_stable_when_the_last_digits_of_the_amounts_decide_it() -> None:
    def digits(_: Operation, seen: Mapping[int, PastEvent]) -> float:
        return sum(max(past.usd_cents, 0) % 100 for past in seen.values()) / 10_000

    stability = explain(ByRule(LOG, {}, rule=digits), OPERATION, VIEW).stability
    assert stability is not None
    assert stability < 0.4


def test_nothing_is_said_of_the_stability_if_every_copy_of_the_case_has_another_score() -> None:
    def exact(operation: Operation, seen: Mapping[int, PastEvent]) -> float:
        return 0.5 * (operation.usd_cents == OPERATION.usd_cents) + 0.1 * (PAST[0] in seen)

    found = explain(ByRule(LOG, {}, rule=exact), OPERATION, VIEW)
    assert found.fidelity is not None
    assert found.stability is None


def test_it_says_when_the_history_hardly_counts() -> None:
    found = explain(ByEvent(LOG, {PAST[0]: 0.04, PAST[3]: -0.01}), OPERATION, VIEW)
    assert found.notes == ("history_hardly_counts",)
    assert found.fidelity is found.stability is None
    assert found.candidates == len(found.events) == len(PAST)


def test_a_past_that_brings_the_alert_has_counted_however_little_it_moves() -> None:
    found = explain(ByEvent(LOG, {PAST[0]: 0.04}, threshold=0.12), OPERATION, VIEW)
    assert found.counterfactual == (PAST[0],)
    assert found.notes == ()
    assert found.fidelity is not None


@pytest.mark.parametrize(
    ("weights", "pairs", "threshold", "counterfactual", "notes"),
    [
        # An event avoids the alert.
        ({PAST[0]: -0.04}, {}, 0.08, None, ()),
        # Two bring it, right at the threshold, and each one covers for the other: 1/32 has no rounding.
        (
            {PAST[0]: 1 / 32, PAST[3]: 1 / 32},
            {frozenset({PAST[0], PAST[3]}): -1 / 32},
            0.1 + 1 / 32,
            None,
            ("events_count_only_together",),
        ),
        # Taking out one of the four ends the alert, but the score comes from all of them.
        (dict.fromkeys(PAST[:4], 0.03), {}, 0.2, (PAST[0],), ("events_count_only_together",)),
        # What brings it is not in the list.
        ({OLDER: 0.04}, {}, 0.12, None, ("other_history_counts",)),
        # Two bring it, and a third lowers the score as much as they raise it.
        ({PAST[0]: 0.02, PAST[1]: 0.02, PAST[2]: -0.04}, {}, 0.07, (PAST[0], PAST[1]), ()),
        # No alert is at stake here: the list and what is older add up, or one hides the other.
        ({OLDER: 0.03, PAST[0]: 0.03}, {}, 0.5, None, ()),
        ({OLDER: 0.06, PAST[0]: -0.03}, {}, 0.5, None, ("other_history_counts",)),
    ],
)
def test_a_past_can_count_although_no_event_moves_the_score_much(
    weights: dict[int, float],
    pairs: dict[frozenset[int], float],
    threshold: float,
    counterfactual: tuple[int, ...] | None,
    notes: tuple[str, ...],
) -> None:
    found = explain(ByEvent(LOG, weights, threshold, pairs), OPERATION, VIEW)
    assert (found.counterfactual, found.notes) == (counterfactual, notes)
    assert found.fidelity is not None


@settings(deadline=None)
@given(
    st.dictionaries(st.sampled_from([OLDER, *PAST[-4:]]), SMALL, max_size=5),
    st.dictionaries(st.frozensets(st.sampled_from(PAST[-4:]), min_size=2, max_size=2), SMALL, max_size=3),
    st.floats(0.05, 0.15),
)
def test_a_history_that_hardly_counts_decides_no_alert(
    weights: dict[int, float], pairs: dict[frozenset[int], float], threshold: float
) -> None:
    model = ByEvent(LOG, weights, threshold, pairs)
    found = explain(model, OPERATION, VIEW)
    if found.notes != ("history_hardly_counts",):
        assert "history_hardly_counts" not in found.notes
        return
    without = [VIEW.without(frozenset(gone)) for gone in (PAST, *((event,) for event in PAST))]
    scores = [model.assess(OPERATION, view).probability for view in (*without, NoHistory(VIEW.cut))]
    assert found.counterfactual is None
    assert {score >= threshold for score in scores} == {found.probability >= threshold}
    assert max(abs(score - found.probability) for score in scores) < 0.05


def test_effects_that_cancel_out_do_count() -> None:
    found = explain(ByEvent(LOG, {PAST[0]: 0.3, PAST[3]: -0.3}), OPERATION, VIEW)
    assert found.history_effect == pytest.approx(0)
    assert found.notes == ()
    assert found.fidelity is not None


def test_it_says_when_the_events_count_only_together() -> None:
    either = ByEvent(LOG, {PAST[0]: 0.25, PAST[3]: 0.25}, 0.2, {frozenset({PAST[0], PAST[3]}): -0.25})
    found = explain(either, OPERATION, VIEW)
    assert all(one.delta == 0 for one in found.events)  # each one covers for the other
    assert found.history_effect == pytest.approx(0.25)
    assert found.notes == ("events_count_only_together",)
    assert found.counterfactual is None


def test_it_says_that_they_raised_the_score_together_even_if_one_lowers_it_on_its_own() -> None:
    weights = {PAST[0]: 0.3, PAST[3]: 0.3, PAST[5]: -0.1}  # the first two cover for each other
    found = explain(ByEvent(LOG, weights, 0.2, {frozenset({PAST[0], PAST[3]}): -0.3}), OPERATION, VIEW)
    assert found.history_effect == pytest.approx(0.2)
    assert found.events[0].event == PAST[5]
    assert found.events[0].delta == pytest.approx(-0.1)
    assert found.notes == ("events_count_only_together",)


def test_the_notes_never_contradict_each_other() -> None:
    found = explain(ByEvent(LOG, {OLDER: 0.04, **dict.fromkeys(PAST[:4], -0.015)}), OPERATION, VIEW)
    assert abs(found.history_effect) < 0.05  # what is older almost makes up for the four of them
    assert found.notes == ("events_count_only_together",)
    assert found.fidelity is not None


def test_it_says_when_something_that_is_not_in_the_list_counts() -> None:
    found = explain(ByEvent(LOG, {OLDER: 0.2, PAST[0]: 0.1}), OPERATION, VIEW)
    assert found.notes == ("other_history_counts",)
    assert set(NOTES) >= {*found.notes, "history_hardly_counts", "events_count_only_together"}


def test_a_past_of_transfers_to_oneself_counts_although_there_is_nothing_to_list() -> None:
    @dataclass(frozen=True, slots=True)
    class ByLastPayment(ByEvent):
        def assess(self, operation: Operation, view: HistoryView) -> Assessment:
            probability = 0.3 if view.last(operation.payer, Direction.SENT) else 0.1
            return Assessment(probability, (probability, probability), (0.0,), {}, ())

    alone = replace(LOG, payee=LOG.payer)
    found = explain(ByLastPayment(alone, {}), OPERATION, AccountIndex.build(alone).view(VIEW.cut))
    assert found.history_effect == pytest.approx(0.2)
    assert (found.candidates, found.events, found.fidelity, found.stability) == (0, (), None, None)
    assert found.notes == ("other_history_counts",)


def test_an_operation_without_a_past_has_an_explanation() -> None:
    found = explain(ByEvent(LOG, {}, 0.05), OPERATION, NoHistory(VIEW.cut))
    assert (found.candidates, found.events, found.counterfactual) == (0, (), None)
    assert found.notes == ("history_hardly_counts",)
