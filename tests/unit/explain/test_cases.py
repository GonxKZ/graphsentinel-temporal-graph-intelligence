"""One operation and what can be taken out of its past."""

from dataclasses import replace

import numpy as np
import pytest

from graphsentinel.explain.cases import HistoryCase, effects
from graphsentinel.graph.empty import NoHistory
from graphsentinel.graph.memory import AccountIndex
from tests.support.worlds import tangled_log
from tests.unit.explain.toys import Additive, ByEvent

LOG = tangled_log(0)
EVENT = len(LOG) - 1
OPERATION, VIEW = LOG.operation(EVENT), AccountIndex.build(LOG).view(int(LOG.time[EVENT]))
LATEST = [{past.event for past in VIEW.recent(account, 20)} for account in (OPERATION.payer, OPERATION.payee)]
PAST = sorted(LATEST[0] | LATEST[1])


def test_the_candidates_are_the_latest_events_of_both_accounts_with_their_age_and_their_amount() -> None:
    case = HistoryCase.of(ByEvent(LOG, {}), OPERATION, VIEW, 20)
    assert list(case.events) == PAST
    assert case.candidates == len(PAST)
    assert case.attributes.keys() == {"age", "usd_cents"}
    assert case.attributes["age"].tolist() == (VIEW.cut - LOG.time[PAST]).tolist()
    assert case.attributes["usd_cents"].tolist() == LOG.usd_cents[PAST].tolist()


def test_the_events_of_an_account_that_pays_itself_are_not_told_twice() -> None:
    case = HistoryCase.of(ByEvent(LOG, {}), replace(OPERATION, payee=OPERATION.payer), VIEW, 20)
    assert list(case.events) == sorted(LATEST[0])


def test_each_row_is_scored_without_what_it_leaves_out() -> None:
    model = ByEvent(LOG, {PAST[2]: 0.3, PAST[5]: -0.05})
    case = HistoryCase.of(model, OPERATION, VIEW, 20)
    kept = np.ones((4, len(PAST)), dtype=np.bool_)
    kept[1, 2] = kept[2, [2, 5]] = kept[3] = False
    assert case.probabilities(kept).tolist() == pytest.approx([0.35, 0.05, 0.1, 0.1])


def test_what_is_older_than_the_candidates_is_never_taken_out() -> None:
    older = next(past.event for past in VIEW.recent(OPERATION.payer, 1000) if past.event not in PAST)
    case = HistoryCase.of(ByEvent(LOG, {older: 0.2}), OPERATION, VIEW, 20)
    assert case.probabilities(np.zeros((1, len(PAST)), dtype=np.bool_)).tolist() == pytest.approx([0.3])


def test_a_subset_is_scored_only_once() -> None:
    model = ByEvent(LOG, {})
    case = HistoryCase.of(model, OPERATION, VIEW, 20)
    effects(case)
    effects(case)
    assert len(model.asked) == len(PAST) + 1


def test_the_effect_of_a_candidate_is_what_goes_away_with_it() -> None:
    assert effects(Additive((0.2, -0.1, 0.0))).tolist() == pytest.approx([0.2, -0.1, 0.0])
    assert effects(Additive(())).tolist() == []


def test_a_case_moves_a_little_and_nothing_else_changes() -> None:
    case = HistoryCase.of(ByEvent(LOG, {}), OPERATION, VIEW, 20)
    moved = [case.moved(seed) for seed in range(60)]
    assert all(one.events == case.events for one in moved)
    own = [one.operation.usd_cents for one in moved]
    assert all(replace(one.operation, usd_cents=OPERATION.usd_cents) == OPERATION for one in moved)
    assert np.std(np.log(np.array(own) / OPERATION.usd_cents)) == pytest.approx(0.075, rel=0.3)
    known = case.attributes["usd_cents"] > 100  # of the smallest amounts, rounding to a cent is a big change
    for name, chosen, spread in (("usd_cents", known, 1.5), ("age", case.attributes["age"] > 100, 1.3)):
        change = [np.log(one.attributes[name][chosen] / case.attributes[name][chosen]) for one in moved]
        assert np.std(change) == pytest.approx(0.05 * spread, rel=0.1)
        assert np.mean(change) == pytest.approx(0, abs=0.01)
    unknown = case.attributes["usd_cents"] < 0
    assert unknown.any()
    assert all((one.attributes["usd_cents"][unknown] == -1).all() for one in moved)
    assert all((one.attributes["age"] >= 1).all() for one in moved)


def test_the_same_seed_moves_a_case_the_same_way() -> None:
    case = HistoryCase.of(ByEvent(LOG, {}), OPERATION, VIEW, 20)
    ages = [case.moved(seed).attributes["age"].tolist() for seed in (0, 0, 1)]
    assert ages[0] == ages[1] != ages[2]


def test_an_operation_without_a_past_has_no_candidates() -> None:
    case = HistoryCase.of(ByEvent(LOG, {}), OPERATION, NoHistory(VIEW.cut), 20)
    assert case.candidates == 0
    assert case.probabilities(np.ones((1, 0), dtype=np.bool_)).tolist() == pytest.approx([0.1])
    assert case.moved(0).candidates == 0
