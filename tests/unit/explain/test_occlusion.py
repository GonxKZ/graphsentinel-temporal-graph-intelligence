"""Exact occlusion, on a model so simple that its explanation is known beforehand."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pytest

from graphsentinel.contracts.events import Operation
from graphsentinel.contracts.explanations import ColumnEffect
from graphsentinel.contracts.history import HistoryView
from graphsentinel.contracts.releases import Assessment, ReleaseManifest
from graphsentinel.explain.occlusion import CANDIDATES_PER_ACCOUNT, explain
from graphsentinel.graph.memory import AccountIndex
from tests.support.releases import description
from tests.support.worlds import tangled_log

LOG = tangled_log(0)


@dataclass(frozen=True, slots=True)
class ByAmount:
    """Adds a fixed probability for some earlier events and nothing for the others."""

    weights: Mapping[int, float]
    threshold: float = 0.5

    @property
    def manifest(self) -> ReleaseManifest:
        made = ReleaseManifest.model_validate(
            {**description(LOG, seeds=(0,)), "members": ("member-0",), "files": {}, "packages": {}}
        )
        policy = made.policy.model_copy(update={"threshold": self.threshold})
        return made.model_copy(update={"policy": policy})

    def assess(self, operation: Operation, view: HistoryView) -> Assessment:
        seen = {past.event for one in (operation.payer, operation.payee) for past in view.recent(one, 1000)}
        probability = 0.1 + sum(weight for event, weight in self.weights.items() if event in seen)
        return Assessment(probability, (probability, probability), (0.0,), {}, ())

    def contributions(self, operation: Operation, view: HistoryView) -> Mapping[str, float]:
        return {"base": -3.0, "small": 0.1, "large": -2.0}


def case() -> tuple[Operation, HistoryView, list[int]]:
    """Return a late operation, its past and its earlier events, the latest first."""
    event = len(LOG) - 1
    operation, view = LOG.operation(event), AccountIndex.build(LOG).view(int(LOG.time[event]))
    accounts = {operation.payer, operation.payee}
    recent = {past.event for one in accounts for past in view.recent(one, CANDIDATES_PER_ACCOUNT)}
    return operation, view, sorted(recent, reverse=True)


def test_each_event_gets_the_probability_that_goes_away_with_it() -> None:
    operation, view, past = case()
    found = explain(ByAmount({past[3]: 0.3, past[0]: -0.05, past[7]: 0.2}), operation, view)
    assert [(one.event, pytest.approx(one.delta)) for one in found.events[:3]] == [
        (past[3], 0.3),
        (past[7], 0.2),
        (past[0], -0.05),
    ]
    assert all(one.delta == pytest.approx(0) for one in found.events[3:])
    assert found.candidates == len(found.events) == len(past)
    assert found.probability == pytest.approx(0.55)


def test_the_effect_of_the_history_is_what_is_left_without_any() -> None:
    operation, view, past = case()
    found = explain(ByAmount({past[0]: 0.4}), operation, view)
    assert found.without_history == pytest.approx(0.1)
    assert found.history_effect == pytest.approx(0.4)


def test_the_counterfactual_removes_the_least_that_ends_the_alert() -> None:
    operation, view, past = case()
    weights = {past[1]: 0.1, past[2]: 0.35, past[4]: 0.2, past[5]: -0.2}
    # 0.55 with everything: without the largest one 0.2 is left, under the threshold.
    assert explain(ByAmount(weights), operation, view).counterfactual == (past[2],)
    assert explain(ByAmount(weights, threshold=0.15), operation, view).counterfactual == (past[2], past[4])


def test_there_is_no_counterfactual_without_an_alert_or_when_the_past_is_not_to_blame() -> None:
    operation, view, past = case()
    assert explain(ByAmount({past[0]: 0.1}), operation, view).counterfactual is None
    assert explain(ByAmount({past[0]: 0.1}, threshold=0.05), operation, view).counterfactual is None


def test_the_columns_go_from_the_largest_effect_to_the_smallest() -> None:
    operation, view, _ = case()
    found = explain(ByAmount({}), operation, view)
    assert found.columns == (
        ColumnEffect("base", -3.0),
        ColumnEffect("large", -2.0),
        ColumnEffect("small", 0.1),
    )


def test_an_event_that_both_accounts_share_is_one_candidate() -> None:
    event = int(np.flatnonzero((LOG.payer == LOG.payer[-1]) & ~LOG.self_transfer)[-1])
    operation, view = LOG.operation(event), AccountIndex.build(LOG).view(int(LOG.time[event]))
    payer, payee = (
        {past.event for past in view.recent(one, CANDIDATES_PER_ACCOUNT)}
        for one in (operation.payer, operation.payee)
    )
    assert payer & payee  # they had already traded
    found = explain(ByAmount({}), operation, view)
    assert sorted(one.event for one in found.events) == sorted(payer | payee)
