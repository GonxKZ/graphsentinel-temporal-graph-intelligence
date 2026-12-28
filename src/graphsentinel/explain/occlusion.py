"""Exact occlusion: remove each earlier event of the two accounts, score again and write down the change."""

from collections.abc import Callable, Sequence
from typing import Final

from graphsentinel.contracts.events import Operation
from graphsentinel.contracts.explanations import ColumnEffect, EventEffect, Explanation
from graphsentinel.contracts.history import HistoryView
from graphsentinel.contracts.releases import Scorer
from graphsentinel.graph.empty import NoHistory

CANDIDATES_PER_ACCOUNT: Final = 20


def explain(scorer: Scorer, operation: Operation, view: HistoryView) -> Explanation:
    """Say what moved the score of one operation: earlier events, columns and the history as a whole."""

    def score(seen: HistoryView) -> float:
        return scorer.assess(operation, seen).probability

    full, threshold = score(view), scorer.manifest.policy.threshold
    accounts = {operation.payer, operation.payee}
    events = {past.event for a in accounts for past in view.recent(a, CANDIDATES_PER_ACCOUNT)}
    effects = [EventEffect(event, full - score(view.without(frozenset({event})))) for event in events]
    effects.sort(key=lambda effect: (-abs(effect.delta), effect.event))
    columns = [ColumnEffect(name, value) for name, value in scorer.contributions(operation, view).items()]
    return Explanation(
        method="exact occlusion, 1",
        model_version=scorer.manifest.model_version,
        probability=full,
        without_history=score(NoHistory(view.cut)),
        candidates=len(events),
        events=tuple(effects),
        columns=tuple(sorted(columns, key=lambda column: -abs(column.logit))),
        counterfactual=_counterfactual(score, view, effects, threshold) if full >= threshold else None,
        fidelity=None,
        stability=None,
    )


def _counterfactual(
    score: Callable[[HistoryView], float],
    view: HistoryView,
    effects: Sequence[EventEffect],
    threshold: float,
) -> tuple[int, ...] | None:
    """Remove the events that raise the score, from the largest effect down, until there is no alert."""
    removed: list[int] = []
    for effect in effects:
        if effect.delta > 0:
            removed.append(effect.event)
            if score(view.without(frozenset(removed))) < threshold:
                return tuple(removed)
    return None
