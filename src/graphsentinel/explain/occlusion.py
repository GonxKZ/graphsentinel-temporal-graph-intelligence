"""Exact occlusion: remove each earlier event of the two accounts, score again and write down the change."""

from collections.abc import Mapping, Sequence
from itertools import compress
from typing import Final

import numpy as np

from graphsentinel.contracts.arrays import Floats
from graphsentinel.contracts.events import Operation
from graphsentinel.contracts.explanations import ColumnEffect, EventEffect, Explanation
from graphsentinel.contracts.history import HistoryView
from graphsentinel.contracts.releases import Scorer
from graphsentinel.explain.cases import HistoryCase, effects
from graphsentinel.explain.comparison import SIZE, fidelity, overlap, steady_copies
from graphsentinel.graph.empty import NoHistory

CANDIDATES_PER_ACCOUNT: Final = 20
COUNTS: Final = 0.05  # a change of the probability that counts even if it decides no alert
NOTES: Final[Mapping[str, str]] = {
    "history_hardly_counts": "the earlier operations hardly counted, so none of them explains the score",
    "events_count_only_together": "only together did the earlier operations move the score this way",
    "other_history_counts": "something outside the list counted: older operations, or transfers to oneself",
}


def explain(scorer: Scorer, operation: Operation, view: HistoryView) -> Explanation:
    """Say what moved the score of one operation: earlier events, columns and the history as a whole."""
    manifest = scorer.manifest
    threshold = manifest.policy.threshold

    def weight(one: float, other: float) -> int:
        """Return 2 for a large change, 1 for a small one that still decides the alert, and 0 for the rest."""
        return 2 if abs(one - other) >= COUNTS else int((one >= threshold) != (other >= threshold))

    case = HistoryCase.of(scorer, operation, view, CANDIDATES_PER_ACCOUNT)
    every = np.ones(case.candidates, dtype=np.bool_)
    full, without_events = case.probabilities(np.stack([every, ~every])).tolist()
    without_history = scorer.assess(operation, NoHistory(view.cut)).probability
    deltas = effects(case)
    order = _order(deltas, case.events)
    listed = tuple(EventEffect(case.events[place], float(deltas[place])) for place in order)

    counterfactual = _counterfactual(case, [place for place in order if deltas[place] > 0], threshold)
    without_each = case.probabilities(~np.eye(case.candidates, dtype=np.bool_)).tolist()  # already scored
    each = [weight(full, score) for score in without_each]
    together, others = weight(full, without_events), weight(without_events, without_history)
    same_way = deltas * (full - without_events) > 0  # each one alone pushes the score where all of them do
    counted = bool(counterfactual or any(each) or together or others or weight(full, without_history))
    found = {
        "history_hardly_counts": not counted,
        "events_count_only_together": together > max(compress(each, same_way), default=0),
        "other_history_counts": others > 0,
    }
    marks = np.isin(np.arange(case.candidates), order[:SIZE])
    columns = [ColumnEffect(name, value) for name, value in scorer.contributions(operation, view).items()]
    return Explanation(
        method="exact occlusion, 2",
        model_version=manifest.model_version,
        probability=full,
        without_history=without_history,
        candidates=case.candidates,
        events=listed,
        columns=tuple(sorted(columns, key=lambda column: -abs(column.logit))),
        counterfactual=counterfactual,
        fidelity=fidelity(case, marks) if counted and marks.any() else None,
        stability=_stability(case, order) if counted and marks.any() else None,
        notes=tuple(note for note in NOTES if found[note]),
    )


def _order(deltas: Floats, events: Sequence[int]) -> list[int]:
    """Return the places of the candidates from the largest effect to the smallest."""
    return np.lexsort((np.array(events), -np.abs(deltas))).tolist()


def _counterfactual(case: HistoryCase, raising: list[int], threshold: float) -> tuple[int, ...] | None:
    """Take out the events that raise the score, from the largest effect down, until there is no alert."""

    def alert(gone: list[int]) -> bool:
        kept = ~np.isin(np.arange(case.candidates), gone)
        return bool(case.probabilities(kept[None])[0] >= threshold)

    def needed(gone: list[int]) -> list[int]:
        """Put back what the alert does not return with: events cover for each other."""
        fewer = ([one for one in gone if one != back] for back in reversed(gone))
        enough = next((some for some in fewer if some and not alert(some)), None)
        return gone if enough is None else needed(enough)

    if not alert([]):
        return None
    prefixes = (raising[:count] for count in range(1, len(raising) + 1))
    gone = next((prefix for prefix in prefixes if not alert(prefix)), None)
    return None if gone is None else tuple(case.events[place] for place in needed(gone))


def _stability(case: HistoryCase, order: Sequence[int]) -> float | None:
    """Compare the first events of the list with those that come first when the numbers move a little."""
    places, first = np.arange(case.candidates), order[:SIZE]
    others = [_order(effects(copy), case.events)[:SIZE] for copy in steady_copies(case)]
    kept = [overlap(np.isin(places, first), np.isin(places, other)) for other in others]
    return float(np.mean(kept)) if kept else None
