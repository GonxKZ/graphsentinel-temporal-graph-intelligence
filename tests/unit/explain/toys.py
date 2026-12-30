"""Models and cases so simple that their explanation is known beforehand."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from graphsentinel.contracts.arrays import Floats, Mask
from graphsentinel.contracts.events import EventLog, Operation
from graphsentinel.contracts.history import HistoryView, PastEvent
from graphsentinel.contracts.releases import Assessment, ReleaseManifest
from tests.support.releases import description


@dataclass(frozen=True, slots=True)
class Additive:
    """Each candidate adds its weight to the score, whatever happens to the others."""

    weights: tuple[float, ...]
    attributes: Mapping[str, Floats] = field(default_factory=dict[str, Floats])
    base: float = 0.1

    @property
    def candidates(self) -> int:
        return len(self.weights)

    def probabilities(self, kept: Mask) -> Floats:
        return np.asarray(self.base + kept @ np.array(self.weights), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class ByEvent:
    """A released model that adds a fixed probability for each of some earlier events, if it sees them."""

    log: EventLog
    weights: Mapping[int, float]
    threshold: float = 0.5
    together: Mapping[frozenset[int], float] = field(default_factory=dict[frozenset[int], float])
    asked: list[frozenset[int]] = field(default_factory=list[frozenset[int]])

    @property
    def manifest(self) -> ReleaseManifest:
        made = ReleaseManifest.model_validate(
            {**description(self.log, seeds=(0,)), "members": ("member-0",), "files": {}, "packages": {}}
        )
        policy = made.policy.model_copy(update={"threshold": self.threshold})
        return made.model_copy(update={"policy": policy})

    def assess(self, operation: Operation, view: HistoryView) -> Assessment:
        accounts = (operation.payer, operation.payee)
        seen = frozenset(past.event for one in accounts for past in view.recent(one, 1000))
        self.asked.append(seen)
        alone = sum(weight for event, weight in self.weights.items() if event in seen)
        pairs = sum(weight for events, weight in self.together.items() if events <= seen)
        probability = 0.1 + alone + pairs
        return Assessment(probability, (probability, probability), (0.0,), {}, ())

    def contributions(self, operation: Operation, view: HistoryView) -> Mapping[str, float]:
        return {"base": -3.0, "small": 0.1, "large": -2.0}


@dataclass(frozen=True, slots=True)
class ByRule(ByEvent):
    """A released model whose probability comes out of the operation and the earlier events that it sees."""

    rule: Callable[[Operation, Mapping[int, PastEvent]], float] = lambda operation, seen: 0.0

    def assess(self, operation: Operation, view: HistoryView) -> Assessment:
        accounts = (operation.payer, operation.payee)
        seen = {past.event: past for one in accounts for past in view.recent(one, 1000)}
        probability = self.rule(operation, seen)
        return Assessment(probability, (probability, probability), (0.0,), {}, ())
