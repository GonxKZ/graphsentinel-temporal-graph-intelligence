"""One score to explain: what can be taken away and what is left when it is."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Final, Protocol, Self, runtime_checkable

import numpy as np

from graphsentinel.contracts.arrays import Floats, Mask
from graphsentinel.contracts.events import Operation
from graphsentinel.contracts.history import HistoryView, PastEvent
from graphsentinel.contracts.releases import Scorer
from graphsentinel.explain.past import EditedPast

# How much a number moves when an explanation is tried on almost the same case: 0.05 standard
# deviations of its natural logarithm, which are 1.5 for the amounts of the candidates and 1.3 for
# their ages in the synthetic operations.
_AMOUNT_NOISE: Final = 0.05 * 1.5
_AGE_NOISE: Final = 0.05 * 1.3


class Case(Protocol):
    @property
    def candidates(self) -> int: ...

    @property
    def attributes(self) -> Mapping[str, Floats]:
        """For each candidate: `age`, `usd_cents` and `distance`, where they exist."""
        ...

    def probabilities(self, kept: Mask) -> Floats:
        """Score each row of `kept`, a subset of the candidates. The others are really removed."""
        ...


@runtime_checkable
class MovableCase(Protocol):
    """A case that can also be told with slightly different numbers."""

    def moved(self, seed: int) -> Case:
        """Return the same candidates, in the same order, with every number moved 0.05 standard deviations."""
        ...


def effects(case: Case) -> Floats:
    """Return what the score loses without each candidate: negative for one that was lowering it."""
    count = case.candidates
    scores = case.probabilities(np.vstack([np.ones(count, dtype=np.bool_), ~np.eye(count, dtype=np.bool_)]))
    return scores[0] - scores[1:]


@dataclass(frozen=True, slots=True)
class HistoryCase:
    """An operation whose candidates are the latest events of its two accounts."""

    scorer: Scorer
    operation: Operation
    past: EditedPast
    events: tuple[int, ...]  # the number of each candidate
    _scored: dict[frozenset[int], float] = field(default_factory=dict[frozenset[int], float], repr=False)

    @classmethod
    def of(cls, scorer: Scorer, operation: Operation, view: HistoryView, limit: int) -> Self:
        """Take the `limit` latest events of each account."""
        past = EditedPast.around(view, (operation.payer, operation.payee), limit)
        return cls(scorer, operation, past, tuple(one.event for one in past.events))

    @property
    def candidates(self) -> int:
        return len(self.events)

    @property
    def attributes(self) -> Mapping[str, Floats]:
        told = {one.event: one for one in self.past.events}
        age = [self.past.cut - told[event].minute for event in self.events]
        cents = [told[event].usd_cents for event in self.events]
        return {"age": np.array(age, dtype=np.float64), "usd_cents": np.array(cents, dtype=np.float64)}

    def probabilities(self, kept: Mask) -> Floats:
        events = np.array(self.events, dtype=np.int64)
        return np.array([self._without(frozenset(events[~row].tolist())) for row in kept], dtype=np.float64)

    def _without(self, gone: frozenset[int]) -> float:
        if gone not in self._scored:
            self._scored[gone] = self.scorer.assess(self.operation, self.past.without(gone)).probability
        return self._scored[gone]

    def moved(self, seed: int) -> Self:
        noise = np.random.default_rng(seed).normal(0, (_AMOUNT_NOISE, _AGE_NOISE), (self.candidates + 1, 2))
        (own, _), *each = np.exp(noise).tolist()
        factors = dict(zip(self.events, each, strict=True))

        def change(past: PastEvent) -> PastEvent:
            amount, age = factors[past.event]
            minutes = max(1, round((self.past.cut - past.minute) * age))  # still before the operation
            return replace(past, usd_cents=_scaled(past.usd_cents, amount), minute=self.past.cut - minutes)

        operation = replace(self.operation, usd_cents=_scaled(self.operation.usd_cents, own))
        return replace(self, operation=operation, past=self.past.retold(change), _scored={})


def _scaled(cents: int, factor: float) -> int:
    return round(cents * factor) if cents > 0 else cents  # a negative amount means that the rate is unknown
