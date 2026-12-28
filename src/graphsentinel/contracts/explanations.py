"""Explanations: which events and columns moved a score, and how far the answer can be trusted."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EventEffect:
    event: int
    delta: float  # probability with everything, minus probability without this event


@dataclass(frozen=True, slots=True)
class ColumnEffect:
    name: str
    logit: float


@dataclass(frozen=True, slots=True)
class Fidelity:
    """How much the score depends on the marked events S of a neighbourhood G."""

    size: int  # events in S; two methods can only be compared at the same size
    necessity: float  # |f(G) - f(G without S)|
    sufficiency: float  # |f(G) - f(S)|
    characterisation: float
    robust_necessity: float
    robust_sufficiency: float


@dataclass(frozen=True, slots=True)
class Explanation:
    method: str
    model_version: str
    probability: float
    without_history: float
    candidates: int  # with a single candidate every method looks perfect
    events: tuple[EventEffect, ...]  # from the largest effect to the smallest
    columns: tuple[ColumnEffect, ...]
    # Events without which there would be no alert. None: there is none, or the history does not explain it.
    counterfactual: tuple[int, ...] | None
    fidelity: Fidelity | None
    stability: float | None
    notes: tuple[str, ...] = ()

    @property
    def history_effect(self) -> float:
        return self.probability - self.without_history
