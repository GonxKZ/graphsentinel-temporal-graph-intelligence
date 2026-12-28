"""What a detector offers to the experiments, and what it must add to be served."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

from graphsentinel.contracts.arrays import Floats, Ints, Mask
from graphsentinel.contracts.datasets import World
from graphsentinel.contracts.events import Operation
from graphsentinel.contracts.history import HistoryView
from graphsentinel.contracts.timing import Moment, Timing


@dataclass(frozen=True, slots=True)
class TrainingWindow:
    """Which targets count in the loss. The data were already cut at the end of training."""

    loss_start: int  # earlier targets only fill the history
    loss_end: int  # at close it is earlier than the end of the data: the whole wait has to fit
    labels_before: int  # end of training minus the delay with which the classes become known

    def targets(self, data: World) -> tuple[Ints, Mask]:
        """Return what a detector may learn from: its targets and whether each one is illicit."""
        return data.labels.select(data.between(self.loss_start, self.loss_end), self.labels_before)


@dataclass(frozen=True, slots=True)
class FitReport:
    epochs: int
    losses: tuple[float, ...]
    parameters: int  # trainable numbers of a network, or leaves of a set of trees
    seconds: float
    peak_memory_mb: float | None = None
    diagnostics: Mapping[str, float] = field(default_factory=dict[str, float])


class Detector[W: World](Protocol):
    """A model that scores targets with what could be seen when each decision was taken."""

    def fit(self, data: W, window: TrainingWindow, *, seed: int) -> FitReport: ...

    def logits(self, data: W, targets: Ints) -> Floats:
        """Return one uncalibrated logit per target. Later events in `data` must not change them."""
        ...

    def save(self, folder: Path) -> None: ...


@runtime_checkable
class OnlineDetector(Protocol):
    """A detector that can also score one operation at a time, from the stored history."""

    def logit(self, operation: Operation, view: HistoryView) -> float: ...

    def inputs(self, operation: Operation, view: HistoryView) -> Mapping[str, float]:
        """Return the history columns that the model reads, to be stored with the analysis."""
        ...

    def contributions(self, operation: Operation, view: HistoryView) -> Mapping[str, float]:
        """Return how much each input adds to the logit, on top of what `base` says before looking at any.

        All of them add up to the logit: with trees they are exact Shapley values, and with a
        network they come from an integral that may leave out up to 1 % of the difference.
        """
        ...


@dataclass(frozen=True, slots=True)
class DetectorSpec[W: World, P: BaseModel]:
    """The value called `SPEC` in every module of `graphsentinel.detectors`."""

    world: type[W]
    params: type[P]
    quick: P  # small enough for the contract tests, which run on every detector
    moments: frozenset[Moment]
    build: Callable[[P, Timing], Detector[W]]
    load: Callable[[Path], Detector[W]]


type AnyDetectorSpec = DetectorSpec[Any, Any]
