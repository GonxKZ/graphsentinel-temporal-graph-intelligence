"""What a data set offers to the rest of the system."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Self

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.events import RawOperations, Truth
from graphsentinel.contracts.labels import Labels
from graphsentinel.contracts.timing import Period


class World(Protocol):
    """Targets with a time and, perhaps, a class, plus the graph that joins them."""

    def __len__(self) -> int: ...

    @property
    def time(self) -> Ints:
        """Instant of each target, in the unit of the data set."""
        ...

    @property
    def labels(self) -> Labels: ...

    def before(self, instant: int) -> Self:
        """Return the world as it was: nothing with `time >= instant` is left, not even in memory."""
        ...

    def between(self, start: int, end: int) -> Ints:
        """Return the positions of the targets with `start <= time < end`."""
        ...

    def with_labels(self, labels: Labels) -> Self:
        """Return the same world with other classes: hidden or shuffled, for a control."""
        ...


@dataclass(frozen=True, slots=True)
class LoadOptions:
    root: Path  # folder with the converted tables
    retrospective: bool = False  # also columns computed after the decision; it marks every result


@dataclass(frozen=True, slots=True)
class Publication:
    """What the licence lets out of this machine. Aggregated metrics always can."""

    licence: str
    rows: bool
    weights: bool


@dataclass(frozen=True, slots=True)
class DatasetSpec[W: World]:
    """The value called `SOURCE` in every module of `graphsentinel.data.sources`."""

    world: type[W]
    load: Callable[[LoadOptions], W]
    validation: tuple[Period, ...]
    test: tuple[Period, ...]
    publication: Publication
    prepare: Callable[[Path, Path], None] | None = None  # from the downloaded files to the tables
    truth: Callable[[Path], Truth] | None = None  # whole schemes and holders, only for the evaluation
    raw: Callable[[Path, int], Iterator[RawOperations]] | None = None  # batches with `minute < until`
    synthetic: bool = False


type AnyDatasetSpec = DatasetSpec[Any]
