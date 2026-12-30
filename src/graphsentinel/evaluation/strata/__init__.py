"""Ways of splitting the targets to see where a model fails, one module each."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final

from graphsentinel.components import Family
from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.datasets import World
from graphsentinel.contracts.events import Truth
from graphsentinel.contracts.timing import Period


@dataclass(frozen=True, slots=True)
class Scene:
    """What a split may look at besides the world."""

    period: Period
    labels_before: int
    truth: Truth | None


@dataclass(frozen=True, slots=True)
class Stratum[W: World]:
    """The value called `STRATUM`."""

    split: Callable[[W, Ints, Scene], Ints]  # position in `groups` for each target
    groups: tuple[str, ...]
    world: type[W] | None = None


STRATA: Final = Family[Stratum[Any]]("graphsentinel.evaluation.strata", "STRATUM", Stratum)
