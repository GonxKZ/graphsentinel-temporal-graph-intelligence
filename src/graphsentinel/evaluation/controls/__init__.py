"""Worlds changed on purpose, one module each, to find out where a result comes from."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, Literal

from graphsentinel.components import Family
from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.datasets import World


@dataclass(frozen=True, slots=True)
class Control[W: World]:
    """The value called `CONTROL`. It never moves a position: targets are named by theirs."""

    apply: Callable[[W, int], W]  # the number is the seed
    stage: Literal["both", "training", "scoring"]
    world: type[W] | None = None  # absent when it only touches the classes, which every world has
    present: Callable[[W, Ints], Ints] | None = None  # targets that are still there; absent when all are


CONTROLS: Final = Family[Control[Any]]("graphsentinel.evaluation.controls", "CONTROL", Control)
