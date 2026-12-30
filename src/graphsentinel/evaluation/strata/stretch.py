"""Each step or each day of the window on its own."""

from typing import Final

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.datasets import World
from graphsentinel.evaluation import ExperimentError
from graphsentinel.evaluation.blocks import length, stretches
from graphsentinel.evaluation.strata import Scene, Stratum

MOST: Final = 31


def _split(world: World, targets: Ints, scene: Scene) -> Ints:
    place = stretches(world, targets) - scene.period.score_start // length(type(world))
    if len(place) and place.max() >= MOST:
        raise ExperimentError(f"a window of more than {MOST} steps or days cannot be told apart one by one")
    return place


STRATUM = Stratum[World](_split, tuple(str(one) for one in range(1, MOST + 1)))
