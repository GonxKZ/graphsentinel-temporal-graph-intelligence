"""The known classes change places. A model that still works is reading the answer somewhere."""

import numpy as np

from graphsentinel.contracts.datasets import World
from graphsentinel.evaluation.controls import Control


def _apply[W: World](world: W, seed: int) -> W:
    known, order = np.flatnonzero(world.labels.known()), np.arange(len(world))
    order[known] = np.random.default_rng(seed).permutation(known)
    return world.with_labels(world.labels.take(order))


CONTROL = Control[World](_apply, "training")
