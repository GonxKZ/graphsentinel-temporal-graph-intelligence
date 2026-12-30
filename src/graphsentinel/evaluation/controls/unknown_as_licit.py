"""The common mistake, made here on purpose and nowhere else: whatever has no class is taken for licit."""

from graphsentinel.contracts.datasets import World
from graphsentinel.evaluation.controls import Control


def _apply[W: World](world: W, _: int) -> W:
    return world.with_labels(world.labels.unknown_as_licit(world.time))


CONTROL = Control[World](_apply, "training")
