"""Ways of passing messages between transactions, one module each."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from torch import nn

from graphsentinel.components import Family


@dataclass(frozen=True, slots=True)
class LayerSpec:
    """The value called `LAYER`."""

    build: Callable[[int], nn.Module]  # size -> layer that is called as layer(h, source, target)
    edges: bool = True  # false when it does not look at them, and then both moments are the same network
    counts: bool = False  # also takes how many edges of each target are left out of a trimmed graph


LAYERS: Final = Family[LayerSpec]("graphsentinel.nn.layers", "LAYER", LayerSpec)
