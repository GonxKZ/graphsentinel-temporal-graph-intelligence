"""Tasks that need no classes, one module each. They pretrain an encoder or add a term to its loss."""

from typing import Any, Final, Protocol, runtime_checkable

import torch
from torch import Tensor, nn

from graphsentinel.components import Family


@runtime_checkable
class Pretext[E: nn.Module, B](Protocol):
    """The value called `PRETEXT`. A batch is a `GraphTensors` in Elliptic and an `EventTree` in IBM."""

    def head(self, encoder: E, columns: int) -> nn.Module:
        """Build what the task needs on top of the encoder. It is thrown away afterwards."""
        ...

    def loss(self, encoder: E, head: nn.Module, batch: B, generator: torch.Generator) -> Tensor: ...


PRETEXTS: Final = Family[Pretext[Any, Any]]("graphsentinel.pretraining", "PRETEXT", Pretext)
