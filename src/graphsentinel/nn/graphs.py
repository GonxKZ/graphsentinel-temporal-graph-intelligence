"""One or several steps of a transaction graph, ready for a network."""

from dataclasses import dataclass
from typing import Self

import torch
from torch import Tensor, nn

from graphsentinel.contracts.arrays import Columns
from graphsentinel.contracts.transactions import TransactionGraph


@dataclass(frozen=True, slots=True)
class GraphTensors:
    columns: Tensor  # [nodes, columns]
    step: Tensor  # [nodes]
    spent: Tensor  # [edges]
    spender: Tensor  # [edges]

    @classmethod
    def of(cls, graph: TransactionGraph, columns: Columns, device: torch.device) -> Self:
        """Copy the graph, with its columns already standardised, to the device."""
        parts = (columns, graph.time, graph.spent, graph.spender)
        return cls(*(torch.tensor(part, device=device) for part in parts))


class Encoder(nn.Module):
    """Turns each node into a vector. `both_ways` is false on arrival: messages only follow the money."""

    hidden: int

    def forward(self, graph: GraphTensors) -> Tensor:
        raise NotImplementedError
