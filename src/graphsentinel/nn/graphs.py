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
    left_out: Tensor | None = (
        None  # [nodes, 2]: edges that `trim` took from each node, as spender and as spent
    )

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


def trim(graph: GraphTensors, targets: Tensor, hops: int, *, both_ways: bool) -> tuple[GraphTensors, Tensor]:
    """Keep only what can move the vectors of the targets after that many layers, and find each target in it.

    An edge counts if it takes a message to a transaction that still has a layer left to pass it on. The
    others are only counted, because a GCN divides by all the edges of a transaction.
    """
    near = torch.zeros(len(graph.step), dtype=torch.bool, device=graph.step.device)
    near[targets] = True
    used = torch.zeros(len(graph.spent), dtype=torch.bool, device=graph.step.device)
    for _ in range(hops):
        used = near[graph.spender] | near[graph.spent] if both_ways else near[graph.spender]
        near = near.clone()
        near[graph.spent[used]] = True
        near[graph.spender[used]] = True
    place = torch.cumsum(near, 0) - 1
    ends = (graph.spender[~used], graph.spent[~used])
    left_out = torch.stack([torch.bincount(end, minlength=len(near)) for end in ends], 1)
    if graph.left_out is not None:
        left_out += graph.left_out
    small = GraphTensors(
        columns=graph.columns[near],
        step=graph.step[near],
        spent=place[graph.spent[used]],
        spender=place[graph.spender[used]],
        left_out=left_out[near],
    )
    return small, place[targets]
