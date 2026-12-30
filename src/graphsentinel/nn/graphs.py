"""One or several steps of a transaction graph, ready for a network."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from typing import Final, Self

import torch
from torch import Tensor, nn

from graphsentinel.contracts.arrays import Columns
from graphsentinel.contracts.detectors import TrainingWindow
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.nn.scaling import Scaling
from graphsentinel.nn.training import device

# In Elliptic they sum up the transactions that each one spends from, and some are an exact copy of theirs.
ELLIPTIC_ABOUT_SPENT: Final = tuple(f"f{number}" for number in range(95, 131))


@dataclass(frozen=True, slots=True)
class GraphTensors:
    columns: Tensor  # [nodes, columns]
    step: Tensor  # [nodes]
    spent: Tensor  # [edges]
    spender: Tensor  # [edges]
    # [nodes, 2]: edges that `trim` took from each node, as spender and as spent
    left_out: Tensor | None = None
    # [columns]: whether each one sums up the transactions that this one spends from
    about_spent: Tensor | None = None

    @classmethod
    def of(
        cls,
        graph: TransactionGraph,
        columns: Columns,
        device: torch.device,
        about_spent: Sequence[bool] | None = None,
    ) -> Self:
        """Copy the graph, with its columns already standardised, to the device."""
        parts = (columns, graph.time, graph.spent, graph.spender)
        tensors = cls(*(torch.tensor(part, device=device) for part in parts))
        if about_spent is None:
            return tensors
        return replace(tensors, about_spent=torch.tensor(about_spent, device=device))

    def keep(self, edges: Tensor) -> Self:
        """Take away the other edges, which this mask or these places leave out."""
        return replace(self, spent=self.spent[edges], spender=self.spender[edges])

    def alone(self) -> Self:
        """Take away every edge, as if no transaction had anything to do with another."""
        return replace(self, spent=self.spent[:0], spender=self.spender[:0], left_out=None)

    def without_answers(self) -> Self:
        """Blank the columns about what each one spends from, for a task that asks precisely that."""
        if self.about_spent is None:
            return self
        return replace(self, columns=self.columns.masked_fill(self.about_spent, 0))


def within(data: TransactionGraph, window: TrainingWindow) -> TransactionGraph:
    """Keep, whole, the steps that a network may learn from, with or without their classes."""
    rows = data.between(window.loss_start, window.loss_end)
    if not len(rows):
        raise ValueError(f"there are no transactions from {window.loss_start} to {window.loss_end}")
    first = int(rows[0])
    edges = (data.spent >= first) & (data.spent < first + len(rows))
    return replace(
        data,
        time=data.time[rows],
        columns=data.columns[rows],
        spent=data.spent[edges] - first,
        spender=data.spender[edges] - first,
        labels=data.labels.take(rows),
    )


def scaled(data: TransactionGraph, scaling: Scaling, about_spent: Collection[str] = ()) -> GraphTensors:
    """Take the graph to the device, with its columns as a network reads them."""
    marks = [name.removesuffix("_missing") in about_spent for name in scaling.outputs]
    return GraphTensors.of(data, scaling.apply(data.columns, data.names), device(), marks)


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
    small = replace(
        graph,
        columns=graph.columns[near],
        step=graph.step[near],
        spent=place[graph.spent[used]],
        spender=place[graph.spender[used]],
        left_out=left_out[near],
    )
    return small, place[targets]
