"""Graphs in double precision, so that a test can tell a rounding error from another calculation."""

from dataclasses import replace

import torch
from torch import Tensor

from graphsentinel.data.synthetic import synthetic_transactions
from graphsentinel.nn.graphs import GraphTensors

LAYER_NAMES = ("gatv2", "gcn", "gin", "none", "sage", "transformer")


def doubled(seed: int = 0, *, steps: int = 4, size: int = 40) -> GraphTensors:
    data = synthetic_transactions(seed, steps=steps, size=size)
    graph = GraphTensors.of(data, data.columns, torch.device("cpu"))
    return replace(graph, columns=graph.columns.double())


def drawn(
    columns: list[list[float]], edges: list[tuple[int, int]], step: list[int] | None = None
) -> GraphTensors:
    """A graph written by hand. An edge says which transaction is spent and which one spends it."""
    ends = torch.tensor(edges, dtype=torch.long).reshape(-1, 2)
    return GraphTensors(
        columns=torch.tensor(columns, dtype=torch.float64),
        step=torch.tensor(step or [1] * len(columns)),
        spent=ends[:, 0],
        spender=ends[:, 1],
    )


def numbers(tensor: Tensor) -> list[int]:
    found: list[int] = tensor.numpy().tolist()  # the one of PyTorch says nothing about its type
    return found


def edges(graph: GraphTensors) -> list[tuple[int, int]]:
    """Who is spent and who spends it, one pair for each edge."""
    return list(zip(numbers(graph.spent), numbers(graph.spender), strict=True))


def only(graph: GraphTensors, kept: Tensor) -> GraphTensors:
    """Remove the other transactions, with their edges, as if they had never been there."""
    place = torch.cumsum(kept, 0) - 1
    inside = kept[graph.spent] & kept[graph.spender]
    return GraphTensors(
        columns=graph.columns[kept],
        step=graph.step[kept],
        spent=place[graph.spent[inside]],
        spender=place[graph.spender[inside]],
    )


def ancestors(graph: GraphTensors, node: int) -> Tensor:
    """Tell which transactions it spends from, directly or not, and itself."""
    seen = torch.arange(len(graph.columns)) == node
    for _ in range(len(seen)):
        seen[graph.spent[seen[graph.spender]]] = True
    return seen
