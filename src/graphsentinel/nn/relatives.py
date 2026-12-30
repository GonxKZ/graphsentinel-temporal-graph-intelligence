"""The sequence that stands for each transaction, itself and its nearest relatives, and who reads it."""

import itertools
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final, Self, cast

import torch
from pydantic import Field, model_validator
from torch import Tensor, nn

from graphsentinel.contracts.timing import Strict
from graphsentinel.nn.graphs import GraphTensors

FAR: Final = 15  # from here on, all the hops share a vector


@dataclass(frozen=True, slots=True)
class Relatives:
    """A row for each target: itself, its ancestors and, at close, its descendants."""

    place: Tensor  # [targets, length]: position in the graph
    bond: Tensor  # [targets, length]: 0 itself, 1 to FAR hops to an ancestor, and FAR more to a descendant
    there: Tensor  # [targets, length]: false where nobody was left

    def take(self, rows: Tensor) -> "Relatives":
        return Relatives(self.place[rows], self.bond[rows], self.there[rows])


def relatives(graph: GraphTensors, targets: Tensor, limit: int, *, both_ways: bool) -> Relatives:
    """Look for up to `limit` transactions on each side, the nearest first.

    When not all the ones at the same distance fit, the first of the data get in.
    """
    sides = [(graph.spender, graph.spent), (graph.spent, graph.spender)][: 1 + both_ways]
    shape = (len(targets), 1 + limit * len(sides))
    place, bond = targets.new_zeros(shape), targets.new_zeros(shape)
    there = torch.zeros(shape, dtype=torch.bool, device=targets.device)
    place[:, 0] = targets
    there[:, 0] = True
    for side, (here, beyond) in enumerate(sides):
        for hop, row, rank, node in _walk(targets, here, beyond, len(graph.step), limit):
            column = 1 + side * limit + rank
            place[row, column] = node
            bond[row, column] = side * FAR + min(hop, FAR)
            there[row, column] = True
    return Relatives(place, bond, there)


def _walk(
    targets: Tensor, here: Tensor, beyond: Tensor, nodes: int, limit: int
) -> Iterator[tuple[int, Tensor, Tensor, Tensor]]:
    """Go along the edges one hop each time, from all the targets at once.

    It yields the hop and who is new at it: the row of its target, its place in that row and its position.
    """
    degree = torch.bincount(here, minlength=nodes)
    ends, first = beyond[torch.argsort(here, stable=True)], torch.cumsum(degree, 0) - degree
    row, node = torch.arange(len(targets), device=targets.device), targets
    seen, have = row * nodes + node, torch.zeros_like(targets)
    for hop in itertools.count(1):
        times = degree[node]
        before = torch.cumsum(times, 0) - times
        edge = torch.arange(int(times.sum()), device=targets.device) + torch.repeat_interleave(
            first[node] - before, times
        )
        found = torch.repeat_interleave(row, times) * nodes + ends[edge]
        new = cast(Tensor, torch.unique(found))  # pyright: ignore[reportUnknownMemberType]  # untyped
        new = new[~torch.isin(new, seen)]
        row = new // nodes
        new_ones = torch.bincount(row, minlength=len(targets))
        rank = (
            torch.arange(len(row), device=targets.device) + (have - torch.cumsum(new_ones, 0) + new_ones)[row]
        )
        fits = rank < limit
        row, rank, new = row[fits], rank[fits], new[fits]
        if not len(row):
            return
        node = new % nodes
        yield hop, row, rank, node
        have = have + torch.bincount(row, minlength=len(targets))
        goes_on = have[row] < limit
        row, node = row[goes_on], node[goes_on]
        active = torch.bincount(row, minlength=len(targets)) > 0
        seen = torch.cat([seen, new])
        seen = seen[active[seen // nodes]]


class TransformerParams(Strict):
    hidden: int = Field(default=64, ge=1)
    heads: int = Field(default=4, ge=1)
    layers: int = Field(default=2, ge=1)
    dropout: float = Field(default=0.2, ge=0, lt=1)
    relatives: int = Field(default=32, ge=1)  # at most, on each side

    @model_validator(mode="after")
    def _splits(self) -> Self:
        if self.hidden % self.heads:
            raise ValueError("the heads have to share out the hidden units")
        return self


class RelativesTransformer(nn.Module):
    """Attention among a transaction and its relatives. The answer is read in its own place."""

    def __init__(self, columns: int, params: TransformerParams, *, both_ways: bool) -> None:
        super().__init__()
        self.start = nn.Linear(columns, params.hidden)
        self.bond = nn.Embedding(1 + FAR * (1 + both_ways), params.hidden)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                params.hidden,
                params.heads,
                2 * params.hidden,
                params.dropout,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(params.layers)
        )
        self.norm = nn.LayerNorm(params.hidden)
        self.readout = nn.Linear(params.hidden, 1)

    def states(self, columns: Tensor, who: Relatives) -> list[Tensor]:
        """Return the vectors of the targets after each layer."""
        h, found = self.start(columns[who.place]) + self.bond(who.bond), list[Tensor]()
        for layer in self.layers:
            h: Tensor = layer(h, src_key_padding_mask=~who.there)
            found.append(h[:, 0])
        return found

    def forward(self, columns: Tensor, who: Relatives) -> Tensor:
        logits: Tensor = self.readout(self.norm(self.states(columns, who)[-1]))
        return logits[:, 0]
