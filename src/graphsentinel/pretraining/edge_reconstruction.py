"""Rebuild who spends from whom: the graph autoencoder (GAE) and the variational one (VGAE)."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional

from graphsentinel.nn.graphs import Encoder, GraphTensors


def some(count: int, part: float, generator: torch.Generator) -> Tensor:
    """Mark that part of them at random, and one at least."""
    chosen = torch.zeros(count, dtype=torch.bool)
    chosen[torch.randperm(count, generator=generator)[: max(1, round(part * count))]] = True
    return chosen


def unrelated(graph: GraphTensors, steps: Tensor, generator: torch.Generator) -> tuple[Tensor, Tensor]:
    """Draw a pair inside each of those steps, and leave out the ones that are an edge."""
    nodes, sizes = len(graph.step), torch.bincount(graph.step)
    by_step, first = torch.argsort(graph.step, stable=True), torch.cumsum(sizes, 0) - sizes
    chance = torch.rand(2, len(steps), dtype=torch.float64, generator=generator).to(steps.device)
    pairs = by_step[first[steps] + (chance * sizes[steps]).long()]
    edge = torch.isin(pairs[0] * nodes + pairs[1], graph.spent * nodes + graph.spender)
    pairs = pairs[:, ~edge & (pairs[0] != pairs[1])]
    return pairs[0], pairs[1]


class EdgeDecoder(nn.Module):
    """Gives a pair the logit zᵤᵀ·W·zᵥ of v spending from u. Without W, the reverse would get the same."""

    def __init__(self, size: int, *, variational: bool) -> None:
        super().__init__()
        self.mean = nn.Linear(size, size) if variational else nn.Identity()
        self.spread = nn.Linear(size, size) if variational else None  # the logarithm of the deviation
        self.direction = nn.Linear(size, size, bias=False)

    def pairs(self, codes: Tensor, spent: Tensor, spender: Tensor) -> Tensor:
        return (codes[spent] * self.direction(codes[spender])).sum(1)

    def codes(self, vectors: Tensor) -> tuple[Tensor, Tensor]:
        """Return z and how far each one is from saying nothing, which only the variational one measures.

        Its z is drawn from a normal with the source of chance of the dropout, on the device itself.
        """
        mean: Tensor = self.mean(vectors)
        if self.spread is None:
            return mean, vectors.new_zeros(len(vectors))
        spread: Tensor = self.spread(vectors)
        divergence = (mean.square() + (2 * spread).exp() - 2 * spread - 1).sum(1) / 2
        return mean + torch.randn_like(mean) * spread.exp(), divergence

    def forward(
        self, vectors: Tensor, graph: GraphTensors, asked: Tensor, generator: torch.Generator
    ) -> Tensor:
        """Return the error with those edges and as many other pairs, plus what the variational one pays."""
        codes, divergence = self.codes(vectors)
        spent, spender = graph.spent[asked], graph.spender[asked]
        real = self.pairs(codes, spent, spender)
        others = self.pairs(codes, *unrelated(graph, graph.step[spent], generator))
        error = functional.binary_cross_entropy_with_logits(
            torch.cat([real, others]), torch.cat([torch.ones_like(real), torch.zeros_like(others)])
        )
        return error + (divergence / torch.bincount(graph.step)[graph.step]).mean()


@dataclass(frozen=True, slots=True)
class EdgeReconstruction:
    """Without a mask, the encoder reads every edge and has to rebuild them all."""

    variational: bool = False
    masked: float = 0  # part of the edges that it does not read each time. Then it is only asked about them

    def head(self, encoder: Encoder, columns: int) -> EdgeDecoder:
        return EdgeDecoder(encoder.hidden, variational=self.variational)

    def loss(
        self, encoder: Encoder, head: nn.Module, batch: GraphTensors, generator: torch.Generator
    ) -> Tensor:
        if not len(batch.spent):
            raise ValueError("there are no edges to rebuild")
        batch = batch.without_answers()
        asked = some(len(batch.spent), self.masked or 1, generator).to(batch.spent.device)
        found: Tensor = head(encoder(batch.keep(~asked) if self.masked else batch), batch, asked, generator)
        return found


PRETEXT = EdgeReconstruction()
