"""What more layers do to a network: whether neighbours end up alike, and from how far something arrives.

Steps are separate graphs, so everything is measured inside each one and averaged afterwards.
"""

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import cast

import torch
from torch import Tensor

from graphsentinel.nn.graphs import GraphTensors, trim

type Scores = Callable[[GraphTensors, Tensor], Tensor]  # the logits of the transactions in those places


def dirichlet_energy(vectors: Tensor, graph: GraphTensors) -> float:
    """Average over the steps how much neighbours differ, as a part of the size of all the vectors.

    Near zero, neighbours are the same. Each vector is divided by the root of one plus its neighbours,
    whatever their direction. A step without edges has nothing to compare and is left out.
    """
    if not len(graph.spent):
        raise ValueError("there are no edges to measure the energy on")
    vectors, count = vectors.double(), int(graph.step.max()) + 1
    neighbours = torch.bincount(torch.cat([graph.spent, graph.spender]), minlength=len(vectors))
    scaled = vectors / (1 + neighbours).double().sqrt()[:, None]
    differences = (scaled[graph.spent] - scaled[graph.spender]).square().sum(1)
    apart = vectors.new_zeros(count).index_add(0, graph.step[graph.spent], differences)
    size = vectors.new_zeros(count).index_add(0, graph.step, vectors.square().sum(1))
    joined = torch.bincount(graph.step[graph.spent], minlength=count) > 0
    return float((apart[joined] / size[joined].clamp(min=torch.finfo(size.dtype).tiny)).mean())


def effective_rank(vectors: Tensor, step: Tensor) -> float:
    """Average over the steps in how many directions the vectors really vary.

    It is the exponential of the entropy of their singular values, once centred: 1 if all of them lie
    along one line, 0 if they are all the same.
    """
    ranks, sizes = list[Tensor](), torch.bincount(step)
    grouped = vectors[torch.argsort(step, stable=True)].double()
    for inside in torch.split(grouped, sizes[sizes > 0].cpu().numpy().tolist()):
        centred = inside - inside.mean(0)
        found = cast(Tensor, torch.linalg.svdvals(centred))  # pyright: ignore[reportUnknownMemberType]
        noise = inside.abs().max() * max(inside.shape) * torch.finfo(inside.dtype).eps
        found = found[found > noise]
        share = found / found.sum()
        ranks.append(torch.exp(-(share * share.log()).sum()) if len(found) else found.new_zeros(()))
    return float(torch.stack(ranks).mean())


def influence(
    scores: Scores,
    graph: GraphTensors,
    *,
    reach: int,
    both_ways: bool,
    generator: torch.Generator,
    hops: int = 3,
    rounds: int = 4,
) -> dict[int, float]:
    """Average the size of the gradient of a logit with respect to the columns at 0, 1, 2 and 3 hops.

    Each round draws one transaction with neighbours from every step. Steps do not touch each other, so
    one pass gives the gradients of all of them. `reach` is how far the network can see.
    """
    readers = torch.bincount(torch.cat([graph.spender, graph.spent]) if both_ways else graph.spender)
    readers = readers.nonzero()[:, 0]
    drawn = readers[torch.randperm(len(readers), generator=generator).to(readers.device)]
    drawn = drawn[torch.argsort(graph.step[drawn], stable=True)]
    sizes = torch.bincount(graph.step[drawn])
    first = torch.cumsum(sizes, 0) - sizes
    total, count = [0.0] * (hops + 1), [0] * (hops + 1)
    for turn in range(rounds):
        roots = drawn[first[sizes > turn] + turn]
        if len(roots):
            small, places = trim(graph, roots, max(reach, hops), both_ways=both_ways)
            columns = small.columns.clone().requires_grad_()
            (slope,) = torch.autograd.grad(scores(replace(small, columns=columns), places).sum(), columns)
            norm = slope.double().square().sum(1).sqrt()
            for hop, inside in enumerate(_rings(small, places, hops, both_ways)):
                total[hop] += float(norm[inside].sum())
                count[hop] += int(inside.sum())
    return {hop: total[hop] / count[hop] for hop in range(hops + 1) if count[hop]}


def depth_measures(
    states: Sequence[Tensor],
    scores: Scores,
    graph: GraphTensors,
    *,
    reach: int,
    both_ways: bool,
    generator: torch.Generator,
) -> dict[str, float]:
    """Return what every training notes down: energy and rank after each layer, and jacobian by distance."""
    found = dict[str, float]()
    for layer, vectors in enumerate(states, 1):
        if len(graph.spent):
            found[f"energy_layer_{layer}"] = dirichlet_energy(vectors, graph)
        found[f"rank_layer_{layer}"] = effective_rank(vectors, graph.step)
    slopes = influence(scores, graph, reach=reach, both_ways=both_ways, generator=generator)
    return found | {f"jacobian_hop_{hop}": size for hop, size in slopes.items()}


def _rings(graph: GraphTensors, roots: Tensor, hops: int, both_ways: bool) -> list[Tensor]:
    """Tell which transactions are exactly at 0, 1, 2… hops from the root of their step."""
    seen = torch.zeros(len(graph.step), dtype=torch.bool, device=graph.step.device)
    seen[roots] = True
    rings = [seen]
    for _ in range(hops):
        reached = torch.zeros_like(seen)
        reached[graph.spent[rings[-1][graph.spender]]] = True
        if both_ways:
            reached[graph.spender[rings[-1][graph.spent]]] = True
        rings.append(reached & ~seen)
        seen = seen | reached
    return rings
