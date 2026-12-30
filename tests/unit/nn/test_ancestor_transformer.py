"""The sequence of each transaction, against a walk written step by step, and the network that reads it."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from torch import Tensor

from graphsentinel.contracts.detectors import TrainingWindow
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.data.synthetic import synthetic_transactions
from graphsentinel.detectors.ancestor_transformer import AncestorTransformer, AncestorTransformerParams
from graphsentinel.nn.graphs import GraphTensors
from graphsentinel.nn.relatives import FAR, RelativesTransformer, TransformerParams, relatives
from graphsentinel.nn.training import seeded
from tests.support.ranking import average_precision
from tests.unit.nn.graphs import doubled, drawn, edges, numbers

both_moments = pytest.mark.parametrize("both_ways", [False, True], ids=["arrival", "close"])


def walk(start: int, links: list[tuple[int, int]], count: int) -> list[tuple[int, int]]:
    """Go from one transaction to the next, hop after hop: those of the same hop, in the order of the data."""
    found, seen, last, hop = list[tuple[int, int]](), {start}, {start}, 0
    while last:
        hop += 1
        last = {there for here, there in links if here in last} - seen
        seen |= last
        found += [(node, hop) for node in sorted(last)]
    return found[:count]


@both_moments
@pytest.mark.parametrize("count", [1, 3, 32])
def test_a_sequence_holds_the_nearest_relatives(count: int, both_ways: bool) -> None:
    graph = doubled(steps=3, size=60)
    targets = torch.tensor([5, 59, 179, 100, 100])
    found = relatives(graph, targets, count, both_ways=both_ways)
    sides = [[(spender, spent) for spent, spender in edges(graph)], edges(graph)][: 1 + both_ways]
    assert found.place.shape == found.bond.shape == found.there.shape == (5, 1 + count * len(sides))
    lengths = list[int]()
    for row, target in enumerate(numbers(targets)):
        expected = [(target, 0)]
        for side, links in enumerate(sides):
            expected += [(node, min(hop, FAR) + side * FAR) for node, hop in walk(target, links, count)]
        there = found.there[row]
        seen = zip(numbers(found.place[row][there]), numbers(found.bond[row][there]), strict=True)
        assert list(seen) == expected
        assert found.there[row, 0]  # it always starts with itself
        lengths.append(len(expected))
    assert max(lengths) > min(lengths)


def test_a_long_chain_stops_at_the_limit_and_stops_counting_hops() -> None:
    chain = drawn([[0.0]] * 40, [(node, node + 1) for node in range(39)])
    found = relatives(chain, torch.tensor([39]), 32, both_ways=False)
    assert numbers(found.place[0]) == list(range(39, 6, -1))
    assert numbers(found.bond[0]) == [min(hop, FAR) for hop in range(33)]


@both_moments
def test_reordering_the_transactions_does_not_change_who_is_near(both_ways: bool) -> None:
    graph, count = doubled(steps=2), 64  # more than there are, so that nobody is left out
    order = torch.randperm(len(graph.step), generator=torch.Generator().manual_seed(0))
    place = torch.argsort(order)
    moved = GraphTensors(graph.columns[order], graph.step[order], place[graph.spent], place[graph.spender])
    targets = torch.arange(len(order))
    first = relatives(graph, targets, count, both_ways=both_ways)
    second = relatives(moved, place[targets], count, both_ways=both_ways)

    def bonds(found: Tensor, bond: Tensor, there: Tensor, names: Tensor) -> list[set[tuple[int, int]]]:
        return [
            {(int(names[one]), int(hop)) for one, hop, some in zip(*row, strict=True) if some}
            for row in zip(found, bond, there, strict=True)
        ]

    assert bonds(first.place, first.bond, first.there, targets) == bonds(
        second.place, second.bond, second.there, order
    )


def test_an_empty_place_is_not_read() -> None:
    """The ones that are left over point to the first transaction, which has nothing to do with the rest."""
    seeded(0)
    params = TransformerParams(hidden=8, relatives=4)
    network = RelativesTransformer(1, params, both_ways=True).double().eval()
    graph = drawn([[0.0], [1.0], [2.0]], [(1, 2)])
    who = relatives(graph, torch.tensor([1, 2]), 4, both_ways=True)
    plain, stranger, relative = (
        network(graph.columns + torch.tensor(change).double()[:, None], who).detach()
        for change in ([0, 0, 0], [5, 0, 0], [0, 5, 0])
    )
    assert torch.equal(plain, stranger)
    assert (plain != relative).all()


@pytest.mark.parametrize("moment", list(Moment))
def test_it_reads_the_ancestors(moment: Moment) -> None:
    """With the same recipe and nobody to look at, it is a plain network. The relatives have to pay off."""
    data = synthetic_transactions(1, steps=18, size=400)
    window = TrainingWindow(loss_start=1, loss_end=13, labels_before=13)
    targets, illicit = data.labels.select(data.between(13, 19))
    alone = replace(data, spent=data.spent[:0], spender=data.spender[:0])
    found = list[float]()
    for world in (data, alone):
        params = AncestorTransformerParams(hidden=32, epochs=30, batch=128, relatives=8)
        detector = AncestorTransformer(params, Timing(moment=moment))
        detector.fit(world.before(13), window, seed=0)
        found.append(average_precision(illicit, detector.logits(world, targets)))
    assert found[1] > 3 * illicit.mean()
    assert found[0] > found[1] + 0.05, found


def test_the_batch_does_not_change_a_score() -> None:
    data = synthetic_transactions(3, steps=6, size=60)
    window = TrainingWindow(loss_start=1, loss_end=5, labels_before=5)
    detector = AncestorTransformer(
        AncestorTransformerParams(hidden=16, epochs=1, batch=64), Timing(moment=Moment.CLOSE)
    )
    report = detector.fit(data, window, seed=0)
    targets = data.between(3, 7)
    whole = detector.logits(data, targets)
    parts = np.concatenate([detector.logits(data, targets[start : start + 7]) for start in range(0, 240, 7)])
    np.testing.assert_allclose(parts, whole, rtol=0, atol=1e-5)
    assert set(report.diagnostics) == {
        *(f"{name}_layer_{place}" for name in ("energy", "rank") for place in (1, 2)),
        *(f"jacobian_hop_{hops}" for hops in range(4)),
    }


def test_the_heads_share_out_the_vector() -> None:
    with pytest.raises(ValidationError, match="share out"):
        AncestorTransformerParams(hidden=30, heads=4)
