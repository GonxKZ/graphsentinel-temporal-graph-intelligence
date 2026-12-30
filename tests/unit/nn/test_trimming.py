"""Learning from a part of the graph has to be the same as learning from all of it."""

from dataclasses import replace

import pytest
import torch
from torch import Tensor, nn

from graphsentinel.nn.encoder import EncoderParams, TransactionClassifier
from graphsentinel.nn.graphs import GraphTensors, trim
from graphsentinel.nn.training import seeded
from tests.unit.nn.graphs import LAYER_NAMES, doubled, drawn

both_moments = pytest.mark.parametrize("both_ways", [False, True], ids=["arrival", "close"])
CHAIN = drawn([[0.0], [1.0], [2.0], [3.0], [4.0]], [(0, 1), (1, 2), (2, 3), (3, 4)])


def gradient(network: nn.Module, graph: GraphTensors, places: Tensor) -> Tensor:
    network.zero_grad()
    logits: Tensor = network(graph)
    classes = (torch.arange(len(places)) % 3 == 0).double()
    torch.autograd.backward(nn.functional.binary_cross_entropy_with_logits(logits[places], classes))
    return torch.cat([one.grad.flatten() for one in network.parameters() if one.grad is not None])


@both_moments
@pytest.mark.parametrize("layers", [1, 2, 3])
@pytest.mark.parametrize("layer", LAYER_NAMES)
def test_the_gradient_is_the_one_of_the_whole_graph(layer: str, layers: int, both_ways: bool) -> None:
    seeded(0)
    params = EncoderParams(layer=layer, layers=layers, hidden=16, dropout=0)
    network = TransactionClassifier(8, params, both_ways=both_ways).double()
    graph, targets = doubled(steps=3), torch.tensor([3, 17, 38, 60, 61, 119])
    small, places = trim(graph, targets, network.encoder.hops, both_ways=both_ways)
    assert len(small.columns) < len(graph.columns)
    whole, part = gradient(network, graph, targets), gradient(network, small, places)
    torch.testing.assert_close(part, whole, rtol=0, atol=1e-13 * whole.abs().max().item())


@pytest.mark.parametrize(
    ("hops", "both_ways", "nodes", "edges"),
    [
        (0, True, [2], []),
        (1, False, [1, 2], [(0, 1)]),
        (2, False, [0, 1, 2], [(0, 1), (1, 2)]),
        (1, True, [1, 2, 3], [(0, 1), (1, 2)]),
        (2, True, [0, 1, 2, 3, 4], [(0, 1), (1, 2), (2, 3), (3, 4)]),
    ],
)
def test_it_keeps_what_can_reach_the_target(
    hops: int, both_ways: bool, nodes: list[int], edges: list[tuple[int, int]]
) -> None:
    small, places = trim(CHAIN, torch.tensor([2]), hops, both_ways=both_ways)
    torch.testing.assert_close(small.columns, torch.tensor(nodes).double()[:, None])
    assert small.columns[places].item() == 2
    ends = torch.stack([small.spent, small.spender], 1)
    assert torch.equal(ends, torch.tensor(edges, dtype=torch.long).reshape(-1, 2))


def test_an_edge_between_two_transactions_at_the_border_takes_no_message() -> None:
    triangle = drawn([[0.0], [1.0], [2.0]], [(0, 2), (1, 2), (0, 1)])
    small, _ = trim(triangle, torch.tensor([2]), 1, both_ways=True)
    assert len(small.columns) == 3
    assert len(small.spent) == 2


def test_each_target_keeps_its_place_also_if_it_is_repeated() -> None:
    targets = torch.tensor([4, 1, 4, 0])
    small, places = trim(CHAIN, targets, 0, both_ways=False)
    assert torch.equal(small.columns[places, 0], targets.double())


@both_moments
def test_trimming_twice_still_counts_every_edge_for_the_normalisation(both_ways: bool) -> None:
    seeded(0)
    params = EncoderParams(layer="gcn", layers=1, hidden=16, dropout=0)
    network = TransactionClassifier(8, params, both_ways=both_ways).double()
    graph, target = doubled(steps=1), torch.tensor([20])
    once, first = trim(graph, target, 2, both_ways=both_ways)
    twice, place = trim(once, first, 1, both_ways=both_ways)
    assert 0 < len(twice.spent) < len(once.spent)
    torch.testing.assert_close(network(twice)[place], network(graph)[target], rtol=0, atol=1e-12)


def test_an_edge_that_is_removed_later_does_not_count_for_the_normalisation() -> None:
    """Explainers remove edges from the trimmed graph, and it must be as if they had never existed."""
    seeded(0)
    params = EncoderParams(layer="gcn", hidden=16, dropout=0)
    network = TransactionClassifier(8, params, both_ways=True).double()
    graph, target = doubled(steps=1), torch.tensor([20])
    small, place = trim(graph, target, 2, both_ways=True)
    touches = (small.spender == place) | (small.spent == place)
    without = replace(small, spent=small.spent[~touches], spender=small.spender[~touches])
    whole = (graph.spender == target) | (graph.spent == target)
    expected = network(replace(graph, spent=graph.spent[~whole], spender=graph.spender[~whole]))
    assert touches.any()
    torch.testing.assert_close(network(without)[place], expected[target], rtol=0, atol=1e-12)


def test_trimming_keeps_what_the_columns_are_about() -> None:
    graph = replace(CHAIN, about_spent=torch.tensor([True]))
    small, _ = trim(graph, torch.tensor([2]), 1, both_ways=True)
    assert small.about_spent is graph.about_spent
    assert not small.without_answers().columns.any()
    assert CHAIN.without_answers() is CHAIN  # nobody said that there was anything to hide
