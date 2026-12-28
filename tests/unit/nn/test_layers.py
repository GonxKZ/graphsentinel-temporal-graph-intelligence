"""What every layer keeps, whatever it computes, and what each one computes."""

from dataclasses import replace

import pytest
import torch
from torch import Tensor, nn

from graphsentinel.errors import UserError
from graphsentinel.nn.encoder import EncoderParams, TransactionClassifier
from graphsentinel.nn.graphs import GraphTensors
from graphsentinel.nn.layers import LAYERS
from graphsentinel.nn.training import seeded
from tests.unit.nn.graphs import LAYER_NAMES, ancestors, doubled, drawn, only

every_layer = pytest.mark.parametrize("layer", LAYER_NAMES)
both_moments = pytest.mark.parametrize("both_ways", [False, True], ids=["arrival", "close"])


def classifier(
    layer: str, *, both_ways: bool, layers: int = 2, residual: bool = True
) -> TransactionClassifier:
    seeded(0)
    params = EncoderParams(layer=layer, layers=layers, hidden=16, dropout=0, residual=residual)
    return TransactionClassifier(8, params, both_ways=both_ways).double()


def change_with_later_steps(network: nn.Module, last: int = 2) -> float:
    """Compare the gradient of a loss that stops at `last`, with and without the later steps in the graph."""
    whole = doubled()
    found: list[Tensor] = []
    for graph in (whole, only(whole, whole.step <= last)):
        network.zero_grad()
        logits: Tensor = network(graph)
        counted = graph.step <= last
        classes = (graph.columns[counted, 0] > 0).double()
        torch.autograd.backward(nn.functional.binary_cross_entropy_with_logits(logits[counted], classes))
        found.append(torch.cat([one.grad.flatten() for one in network.parameters() if one.grad is not None]))
    return ((found[0] - found[1]).square().sum() / found[1].square().sum()).sqrt().item()


def test_the_family_has_the_six_layers() -> None:
    assert LAYERS.names() == LAYER_NAMES


@both_moments
@every_layer
def test_later_steps_do_not_move_the_gradient(layer: str, both_ways: bool) -> None:
    assert change_with_later_steps(classifier(layer, both_ways=both_ways)) < 1e-12


def test_a_batch_normalisation_would_let_later_steps_move_it() -> None:
    network = classifier("sage", both_ways=True)
    network.encoder.norms[0] = nn.BatchNorm1d(16).double()
    assert change_with_later_steps(network) > 1e-3


@both_moments
@every_layer
def test_a_step_scores_the_same_alone_and_with_others(layer: str, both_ways: bool) -> None:
    network, whole = classifier(layer, both_ways=both_ways), doubled()
    for step in (1, 3):
        alone: Tensor = network(only(whole, whole.step == step))
        together: Tensor = network(whole)[whole.step == step]
        torch.testing.assert_close(alone, together, rtol=0, atol=1e-12)


@both_moments
@every_layer
def test_reordering_the_transactions_reorders_the_scores(layer: str, both_ways: bool) -> None:
    network, graph = classifier(layer, both_ways=both_ways), doubled()
    order, edges = torch.randperm(len(graph.columns)), torch.randperm(len(graph.spent))
    place = torch.argsort(order)
    moved = GraphTensors(
        columns=graph.columns[order],
        step=graph.step[order],
        spent=place[graph.spent[edges]],
        spender=place[graph.spender[edges]],
    )
    torch.testing.assert_close(network(moved), network(graph)[order], rtol=0, atol=1e-12)


@every_layer
def test_on_arrival_only_what_it_spends_from_moves_a_score(layer: str) -> None:
    network, graph = classifier(layer, both_ways=False), doubled(steps=1)
    whole: Tensor = network(graph)
    for node in range(0, len(graph.columns), 5):
        kept = ancestors(graph, node)
        alone: Tensor = network(only(graph, kept))
        place = int(kept[:node].sum())
        torch.testing.assert_close(alone[place], whole[node], rtol=0, atol=1e-12)


@pytest.mark.parametrize("layer", [name for name in LAYER_NAMES if name != "none"])
def test_at_close_who_spends_it_moves_a_score_too(layer: str) -> None:
    graph = drawn([[float(node + column) for column in range(8)] for node in range(3)], [(0, 1), (1, 2)])
    later = replace(graph, columns=graph.columns + torch.tensor([[0.0], [0.0], [1.0]]))
    for both_ways in (False, True):
        network = classifier(layer, both_ways=both_ways)
        assert bool(network(graph)[1] == network(later)[1]) is not both_ways


def test_without_edges_both_moments_are_the_same_network() -> None:
    graph = doubled()
    arrival, close = (classifier("none", both_ways=both_ways) for both_ways in (False, True))
    alone = replace(graph, spent=graph.spent[:0], spender=graph.spender[:0])
    torch.testing.assert_close(arrival(graph), close(alone), rtol=0, atol=0)


def test_a_layer_that_does_not_exist_is_named() -> None:
    with pytest.raises(UserError, match="gat3"):
        classifier("gat3", both_ways=False)
