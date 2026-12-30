"""The task of rebuilding the edges, on graphs where the right answer is known."""

import math
from dataclasses import replace

import pytest
import torch
from torch import Tensor, nn
from torch.distributions import Normal, kl_divergence

from graphsentinel.nn.encoder import EncoderParams, TransactionEncoder
from graphsentinel.nn.graphs import Encoder, GraphTensors
from graphsentinel.nn.training import Recipe, seeded, train
from graphsentinel.pretraining import PRETEXTS, Pretext
from graphsentinel.pretraining.edge_reconstruction import (
    PRETEXT,
    EdgeDecoder,
    EdgeReconstruction,
    unrelated,
)
from tests.unit.nn.graphs import doubled, drawn, edges, numbers

RECIPE = Recipe(epochs=60, learning_rate=0.01, weight_decay=0)
KINDS = {
    "gae": EdgeReconstruction(),
    "vgae": EdgeReconstruction(variational=True),
    "masked": EdgeReconstruction(masked=0.5),
}
every_kind = pytest.mark.parametrize("task", KINDS.values(), ids=KINDS)


def encoder(columns: int = 8, *, both_ways: bool = False) -> TransactionEncoder:
    params = EncoderParams(hidden=32, layers=1, dropout=0)
    return TransactionEncoder(columns, params, both_ways=both_ways).double()


def learnt(task: EdgeReconstruction, graph: GraphTensors) -> tuple[TransactionEncoder, EdgeDecoder]:
    generator = seeded(0)
    network = encoder(graph.columns.shape[1])
    head = task.head(network, graph.columns.shape[1]).double()
    train(
        nn.ModuleList([network, head]),
        lambda _: [graph],
        lambda batch: task.loss(network, head, batch, generator),
        RECIPE,
    )
    return network, head


def test_the_task_is_found_by_its_name() -> None:
    assert "edge_reconstruction" in PRETEXTS.names()
    assert PRETEXTS.load("edge_reconstruction") is PRETEXT
    assert isinstance(PRETEXT, Pretext)
    assert not PRETEXT.variational


@pytest.mark.parametrize("shuffled", [False, True])
def test_the_pairs_to_reject_are_of_the_same_step_and_not_an_edge(shuffled: bool) -> None:
    """Steps of six transactions, with ten edges among their thirty pairs: a careless draw soon hits one."""
    generator = torch.Generator().manual_seed(0)
    pairs = [(a, b) for a in range(6) for b in range(6) if a < b and (a + b) % 3]
    payments = [(a + start, b + start) for start in (0, 6, 12) for a, b in pairs]
    graph = drawn([[0.0]] * 18, payments, step=[1] * 6 + [2] * 6 + [4] * 6)
    if shuffled:  # nothing asks for the transactions to be sorted by step
        order = torch.randperm(18, generator=generator)
        place = torch.argsort(order)
        graph = replace(graph, step=graph.step[order], spent=place[graph.spent], spender=place[graph.spender])
    real, seen = set(edges(graph)), set[tuple[int, int]]()
    for _ in range(200):
        spent, spender = unrelated(graph, graph.step[graph.spent], generator)
        assert torch.equal(graph.step[spent], graph.step[spender])
        assert 0 < len(spent) <= len(real)
        seen |= set(zip(numbers(spent), numbers(spender), strict=True))
    everyone = {(a, b) for a in range(18) for b in range(18) if a != b and graph.step[a] == graph.step[b]}
    assert seen == everyone - real  # and any other pair can come out


@every_kind
def test_it_learns_who_spends_from_whom(task: EdgeReconstruction) -> None:
    """An inner product would give the same to a payment and to its reverse."""
    graph = doubled(steps=3)
    network, head = learnt(task, graph)
    with torch.no_grad():
        codes = head.mean(network(graph))
        real = head.pairs(codes, graph.spent, graph.spender)
        reverse = head.pairs(codes, graph.spender, graph.spent)
        others = head.pairs(codes, *unrelated(graph, graph.step[graph.spent], seeded(1)))
    assert (real > reverse).double().mean() > 0.8
    assert real.mean() > 0.5
    assert max(reverse.mean(), others.mean()) < 0


@every_kind
def test_the_columns_that_hold_the_answer_are_hidden(task: EdgeReconstruction) -> None:
    graph = doubled(steps=2)
    about_spent = torch.arange(8) >= 5
    graph = replace(graph, about_spent=about_spent)
    noise = torch.where(about_spent, 100 * torch.randn_like(graph.columns), graph.columns)
    seeded(0)
    network = encoder()
    head = task.head(network, 8).double()

    def loss(columns: Tensor) -> float:
        return float(task.loss(network, head, replace(graph, columns=columns), seeded(1)).detach())

    assert loss(graph.columns) == loss(noise)
    assert loss(graph.columns) != loss(graph.columns.roll(1, 0))  # the others are read


class Noting(Encoder):
    """Writes down the edges that it reads, and says nothing of the transactions."""

    def __init__(self) -> None:
        super().__init__()
        self.hidden = 1
        self.read = list[set[tuple[int, int]]]()

    def forward(self, graph: GraphTensors) -> Tensor:
        self.read.append(set(edges(graph)))
        return torch.zeros(len(graph.step), 1)


class Asked(nn.Module):
    """Writes down the edges that it is asked about."""

    def __init__(self) -> None:
        super().__init__()
        self.edges = list[set[tuple[int, int]]]()

    def forward(self, vectors: Tensor, graph: GraphTensors, asked: Tensor, _: torch.Generator) -> Tensor:
        self.edges.append(set(edges(graph.keep(asked))))
        return vectors.sum()


@pytest.mark.parametrize("masked", [0, 0.25, 0.9999])
def test_it_is_only_asked_about_the_edges_that_it_has_not_read(masked: float) -> None:
    """Unless none is masked: then it rebuilds what it reads, as the first graph autoencoder did."""
    graph, generator = doubled(steps=2), seeded(0)
    everything, encoder, head = set(edges(graph)), Noting(), Asked()
    for _ in range(3):
        EdgeReconstruction(masked=masked).loss(encoder, head, graph, generator)
    for read, asked in zip(encoder.read, head.edges, strict=True):
        assert read | asked == everything
        assert read & asked == (set[tuple[int, int]]() if masked else everything)
        assert len(asked) == round((masked or 1) * len(everything))
    assert (head.edges[0] == head.edges[1]) is (masked != 0.25)  # it draws them again each time


def test_the_variational_one_draws_its_vectors() -> None:
    seeded(0)
    head = EdgeDecoder(3, variational=True).double()
    assert head.spread is not None
    vectors = torch.randn(1, 3).double()
    mean, deviation = head.mean(vectors), head.spread(vectors).exp()
    codes, _ = head.codes(vectors.expand(40_000, -1))
    torch.testing.assert_close(codes.mean(0), mean[0], rtol=0, atol=0.03)
    torch.testing.assert_close(codes.std(0), deviation[0], rtol=0.03, atol=0)


def test_the_variational_one_pays_for_what_its_vectors_say() -> None:
    """Apart from the error of the edges, it pays the divergence from a normal over the size of the step."""
    graph = doubled(steps=2, size=30)
    task = EdgeReconstruction(variational=True)
    seeded(0)
    network = encoder()
    head = task.head(network, 8).double()
    assert head.spread is not None
    nn.init.zeros_(head.direction.weight)  # every pair gets a zero, and its error is the logarithm of two
    with torch.no_grad():
        vectors = network(graph)
        drawn_from = Normal(head.mean(vectors), head.spread(vectors).exp())
        wanted = kl_divergence(drawn_from, Normal(0, 1)).sum(1).mean() / 30
        found = task.loss(network, head, graph, seeded(1))
    assert found.item() == pytest.approx(wanted.item() + math.log(2), rel=1e-9)


def test_a_graph_without_edges_has_nothing_to_rebuild() -> None:
    graph = drawn([[1.0], [2.0]], [])
    network = encoder(1)
    with pytest.raises(ValueError, match="no edges"):
        PRETEXT.loss(network, PRETEXT.head(network, 1).double(), graph, seeded(0))
