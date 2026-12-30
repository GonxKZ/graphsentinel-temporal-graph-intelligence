"""The measures of depth, against graphs of four transactions worked out by hand."""

import math
from dataclasses import replace

import pytest
import torch
from torch import Tensor

from graphsentinel.nn.depth import depth_measures, dirichlet_energy, effective_rank, influence
from graphsentinel.nn.encoder import EncoderParams, TransactionClassifier
from graphsentinel.nn.graphs import GraphTensors
from graphsentinel.nn.training import seeded
from tests.unit.nn.graphs import doubled, drawn

# Transaction 2 spends from 0 and 1, and transaction 3 from 2: they have 1, 1, 3 and 1 neighbours.
STAR = drawn([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]], [(0, 2), (1, 2), (2, 3)])


def measured(network: TransactionClassifier, graph: GraphTensors) -> dict[str, float]:
    encoder = network.double().eval().encoder
    with torch.no_grad():
        states = encoder.states(graph)
    return depth_measures(
        states,
        lambda part, places: network(part)[places],
        graph,
        reach=encoder.hops,
        both_ways=encoder.both_ways,
        generator=seeded(0),
    )


def beside(first: GraphTensors, second: GraphTensors) -> GraphTensors:
    """Put two graphs in one, each in its own step."""
    size = len(first.columns)
    return GraphTensors(
        columns=torch.cat([first.columns, second.columns]),
        step=torch.cat([first.step, second.step + 1]),
        spent=torch.cat([first.spent, second.spent + size]),
        spender=torch.cat([first.spender, second.spender + size]),
    )


def test_the_energy_of_four_transactions() -> None:
    """Divided by the root of one plus the neighbours, the vectors are (1/√2, 0), (0, 1/√2), (½, ½) and 0.

    The squares of the three differences are 1 - 1/√2, twice, and ½. The squares of the vectors add up to 4.
    """
    expected = (2 * (1 - 1 / math.sqrt(2)) + 1 / 2) / 4
    assert dirichlet_energy(STAR.columns, STAR) == pytest.approx(expected, abs=1e-12)
    assert dirichlet_energy(100 * STAR.columns, STAR) == pytest.approx(expected, abs=1e-12)


def test_neighbours_that_are_equal_have_no_energy() -> None:
    pairs = drawn([[1.0], [1.0], [5.0], [5.0]], [(0, 1), (3, 2)])
    assert dirichlet_energy(pairs.columns, pairs) == 0


@pytest.mark.parametrize(
    ("columns", "expected"),
    [
        ([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], 2),  # two directions that weigh the same
        ([[2.0, 0.0], [-2.0, 0.0], [0.0, 1.0], [0.0, -1.0]], 3 / 2 ** (2 / 3)),  # one, twice as much
        ([[3.0, 4.0], [6.0, 8.0], [0.0, 0.0], [-3.0, -4.0]], 1),  # all along one line
        ([[0.1, 0.7]] * 3, 0),  # and without any difference, although their mean is not exact
    ],
)
def test_the_effective_rank_of_a_few_transactions(columns: list[list[float]], expected: float) -> None:
    vectors = torch.tensor(columns, dtype=torch.float64)
    step = torch.ones(len(vectors), dtype=torch.int64)
    for moved in (vectors, 10 * vectors + 3):  # neither the size nor the centre count
        assert effective_rank(moved, step) == pytest.approx(expected, abs=1e-9)


def test_each_step_is_measured_on_its_own() -> None:
    far = replace(STAR, columns=STAR.columns.flip(0) + 50)
    both = beside(STAR, far)
    energies = [dirichlet_energy(one.columns, one) for one in (STAR, far)]
    ranks = [effective_rank(one.columns, one.step) for one in (STAR, far)]
    assert dirichlet_energy(both.columns, both) == pytest.approx(sum(energies) / 2)
    assert effective_rank(both.columns, both.step) == pytest.approx(sum(ranks) / 2)


ALONE = replace(STAR, spent=STAR.spent[:0], spender=STAR.spender[:0])


def test_a_step_without_edges_has_no_energy_to_average() -> None:
    both = beside(STAR, ALONE)
    assert dirichlet_energy(both.columns, both) == dirichlet_energy(STAR.columns, STAR)


def test_without_any_edge_there_is_nothing_to_compare() -> None:
    with pytest.raises(ValueError, match="no edges"):
        dirichlet_energy(ALONE.columns, ALONE)
    network = TransactionClassifier(2, EncoderParams(hidden=8), both_ways=True)
    assert set(measured(network, ALONE)) == {"rank_layer_1", "rank_layer_2"}


@pytest.mark.parametrize("both_ways", [False, True], ids=["arrival", "close"])
def test_the_jacobian_by_distance(both_ways: bool) -> None:
    """In a chain, what each one passes on is halved at every hop, so the answer is known: 5 / 2^hops."""
    chain = drawn([[0.0, 0.0]] * 6, [(node, node + 1) for node in range(5)])

    def halving(graph: GraphTensors, places: Tensor) -> Tensor:
        own = message = graph.columns @ torch.tensor([3.0, 4.0]).double()
        for _ in range(5):
            passed = torch.zeros_like(own).index_add(0, graph.spender, message[graph.spent] / 2)
            message, own = passed, own + passed
        return own[places]

    found = influence(halving, chain, reach=5, both_ways=both_ways, generator=seeded(0), rounds=6)
    size = {0: 5, 1: 2.5, 2: 1.25, 3: 0.625}
    # At close the ones that come later are at the same distance, and they do not move it at all.
    share = {hops: 1 if hops == 0 else 1 / 2 for hops in size} if both_ways else dict.fromkeys(size, 1)
    assert found == pytest.approx({hops: size[hops] * share[hops] for hops in size})


def test_a_network_of_two_layers_does_not_reach_three_hops() -> None:
    seeded(0)
    network = TransactionClassifier(8, EncoderParams(hidden=16), both_ways=True)
    found = measured(network, doubled(steps=2))
    assert found["jacobian_hop_0"] > found["jacobian_hop_1"] > found["jacobian_hop_2"] > 0
    assert found["jacobian_hop_3"] == 0


def test_the_measures_have_a_name_for_each_layer_and_each_hop() -> None:
    seeded(0)
    network = TransactionClassifier(8, EncoderParams(hidden=16, layers=3), both_ways=False)
    found = measured(network, doubled(steps=2))
    expected = {f"{name}_layer_{layer}" for name in ("energy", "rank") for layer in (1, 2, 3)}
    assert set(found) == expected | {f"jacobian_hop_{hops}" for hops in range(4)}
    assert all(math.isfinite(value) for value in found.values())
