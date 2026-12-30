"""GAE and VGAE: they learn who spends from whom, without any class, and score what surprises them."""

import time
from pathlib import Path

import torch
from pydantic import Field
from torch import Tensor, nn
from torch.nn import functional

from graphsentinel.contracts.arrays import Floats, Ints
from graphsentinel.contracts.detectors import DetectorSpec, FitReport, TrainingWindow
from graphsentinel.contracts.timing import Moment, Strict, Timing
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.nn import saving
from graphsentinel.nn.depth import depth_measures
from graphsentinel.nn.encoder import GraphRecipe, TransactionEncoder
from graphsentinel.nn.graphs import GraphTensors, scaled, trim, within
from graphsentinel.nn.scaling import Scaling
from graphsentinel.nn.training import device, report, seeded, train
from graphsentinel.pretraining.edge_reconstruction import EdgeReconstruction, some, unrelated


class GraphAutoencoderParams(GraphRecipe):
    variational: bool = False
    held_out: float = Field(default=0.1, gt=0, lt=1)  # part of the edges, to see whether it can guess them
    masked: float = Field(default=0.5, ge=0, lt=1)  # part of the rest that it guesses in each epoch, unread
    others: int = Field(default=256, ge=1)  # transactions of the training that every one is compared with


class _Learnt(Strict):
    params: GraphAutoencoderParams
    timing: Timing
    scaling: Scaling


class Autoencoder(nn.Module):
    """Scores a transaction with its part of the loss: its edges, and pairs that are not an edge.

    It judges them with vectors that have read no edge: to the ones that have, even the strangest payment
    is obvious. The other pairs are always with the same transactions of the training, of other steps. The
    rest of its own step would do as well, but on arrival nobody can count on having it.
    """

    others: Tensor  # [others, hidden]: their vectors

    def __init__(self, columns: int, params: GraphAutoencoderParams, *, both_ways: bool) -> None:
        super().__init__()
        self.task = EdgeReconstruction(variational=params.variational, masked=params.masked)
        self.both_ways = both_ways
        self.encoder = TransactionEncoder(columns, params, both_ways=both_ways)
        self.decoder = self.task.head(self.encoder, columns)
        self.register_buffer("others", torch.zeros(params.others, params.hidden))

    def codes(self, graph: GraphTensors) -> Tensor:
        """Return the vectors that it compares. The variational one gives the centre, and draws nothing."""
        found: Tensor = self.decoder.mean(self.encoder(graph))
        return found

    def forward(self, graph: GraphTensors, places: Tensor) -> Tensor:
        """Return how badly it guesses the edges of each place, and whom it does not spend from."""
        codes, direction = self.codes(graph.alone()), self.decoder.direction
        own, count = codes[places], codes.new_zeros(len(codes))
        surprise = functional.softplus(-self.decoder.pairs(codes, graph.spent, graph.spender))
        total = count.index_add(0, graph.spender, surprise)
        count = count.index_add(0, graph.spender, torch.ones_like(surprise))
        false = functional.softplus(direction(own) @ self.others.T).mean(1)
        if self.both_ways:
            total = total.index_add(0, graph.spent, surprise)
            count = count.index_add(0, graph.spent, torch.ones_like(surprise))
            false = (false + functional.softplus(own @ direction(self.others).T).mean(1)) / 2
        return (total / count.clamp(min=1))[places] + false


def ranking(real: Tensor, others: Tensor) -> float:
    """Return how often a real edge gets more than another pair. A tie counts as half."""
    others, _ = torch.sort(others)
    below = torch.searchsorted(others, real) + torch.searchsorted(others, real, right=True)
    return float(below.double().mean()) / (2 * len(others))


def _network(learnt: _Learnt) -> Autoencoder:
    both_ways = learnt.timing.moment is Moment.CLOSE
    return Autoencoder(len(learnt.scaling.outputs), learnt.params, both_ways=both_ways)


class GraphAutoencoder:
    def __init__(
        self,
        params: GraphAutoencoderParams,
        timing: Timing,
        fitted: tuple[_Learnt, Autoencoder] | None = None,
    ) -> None:
        self._params = params
        self._timing = timing
        self._learnt = fitted

    @property
    def _fitted(self) -> tuple[_Learnt, Autoencoder]:
        if self._learnt is None:
            raise RuntimeError("the detector has not been fitted")
        return self._learnt

    def fit(self, data: TransactionGraph, window: TrainingWindow, *, seed: int) -> FitReport:
        started, params, generator = time.perf_counter(), self._params, seeded(seed)
        data = within(data, window)
        learnt = _Learnt(params=params, timing=self._timing, scaling=Scaling.fit(data.columns, data.names))
        network = _network(learnt).to(device())
        encoder, decoder = network.encoder, network.decoder
        graph = scaled(data, learnt.scaling, params.about_spent).without_answers()
        hidden = some(len(graph.spent), params.held_out, generator).to(device())
        shown = graph.keep(~hidden)
        progress = train(
            network,
            lambda _: [shown],
            lambda part: network.task.loss(encoder, decoder, part, generator),
            params,
        )
        with torch.no_grad():
            codes = network.codes(shown)
            real = decoder.pairs(codes, graph.spent[hidden], graph.spender[hidden])
            others = decoder.pairs(codes, *unrelated(graph, graph.step[graph.spent], generator))
            chosen = torch.randint(len(codes), (params.others,), generator=generator)
            network.others.copy_(network.codes(graph.alone())[chosen.to(device())])
            states = encoder.states(graph)
        diagnostics = {"held_out_ranking": ranking(real, others)} | depth_measures(
            states,
            network,
            graph,
            reach=1,
            both_ways=network.both_ways,
            generator=generator,
        )
        self._learnt = learnt, network
        return report(network, [progress], started, diagnostics)

    def logits(self, data: TransactionGraph, targets: Ints) -> Floats:
        """Return how strange each transaction looks. It is not a probability of anything."""
        learnt, network = self._fitted
        graph = scaled(data, learnt.scaling, learnt.params.about_spent).without_answers()
        small, places = trim(graph, torch.tensor(targets, device=device()), 1, both_ways=network.both_ways)
        with torch.no_grad():
            found: Tensor = network(small, places)
        return found.double().cpu().numpy()

    def save(self, folder: Path) -> None:
        saving.save(folder, *self._fitted)

    @classmethod
    def load(cls, folder: Path) -> "GraphAutoencoder":
        learnt, network = saving.load(folder, _Learnt, _network)
        return cls(learnt.params, learnt.timing, (learnt, network))


SPEC = DetectorSpec(
    world=TransactionGraph,
    params=GraphAutoencoderParams,
    quick=GraphAutoencoderParams(hidden=16, epochs=5, others=32),
    moments=frozenset(Moment),
    build=GraphAutoencoder,
    load=GraphAutoencoder.load,
)
