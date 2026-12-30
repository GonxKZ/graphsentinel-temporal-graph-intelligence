"""A transformer that reads each transaction as a sequence: itself and its nearest relatives in the graph."""

import time
from pathlib import Path
from typing import Final

import torch
from pydantic import Field

from graphsentinel.contracts.arrays import Floats, Ints
from graphsentinel.contracts.detectors import DetectorSpec, FitReport, TrainingWindow
from graphsentinel.contracts.timing import Moment, Strict, Timing
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.nn import saving
from graphsentinel.nn.depth import depth_measures
from graphsentinel.nn.graphs import scaled, within
from graphsentinel.nn.losses import LossName, class_loss
from graphsentinel.nn.relatives import RelativesTransformer, TransformerParams, relatives
from graphsentinel.nn.scaling import Scaling
from graphsentinel.nn.training import Recipe, device, report, seeded, shuffled, train

ROWS: Final = 4096  # that go through the network at once when it only has to score


class AncestorTransformerParams(TransformerParams, Recipe):
    epochs: int = Field(default=40, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0)
    weight_decay: float = Field(default=1e-2, ge=0)
    batch: int = Field(default=1024, ge=1)
    loss: LossName = "cross_entropy"


class _Learnt(Strict):
    params: AncestorTransformerParams
    timing: Timing
    scaling: Scaling
    correction: float


def _network(learnt: _Learnt) -> RelativesTransformer:
    both_ways = learnt.timing.moment is Moment.CLOSE
    return RelativesTransformer(len(learnt.scaling.outputs), learnt.params, both_ways=both_ways)


class AncestorTransformer:
    def __init__(
        self,
        params: AncestorTransformerParams,
        timing: Timing,
        fitted: tuple[_Learnt, RelativesTransformer] | None = None,
    ) -> None:
        self._params = params
        self._timing = timing
        self._both_ways = timing.moment is Moment.CLOSE
        self._learnt = fitted

    @property
    def _fitted(self) -> tuple[_Learnt, RelativesTransformer]:
        if self._learnt is None:
            raise RuntimeError("the detector has not been fitted")
        return self._learnt

    def fit(self, data: TransactionGraph, window: TrainingWindow, *, seed: int) -> FitReport:
        started, params, generator = time.perf_counter(), self._params, seeded(seed)
        data = within(data, window)
        targets, illicit = window.targets(data)
        wanted = torch.tensor(illicit, device=device())
        loss, correction = class_loss(params.loss, wanted)
        learnt = _Learnt(
            params=params,
            timing=self._timing,
            scaling=Scaling.fit(data.columns, data.names),
            correction=correction,
        )
        network, graph = _network(learnt).to(device()), scaled(data, learnt.scaling)
        limit, both_ways = params.relatives, self._both_ways
        who = relatives(graph, torch.tensor(targets, device=device()), limit, both_ways=both_ways)
        rows = torch.arange(len(targets), device=device())
        progress = train(
            network,
            lambda _: shuffled(rows, params.batch, generator),
            lambda some: loss(network(graph.columns, who.take(some)), wanted[some]),
            params,
        )
        everyone = torch.arange(len(graph.step), device=device())
        who = relatives(graph, everyone, limit, both_ways=both_ways)
        with torch.no_grad():
            parts = [network.states(graph.columns, who.take(some)) for some in torch.split(everyone, ROWS)]
        diagnostics = depth_measures(
            [torch.cat(layer) for layer in zip(*parts, strict=True)],
            lambda part, places: network(part.columns, relatives(part, places, limit, both_ways=both_ways)),
            graph,
            reach=limit,
            both_ways=both_ways,
            generator=generator,
        )
        self._learnt = learnt, network
        return report(network, [progress], started, diagnostics)

    def logits(self, data: TransactionGraph, targets: Ints) -> Floats:
        learnt, network = self._fitted
        graph, places = scaled(data, learnt.scaling), torch.tensor(targets, device=device())
        who = relatives(graph, places, learnt.params.relatives, both_ways=self._both_ways)
        rows = torch.arange(len(places), device=device())
        with torch.no_grad():
            found = [network(graph.columns, who.take(some)) for some in torch.split(rows, ROWS)]
        return torch.cat(found).double().cpu().numpy() + learnt.correction

    def save(self, folder: Path) -> None:
        saving.save(folder, *self._fitted)

    @classmethod
    def load(cls, folder: Path) -> "AncestorTransformer":
        learnt, network = saving.load(folder, _Learnt, _network)
        return cls(learnt.params, learnt.timing, (learnt, network))


SPEC = DetectorSpec(
    world=TransactionGraph,
    params=AncestorTransformerParams,
    quick=AncestorTransformerParams(hidden=16, epochs=2, batch=128, relatives=8),
    moments=frozenset(Moment),
    build=AncestorTransformer,
    load=AncestorTransformer.load,
)
