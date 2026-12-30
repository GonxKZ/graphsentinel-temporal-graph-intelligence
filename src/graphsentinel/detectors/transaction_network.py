"""A graph network that scores transactions. The layer is a parameter, and the rest is the same for all."""

import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Self

import torch
from pydantic import Field, model_validator
from torch import Tensor, nn

from graphsentinel.contracts.arrays import Floats, Ints
from graphsentinel.contracts.detectors import DetectorSpec, FitReport, TrainingWindow
from graphsentinel.contracts.timing import Moment, Strict, Timing
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.nn import saving
from graphsentinel.nn.depth import depth_measures
from graphsentinel.nn.encoder import GraphRecipe, TransactionClassifier, one_of
from graphsentinel.nn.graphs import GraphTensors, scaled, trim, within
from graphsentinel.nn.losses import LossName, class_loss
from graphsentinel.nn.scaling import Scaling
from graphsentinel.nn.training import Progress, device, report, seeded, train
from graphsentinel.pretraining import PRETEXTS


class TransactionNetworkParams(GraphRecipe):
    """The tasks learn from every transaction of the training, whether its class is known or not."""

    loss: LossName = "cross_entropy"
    pretext: Annotated[str, one_of(PRETEXTS)] | None = None  # the encoder learns it before any class
    pretext_epochs: int = Field(default=200, ge=1)
    frozen: bool = False  # the classes only teach the readout
    auxiliary: Annotated[str, one_of(PRETEXTS)] | None = None  # one more term of the loss
    auxiliary_weight: float = Field(default=0.1, ge=0)

    @model_validator(mode="after")
    def _possible(self) -> Self:
        if self.frozen and self.auxiliary is not None:
            raise ValueError("a frozen encoder cannot learn an auxiliary task")
        return self


class _Learnt(Strict):
    params: TransactionNetworkParams
    timing: Timing
    scaling: Scaling
    correction: float


def _network(learnt: _Learnt) -> TransactionClassifier:
    both_ways = learnt.timing.moment is Moment.CLOSE
    return TransactionClassifier(len(learnt.scaling.outputs), learnt.params, both_ways=both_ways)


class TransactionNetwork:
    def __init__(
        self,
        params: TransactionNetworkParams,
        timing: Timing,
        fitted: tuple[_Learnt, TransactionClassifier] | None = None,
    ) -> None:
        self._params = params
        self._timing = timing
        self._learnt = fitted

    @property
    def _fitted(self) -> tuple[_Learnt, TransactionClassifier]:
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
        network, graph = _network(learnt).to(device()), scaled(data, learnt.scaling, params.about_spent)
        stages, diagnostics = list[Progress](), dict[str, float]()
        if params.pretext is not None:
            head, task = _task(params.pretext, network, graph, generator)
            recipe = params.model_copy(update={"epochs": params.pretext_epochs})
            both = nn.ModuleList([network.encoder, head])
            stages.append(train(both, lambda _: [graph], lambda _: task(), recipe))
            diagnostics["pretext_loss"] = stages[-1].losses[-1]
        places = torch.tensor(targets, device=device())
        stages.append(self._classes(network, graph, places, lambda found: loss(found, wanted), generator))
        with torch.no_grad():
            states = network.encoder.states(graph)
        diagnostics |= depth_measures(
            states,
            lambda part, chosen: network(part)[chosen],
            graph,
            reach=network.encoder.hops,
            both_ways=network.encoder.both_ways,
            generator=generator,
        )
        self._learnt = learnt, network
        return report(network, stages, started, diagnostics)

    def _classes(
        self,
        network: TransactionClassifier,
        graph: GraphTensors,
        targets: Tensor,
        loss: Callable[[Tensor], Tensor],
        generator: torch.Generator,
    ) -> Progress:
        """Learn the classes with the whole network, alone or next to a task, or only with its readout."""
        params, encoder, readout = self._params, network.encoder, network.readout
        small, places = trim(graph, targets, encoder.hops, both_ways=encoder.both_ways)
        if params.frozen:
            encoder.eval().requires_grad_(False)
            vectors: Tensor = encoder(small)[places]
            return train(readout, lambda _: [vectors], lambda rows: loss(readout(rows)[:, 0]), params)
        if params.auxiliary is None or not params.auxiliary_weight:
            return train(network, lambda _: [small], lambda part: loss(network(part)[places]), params)
        head, task = _task(params.auxiliary, network, graph, generator)
        return train(
            nn.ModuleList([network, head]),
            lambda _: [small],
            lambda part: loss(network(part)[places]) + params.auxiliary_weight * task(),
            params,
        )

    def logits(self, data: TransactionGraph, targets: Ints) -> Floats:
        learnt, network = self._fitted
        graph = scaled(data, learnt.scaling, learnt.params.about_spent)
        small, places = trim(
            graph,
            torch.tensor(targets, device=device()),
            network.encoder.hops,
            both_ways=network.encoder.both_ways,
        )
        with torch.no_grad():
            found: Tensor = network(small)[places]
        return found.double().cpu().numpy() + learnt.correction

    def save(self, folder: Path) -> None:
        saving.save(folder, *self._fitted)

    @classmethod
    def load(cls, folder: Path) -> "TransactionNetwork":
        learnt, network = saving.load(folder, _Learnt, _network)
        return cls(learnt.params, learnt.timing, (learnt, network))


def _task(
    name: str, network: TransactionClassifier, graph: GraphTensors, generator: torch.Generator
) -> tuple[nn.Module, Callable[[], Tensor]]:
    """Return what a task puts on top of the encoder, and its loss with the whole graph."""
    task = PRETEXTS.load(name)
    head = task.head(network.encoder, graph.columns.shape[1]).to(device())
    return head, lambda: task.loss(network.encoder, head, graph, generator)


SPEC = DetectorSpec(
    world=TransactionGraph,
    params=TransactionNetworkParams,
    quick=TransactionNetworkParams(hidden=16, epochs=5),
    moments=frozenset(Moment),
    build=TransactionNetwork,
    load=TransactionNetwork.load,
)
