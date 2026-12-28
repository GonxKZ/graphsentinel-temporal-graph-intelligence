"""The block that every layer shares, so that two networks only differ in the layer that is compared."""

from pydantic import Field
from torch import Tensor, nn
from torch.nn import functional

from graphsentinel.contracts.timing import Strict
from graphsentinel.nn.graphs import Encoder, GraphTensors
from graphsentinel.nn.layers import LAYERS


class EncoderParams(Strict):
    layer: str = "sage"  # any module of `nn.layers`
    layers: int = Field(default=2, ge=1)
    hidden: int = Field(default=128, ge=4, multiple_of=4)  # the layers with attention split it in four heads
    dropout: float = Field(default=0.5, ge=0, lt=1)
    residual: bool = True


class TransactionEncoder(Encoder):
    """h ← h + Dropout(ReLU(LayerNorm(enter(h) + leave(h)))), once per layer.

    `enter` reads what a transaction spends from and `leave` who spends it, each with its own weights.
    On arrival nobody has spent it yet, and there is no `leave`. The norm looks at one transaction at a
    time: one that looked at the batch would mix steps that have nothing to do with each other.
    """

    def __init__(self, columns: int, params: EncoderParams, *, both_ways: bool) -> None:
        super().__init__()
        spec, places = LAYERS.load(params.layer), range(params.layers)
        self.hidden = params.hidden
        self.hops = params.layers if spec.edges else 0  # how far the vector of a transaction can see
        self.both_ways = both_ways and spec.edges
        self.counts = spec.counts
        self.residual = params.residual
        self.start = nn.Linear(columns, params.hidden)
        self.enter = nn.ModuleList(spec.build(params.hidden) for _ in places)
        self.leave = nn.ModuleList(spec.build(params.hidden) for _ in places if self.both_ways)
        self.norms = nn.ModuleList(nn.LayerNorm(params.hidden) for _ in places)
        self.dropout = nn.Dropout(params.dropout)

    def states(self, graph: GraphTensors) -> list[Tensor]:
        """Return the vectors of all the transactions after each layer."""
        h, found = functional.relu(self.start(graph.columns)), list[Tensor]()
        entering, leaving = (graph.spent, graph.spender), (graph.spender, graph.spent)
        if self.counts and graph.left_out is not None:
            entering, leaving = (*entering, graph.left_out[:, 0]), (*leaving, graph.left_out[:, 1])
        for place, norm in enumerate(self.norms):
            read: Tensor = self.enter[place](h, *entering)
            if self.both_ways:
                read = read + self.leave[place](h, *leaving)
            new: Tensor = self.dropout(functional.relu(norm(read)))
            h = h + new if self.residual else new
            found.append(h)
        return found

    def forward(self, graph: GraphTensors) -> Tensor:
        return self.states(graph)[-1]


class TransactionClassifier(nn.Module):
    """An encoder and the readout that turns each vector into a logit."""

    def __init__(self, columns: int, params: EncoderParams, *, both_ways: bool) -> None:
        super().__init__()
        self.encoder = TransactionEncoder(columns, params, both_ways=both_ways)
        self.readout = nn.Linear(params.hidden, 1)

    def forward(self, graph: GraphTensors) -> Tensor:
        found: Tensor = self.readout(self.encoder(graph))
        return found.squeeze(1)
