"""The layers of PyTorch Geometric that the project uses. No other module imports that library (ADR 0003)."""

import warnings

import torch
from torch import Tensor, nn

with (
    warnings.catch_warnings(),
    torch.random.fork_rng(range(torch.cuda.device_count())),  # pyright: ignore[reportUnknownMemberType]
):
    # Version 2.8.1 calls torch.jit.script while it loads, and PyTorch 2.15 warns that it will disappear.
    # If a test runs it on a GPU, it also draws random numbers there. A training loads it after fixing the
    # seed, so without `fork_rng` the first one of a process would not be the same as the next.
    warnings.simplefilter("ignore", FutureWarning)
    from torch_geometric.nn import (  # pyright: ignore[reportMissingTypeStubs]  # it brings no types
        GATv2Conv,
        GCNConv,
        GINConv,
        SAGEConv,
        TransformerConv,
    )

HEADS = 4


class Convolution(nn.Module):
    """Calls a layer of the library as layer(h, source, target): each target reads its sources."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, h: Tensor, source: Tensor, target: Tensor, weight: Tensor | None = None) -> Tensor:
        edges = torch.stack([source, target])
        found: Tensor = self.inner(h, edges) if weight is None else self.inner(h, edges, weight)
        return found


def weighted_sum(size: int) -> Convolution:
    """The matrix of a GCN, without its normalisation: whoever calls it gives the weight of each edge."""
    return Convolution(GCNConv(size, size, normalize=False))


def sage(size: int) -> Convolution:
    return Convolution(SAGEConv(size, size))


def gatv2(size: int) -> Convolution:
    return Convolution(GATv2Conv(size, size // HEADS, heads=HEADS))


def gin(size: int) -> Convolution:
    perceptron = nn.Sequential(nn.Linear(size, size), nn.ReLU(), nn.Linear(size, size))
    return Convolution(GINConv(perceptron, train_eps=True))


def transformer(size: int) -> Convolution:
    return Convolution(TransformerConv(size, size // HEADS, heads=HEADS, beta=True))
