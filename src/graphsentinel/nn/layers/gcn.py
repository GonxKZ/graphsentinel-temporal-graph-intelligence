"""GCN: a sum over itself and its neighbours, where a transaction with many of them weighs less."""

import torch
from torch import Tensor, nn

from graphsentinel.nn import _pyg
from graphsentinel.nn.layers import LayerSpec


class Normalised(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.sum = _pyg.weighted_sum(size)

    def forward(self, h: Tensor, source: Tensor, target: Tensor, left_out: Tensor | None = None) -> Tensor:
        itself = torch.arange(len(h), device=h.device)
        degree = torch.bincount(target, minlength=len(h)) + (0 if left_out is None else left_out)
        scale = (1 + degree).to(h.dtype).rsqrt()
        source, target = torch.cat([source, itself]), torch.cat([target, itself])
        found: Tensor = self.sum(h, source, target, scale[source] * scale[target])
        return found


LAYER = LayerSpec(Normalised, counts=True)
