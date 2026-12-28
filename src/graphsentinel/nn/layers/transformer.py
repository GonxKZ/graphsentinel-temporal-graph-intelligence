"""Attention with queries, keys and values over the neighbours, and a gate for what it says of itself."""

from graphsentinel.nn import _pyg
from graphsentinel.nn.layers import LayerSpec

LAYER = LayerSpec(_pyg.transformer)
