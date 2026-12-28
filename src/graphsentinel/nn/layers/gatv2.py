"""GATv2: a mean of the neighbours whose weights depend on both ends, so each one ranks them its own way."""

from graphsentinel.nn import _pyg
from graphsentinel.nn.layers import LayerSpec

LAYER = LayerSpec(_pyg.gatv2)
