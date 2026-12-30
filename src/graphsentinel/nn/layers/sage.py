"""GraphSAGE: one matrix for the transaction and another for the mean of its neighbours."""

from graphsentinel.nn import _pyg
from graphsentinel.nn.layers import LayerSpec

LAYER = LayerSpec(_pyg.sage)
