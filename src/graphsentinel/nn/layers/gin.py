"""GIN: a perceptron over a plain sum. Unlike a mean, it can count neighbours."""

from graphsentinel.nn import _pyg
from graphsentinel.nn.layers import LayerSpec

LAYER = LayerSpec(_pyg.gin)
