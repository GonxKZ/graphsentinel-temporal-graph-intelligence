"""Each layer, against the formula of `docs/matematicas/redes.md` written with whole matrices.

They fix which end of an edge reads the other, and what changes the day that the library does.
"""

import math
from collections.abc import Callable

import pytest
import torch
from torch import Tensor, nn

from graphsentinel.nn.encoder import EncoderParams, TransactionEncoder
from graphsentinel.nn.layers import LAYERS
from graphsentinel.nn.training import seeded
from tests.unit.nn.graphs import doubled, drawn

SIZE, HEADS = 8, 4


def weights(layer: nn.Module) -> Callable[[str], Tensor]:
    """Read the parameters by the end of their name, whatever wraps the layer."""
    found = {name.split("inner.")[-1]: one.detach() for name, one in layer.named_parameters()}
    return found.__getitem__


def gcn(w: Callable[[str], Tensor], h: Tensor, reads: Tensor) -> Tensor:
    itself = reads + torch.eye(len(h)).double()
    scale = itself.sum(1).rsqrt()
    return (scale[:, None] * itself * scale) @ h @ w("lin.weight").T + w("bias")


def sage(w: Callable[[str], Tensor], h: Tensor, reads: Tensor) -> Tensor:
    mean = reads @ h / reads.sum(1, keepdim=True).clamp(min=1)
    return h @ w("lin_r.weight").T + mean @ w("lin_l.weight").T + w("lin_l.bias")


def gin(w: Callable[[str], Tensor], h: Tensor, reads: Tensor) -> Tensor:
    total = (1 + w("eps")) * h + reads @ h
    return torch.relu(total @ w("nn.0.weight").T + w("nn.0.bias")) @ w("nn.2.weight").T + w("nn.2.bias")


def attention(scores: Tensor, reads: Tensor, values: Tensor) -> Tensor:
    """Average the values with the softmax of the scores [heads, target, source] over what each one reads."""
    share = torch.softmax(scores.masked_fill(reads == 0, -math.inf), 2).nan_to_num()
    return (share @ values).transpose(0, 1).flatten(1)


def split(vectors: Tensor) -> Tensor:
    """[nodes, size] -> [heads, nodes, size of a head]"""
    return vectors.reshape(len(vectors), HEADS, -1).transpose(0, 1)


def gatv2(w: Callable[[str], Tensor], h: Tensor, reads: Tensor) -> Tensor:
    source = split(h @ w("lin_l.weight").T + w("lin_l.bias"))
    target = split(h @ w("lin_r.weight").T + w("lin_r.bias"))
    both = nn.functional.leaky_relu(target[:, :, None] + source[:, None], 0.2)
    scores = (both * w("att").transpose(0, 1)[:, :, None]).sum(3)
    return attention(scores, reads + torch.eye(len(h)).double(), source) + w("bias")


def transformer(w: Callable[[str], Tensor], h: Tensor, reads: Tensor) -> Tensor:
    query, key, value, own = (
        h @ w(f"lin_{name}.weight").T + w(f"lin_{name}.bias") for name in ("query", "key", "value", "skip")
    )
    scores = split(query) @ split(key).transpose(1, 2) / math.sqrt(SIZE // HEADS)
    read = attention(scores, reads, split(value))
    gate = torch.sigmoid(torch.cat([read, own, read - own], 1) @ w("lin_beta.weight").T)
    return gate * own + (1 - gate) * read


FORMULAS = {"gcn": gcn, "sage": sage, "gatv2": gatv2, "gin": gin, "transformer": transformer}


@pytest.mark.parametrize("name", FORMULAS)
def test_a_layer_computes_its_formula(name: str) -> None:
    graph = doubled(steps=2)
    seeded(0)
    layer = LAYERS.load(name).build(SIZE).double()
    if name == "gin":
        nn.init.constant_(layer.get_parameter("inner.eps"), 0.3)  # it starts at zero, which would hide it
    reads = torch.zeros(len(graph.columns), len(graph.columns)).double()
    reads[graph.spender, graph.spent] = 1  # who spends reads what it spends from
    found: Tensor = layer(graph.columns, graph.spent, graph.spender)
    expected = FORMULAS[name](weights(layer), graph.columns, reads)
    torch.testing.assert_close(found, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("residual", [True, False])
def test_what_a_layer_reads_is_added_to_the_vector_only_with_the_residual_connection(residual: bool) -> None:
    seeded(0)
    params = EncoderParams(layer="sage", layers=3, hidden=SIZE, residual=residual)
    encoder = TransactionEncoder(2, params, both_ways=True).double().eval()
    for one in (*encoder.enter.parameters(), *encoder.leave.parameters()):
        nn.init.zeros_(one)
    graph = drawn([[1.0, 2.0], [3.0, -1.0]], [(0, 1)])
    start = torch.relu(encoder.start(graph.columns))
    expected = start if residual else torch.zeros_like(start)
    assert start.any()
    for vectors in encoder.states(graph):
        torch.testing.assert_close(vectors, expected)


def test_dropout_only_touches_what_the_layer_adds() -> None:
    seeded(0)
    params = EncoderParams(layer="none", layers=1, hidden=400, dropout=0.5)
    encoder = TransactionEncoder(2, params, both_ways=False).double()
    graph = drawn([[1.0, 2.0]], [])
    start = torch.relu(encoder.start(graph.columns))
    whole: Tensor = encoder.eval()(graph) - start
    dropped: Tensor = encoder.train()(graph) - start
    kept = dropped != 0
    torch.testing.assert_close(dropped[kept], 2 * whole[kept])
    assert kept.sum().item() == pytest.approx((whole != 0).sum().item() / 2, rel=0.2)
