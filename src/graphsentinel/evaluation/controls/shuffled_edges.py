"""Every transaction keeps its number of neighbours, but they are others of its step.

If a model works just as well, it only needed to know how many there were.
"""

from dataclasses import replace

import numpy as np

from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.evaluation.controls import Control


def _apply(graph: TransactionGraph, seed: int) -> TransactionGraph:
    step = graph.time[graph.spender]
    mixed = np.random.default_rng(seed).permutation(len(step))
    spender = np.empty_like(graph.spender)
    spender[np.argsort(step, kind="stable")] = graph.spender[mixed[np.argsort(step[mixed], kind="stable")]]
    return replace(graph, spender=spender)


CONTROL = Control(_apply, "both", TransactionGraph)
