"""Every transaction keeps its number of neighbours, but they are others of its step.

If a model works just as well, it only needed to know how many there were.
"""

from dataclasses import replace
from typing import Final

import numpy as np

from graphsentinel.contracts.arrays import Ints, Mask
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.evaluation.controls import Control

ROUNDS: Final = 100  # a few are enough, unless the step has too few edges to join them in another way


def _apply(graph: TransactionGraph, seed: int) -> TransactionGraph:
    rng, spender = np.random.default_rng(seed), graph.spender.copy()
    step = graph.time[spender]
    order = np.argsort(step, kind="stable")
    for edges in np.split(order, np.flatnonzero(np.diff(step[order])) + 1):
        spender[edges] = _dealt(graph.spent[edges], spender[edges], rng)
    return replace(graph, spender=spender)


def _dealt(spent: Ints, spender: Ints, rng: np.random.Generator) -> Ints:
    """Deal the spenders of a step, and deal again those that would change the number of neighbours."""
    spender = rng.permutation(spender)
    for _ in range(ROUNDS):
        spoilt = np.flatnonzero(_spoilt(spent, spender))
        if not len(spoilt):
            break
        some = np.union1d(spoilt, rng.integers(len(spender), size=len(spoilt)))
        spender[some] = rng.permutation(spender[some])
    return spender


def _spoilt(spent: Ints, spender: Ints) -> Mask:
    """Find the edges that join a transaction with itself, or once more with the same one."""
    pairs = np.sort(np.stack([spent, spender]), axis=0)
    _, first = np.unique(pairs, axis=1, return_index=True)
    again = np.ones(len(spent), dtype=np.bool_)
    again[first] = False
    return again | (spent == spender)


CONTROL = Control(_apply, "both", TransactionGraph)
