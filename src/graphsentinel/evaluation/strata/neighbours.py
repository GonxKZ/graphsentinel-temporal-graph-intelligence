"""How many transactions of its step are joined to one, whichever of both spends.

Spending two outputs of the same transaction does not make two neighbours.
"""

from typing import Final

import numpy as np

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.evaluation.strata import Scene, Stratum
from graphsentinel.evaluation.strata._counts import named, placed

STARTS: Final = (1, 3, 10)


def _split(graph: TransactionGraph, targets: Ints, _: Scene) -> Ints:
    pairs = np.sort(np.stack([graph.spent, graph.spender]), axis=0)
    others = np.unique(pairs[:, pairs[0] < pairs[1]], axis=1)
    return placed(np.bincount(others.ravel(), minlength=len(graph))[targets], STARTS)


STRATUM = Stratum(_split, named(STARTS), TransactionGraph)
