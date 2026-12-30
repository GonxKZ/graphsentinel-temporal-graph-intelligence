"""How many transactions of its step are joined to one, whichever of both spends."""

from typing import Final

import numpy as np

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.evaluation.strata import Scene, Stratum
from graphsentinel.evaluation.strata._counts import named, placed

STARTS: Final = (1, 3, 10)


def _split(graph: TransactionGraph, targets: Ints, _: Scene) -> Ints:
    ends = np.concatenate([graph.spent, graph.spender])
    return placed(np.bincount(ends, minlength=len(graph))[targets], STARTS)


STRATUM = Stratum(_split, named(STARTS), TransactionGraph)
