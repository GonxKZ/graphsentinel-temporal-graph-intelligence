"""Whether a transaction spends from one that is known to be illicit."""

import numpy as np

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.evaluation.strata import Scene, Stratum


def _split(graph: TransactionGraph, targets: Ints, _: Scene) -> Ints:
    """Use the classes known today, not when it was scored.

    Both belong to the same step, so at that moment nobody knew the class of either. It says where a model
    fails, and no model can read it.
    """
    known, illicit = graph.labels.select(np.arange(len(graph)))
    guilty = np.zeros(len(graph), dtype=np.int64)
    guilty[graph.spender[np.isin(graph.spent, known[illicit])]] = 1
    return guilty[targets]


STRATUM = Stratum(_split, ("no", "yes"), TransactionGraph)
