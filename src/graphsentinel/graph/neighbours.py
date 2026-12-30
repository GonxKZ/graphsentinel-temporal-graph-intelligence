"""What the neighbours of each transaction look like, for the models that read a table."""

from collections.abc import Sequence

import numpy as np
from scipy import sparse

from graphsentinel.contracts.arrays import Columns
from graphsentinel.contracts.timing import Moment
from graphsentinel.contracts.transactions import TransactionGraph


def neighbour_names(names: Sequence[str], hops: int) -> tuple[str, ...]:
    """Name the columns of `neighbour_means`, in the same order."""
    means = [f"hop{hop}_{name}" for hop in range(1, hops + 1) for name in names]
    return (*names, *(["neighbours", *means] if means else []))


def neighbour_means(graph: TransactionGraph, moment: Moment, hops: int) -> Columns:
    """Append how many neighbours each transaction has and the mean of their columns, hop after hop.

    On arrival its neighbours are the transactions that it spends from; at
    close, also those that spend from it. A mean counts only what is known, so
    it is null, and not zero, when there is nobody at that distance.
    """
    if not hops:
        return graph.columns
    ones = np.ones(len(graph.spent), dtype=np.float64)
    reach = sparse.csr_array((ones, (graph.spender, graph.spent)), shape=(len(graph), len(graph)))
    if moment is Moment.CLOSE:
        reach = (reach + reach.T).tocsr()
    reach.data[:] = 1  # spending two outputs of the same transaction does not make two neighbours
    found: list[Columns] = [graph.columns, np.asarray(reach.sum(axis=1), dtype=np.float32)[:, None]]
    last = graph.columns.astype(np.float64)
    for _ in range(hops):
        known = np.asarray(reach @ (~np.isnan(last)).astype(np.float64))
        total = np.asarray(reach @ np.nan_to_num(last))
        last = np.where(known > 0, total / np.maximum(known, 1), np.nan)
        found.append(last.astype(np.float32))
    return np.concatenate(found, axis=1)
