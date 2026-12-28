"""Bitcoin-like data: a separate directed graph for each time step."""

from dataclasses import dataclass, replace
from typing import Self

import numpy as np

from graphsentinel.contracts.arrays import Columns, Ints
from graphsentinel.contracts.labels import Labels


@dataclass(frozen=True, slots=True)
class TransactionGraph:
    """Transactions of one or several steps. An edge says that `spender` spends an output of `spent`.

    Both ends of an edge belong to the same step, so steps never exchange information.
    """

    time: Ints  # step
    columns: Columns  # [transactions, names]
    names: tuple[str, ...]
    spent: Ints
    spender: Ints
    labels: Labels

    def __post_init__(self) -> None:
        if not len(self.time) == len(self.columns) == len(self.labels):
            raise ValueError("time, columns and labels need one row for each transaction")
        if self.columns.shape[1] != len(self.names):
            raise ValueError("every one of the columns needs a name")
        if len(self.spent) != len(self.spender) or np.any(self.spent < 0) or np.any(self.spender < 0):
            raise ValueError("an edge needs the positions of its two transactions")
        if np.any(self.time[self.spent] != self.time[self.spender]):
            raise ValueError("an edge joins two different steps")
        if np.any(np.diff(self.time) < 0):
            raise ValueError("transactions must be sorted by step")

    def __len__(self) -> int:
        return len(self.time)

    def before(self, instant: int) -> Self:
        end = int(np.searchsorted(self.time, instant, side="left"))
        inside = self.spent < end
        return type(self)(
            time=self.time[:end].copy(),
            columns=self.columns[:end].copy(),
            names=self.names,
            spent=self.spent[inside],
            spender=self.spender[inside],
            labels=self.labels.take(np.arange(end)),
        )

    def between(self, start: int, end: int) -> Ints:
        first, last = np.searchsorted(self.time, [start, end], side="left")
        return np.arange(first, last, dtype=np.int64)

    def with_labels(self, labels: Labels) -> Self:
        return replace(self, labels=labels)
