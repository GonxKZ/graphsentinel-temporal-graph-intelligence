"""Transactions that spend from others inside each step, generated here."""

from graphsentinel.contracts.datasets import DatasetSpec, LoadOptions, Publication
from graphsentinel.contracts.timing import Period
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.data.synthetic import synthetic_transactions


def _load(_: LoadOptions) -> TransactionGraph:
    return synthetic_transactions(1)


SOURCE = DatasetSpec(
    world=TransactionGraph,
    load=_load,
    validation=tuple(Period(train_start=1, train_end=t, score_start=t, score_end=t + 2) for t in (5, 7)),
    test=(Period(train_start=1, train_end=9, score_start=9, score_end=13),),
    publication=Publication(licence="MIT", rows=True, weights=True),
    synthetic=True,
)
