"""Transactions of Bitcoin. Elliptic says of some of them whether they are illicit."""

from graphsentinel.contracts.datasets import DatasetSpec, Publication
from graphsentinel.contracts.timing import Period
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.data import elliptic


def _steps(learn: int, first: int, last: int) -> Period:
    """Learn until the step `learn`, and score from `first` to `last`. The three are included."""
    return Period(train_start=1, train_end=learn + 1, score_start=first, score_end=last + 1)


SOURCE = DatasetSpec(
    world=TransactionGraph,
    load=elliptic.load,
    validation=(_steps(14, 15, 19), _steps(19, 20, 24), _steps(24, 25, 29), _steps(29, 30, 34)),
    # Two parts, because in step 43 a dark market closed. What the models had learnt stopped working then.
    test=(_steps(34, 35, 42), _steps(34, 43, 49)),
    # The licence lets nobody share what is made from the data: only aggregated metrics leave this machine.
    publication=Publication(licence="CC-BY-NC-ND-4.0", rows=False, weights=False),
    prepare=elliptic.prepare,
)
