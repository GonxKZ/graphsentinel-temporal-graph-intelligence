"""The most recent events first, without asking the model."""

from graphsentinel.contracts.arrays import Floats
from graphsentinel.explain.cases import Case
from graphsentinel.explain.rankers import RankerSpec


def _rank(case: Case, _: int) -> Floats:
    return -case.attributes["age"]


RANKER = RankerSpec[Case](_rank, needs=("age",))
