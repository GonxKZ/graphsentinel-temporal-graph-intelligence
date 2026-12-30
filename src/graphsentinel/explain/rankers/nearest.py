"""The closest edges first, without asking the model: for graphs whose edges have no time and no amount."""

from graphsentinel.contracts.arrays import Floats
from graphsentinel.explain.cases import Case
from graphsentinel.explain.rankers import RankerSpec


def _rank(case: Case, _: int) -> Floats:
    return -case.attributes["distance"]


RANKER = RankerSpec[Case](_rank, needs=("distance",))
