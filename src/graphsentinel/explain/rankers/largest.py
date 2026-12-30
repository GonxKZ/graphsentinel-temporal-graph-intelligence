"""The largest amounts first, without asking the model. An amount without a rate is -1 and goes last."""

from graphsentinel.contracts.arrays import Floats
from graphsentinel.explain.cases import Case
from graphsentinel.explain.rankers import RankerSpec


def _rank(case: Case, _: int) -> Floats:
    return case.attributes["usd_cents"]


RANKER = RankerSpec[Case](_rank, needs=("usd_cents",))
