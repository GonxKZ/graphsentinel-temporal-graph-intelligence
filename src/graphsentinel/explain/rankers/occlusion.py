"""Exact occlusion: what matters is what changes the score most when it is taken out, up or down."""

import numpy as np

from graphsentinel.contracts.arrays import Floats
from graphsentinel.explain.cases import Case, effects
from graphsentinel.explain.rankers import RankerSpec


def _rank(case: Case, _: int) -> Floats:
    return np.abs(effects(case))


RANKER = RankerSpec[Case](_rank)
