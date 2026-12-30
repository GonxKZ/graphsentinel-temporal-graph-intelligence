"""Pure chance: a method that does not beat it explains nothing."""

import numpy as np

from graphsentinel.contracts.arrays import Floats
from graphsentinel.explain.cases import Case
from graphsentinel.explain.rankers import RankerSpec


def _rank(case: Case, seed: int) -> Floats:
    return np.random.default_rng(seed).random(case.candidates)


RANKER = RankerSpec[Case](_rank)
