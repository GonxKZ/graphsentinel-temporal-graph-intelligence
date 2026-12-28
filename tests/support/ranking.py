"""Average precision without any library, so that the tests do not depend on the code they judge."""

import numpy as np

from graphsentinel.contracts.arrays import Floats, Mask


def average_precision(illicit: Mask, logits: Floats) -> float:
    """Average the precision at each score that finds something new. Equal scores are found together."""
    order = np.argsort(-logits, kind="stable")
    found = np.cumsum(illicit[order])
    last = np.flatnonzero(np.append(np.diff(logits[order]) != 0, True))  # the end of each run of ties
    gained = np.diff(found[last], prepend=0) / found[-1]
    return float(gained @ (found[last] / (last + 1)))
