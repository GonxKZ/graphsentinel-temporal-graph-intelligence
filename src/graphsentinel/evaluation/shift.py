"""Tells a person that the share of illicit targets no longer looks like the one that was learnt.

It is a warning and not a correction: it assumes that illicit targets still look the same, and when
they stop appearing they usually change too.
"""

from typing import Final

import numpy as np
from scipy.optimize import brentq

from graphsentinel.contracts.arrays import Floats

NOTICE: Final = 2.0  # times larger, or smaller, from which a change is told


def expected_share(probability: Floats, learnt: float) -> float:
    """Estimate, without any class, which part of these targets is illicit.

    `probability` is calibrated where the share was `learnt`. The method of Saerens et al. (2002)
    repeats two steps until nothing moves, and that point is the one with the largest likelihood.
    Its slope only goes down, so it is quicker to look for the place where it crosses zero.
    """
    illicit, licit = probability / learnt, (1 - probability) / (1 - learnt)

    def slope(share: float) -> float:
        return float(np.mean((illicit - licit) / (share * illicit + (1 - share) * licit)))

    low, high = 1e-9, 1 - 1e-9
    if slope(low) <= 0:
        return 0.0
    if slope(high) >= 0:
        return 1.0
    return float(brentq(slope, low, high))


def has_changed(share: float, before: float) -> bool:
    return not before / NOTICE <= share <= before * NOTICE
