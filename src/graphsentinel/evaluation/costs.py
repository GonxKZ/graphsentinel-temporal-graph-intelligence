"""From which score, or from which probability, a target is worth a review."""

import numpy as np

from graphsentinel.contracts.arrays import Floats, Ints, Mask


def cost_threshold(ratio: float) -> float:
    """Return the probability from which reviewing is cheaper than letting go.

    `ratio` is what a missed illicit target costs, in useless reviews. See Elkan (2001), equation 2.
    """
    return 1 / (1 + ratio)


def capacity_threshold(probability: Floats, stretch: Ints, capacity: int) -> float:
    """Return the lowest probability that never asks for more than `capacity` reviews in a step or a day.

    The probabilities are those of a period that has already ended. Equal ones are reviewed together
    or not at all, so a day may stay below its capacity.
    """
    limit = 0.0
    for one in np.unique(stretch):
        queue = np.sort(probability[stretch == one])[::-1]
        if len(queue) > capacity:
            limit = max(limit, float(np.nextafter(queue[capacity], 2)))
    return limit


def f1_threshold(score: Floats, illicit: Mask) -> float:
    """Return the score from which an alert would have given the best F1, in a period already ended."""
    order = np.argsort(-score, kind="stable")
    found = np.cumsum(illicit[order])
    f1 = 2 * found / (np.arange(1, len(order) + 1) + found[-1])
    f1[:-1][np.diff(score[order]) == 0] = 0  # equal scores are alerts together
    return float(score[order][np.argmax(f1)])
