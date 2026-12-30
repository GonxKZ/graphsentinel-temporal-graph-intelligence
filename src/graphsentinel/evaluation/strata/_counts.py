"""Ranges for numbers that span several orders of magnitude."""

from itertools import pairwise

import numpy as np

from graphsentinel.contracts.arrays import Ints


def named(starts: tuple[int, ...]) -> tuple[str, ...]:
    """Name the ranges that start at 0 and at each of those numbers."""
    ends = (str(low) if low == high - 1 else f"{low}-{high - 1}" for low, high in pairwise((0, *starts)))
    return (*ends, f"{starts[-1]} or more")


def placed(count: Ints, starts: tuple[int, ...]) -> Ints:
    return np.searchsorted(starts, count, side="right").astype(np.int64)
