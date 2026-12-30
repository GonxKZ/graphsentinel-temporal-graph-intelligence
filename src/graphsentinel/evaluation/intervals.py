"""How much a number would have changed with other steps, other accounts or another training."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy.stats import t

from graphsentinel.contracts.arrays import Floats, Ints
from graphsentinel.evaluation.metrics import Sample

GROUPS: Final = 50  # left out one by one when there are more blocks than this
CONFIDENCE: Final = 0.95
POWER: Final = 0.8  # how often a difference as large as `detectable` is seen


@dataclass(frozen=True, slots=True)
class Window:
    """A number measured in one window with each seed."""

    by_seed: Floats
    without: Floats  # [groups of blocks, seeds]: the same number without each group
    by_stretch: Floats  # [steps or days, seeds]: the same number in each one alone

    def minus(self, other: "Window | float") -> "Window":
        """Return the difference, seed by seed, group by group and day by day.

        Both windows need the same targets, dealt into the same groups, and the same seeds.
        """
        if not isinstance(other, Window):
            return Window(self.by_seed - other, self.without - other, self.by_stretch - other)
        return Window(
            self.by_seed - other.by_seed, self.without - other.without, self.by_stretch - other.by_stretch
        )

    def only(self, seeds: Sequence[int]) -> "Window":
        """Keep the seeds that are in those positions."""
        kept = list(seeds)
        return Window(self.by_seed[kept], self.without[:, kept], self.by_stretch[:, kept])


@dataclass(frozen=True, slots=True)
class Estimate:
    """The mean of a number over windows and seeds, and how far from the truth it may be."""

    value: float
    error: float  # standard error, with blocks and seeds together
    freedom: float  # of the Student t

    @property
    def interval(self) -> tuple[float, float]:
        half = float(t.ppf((1 + CONFIDENCE) / 2, self.freedom)) * self.error
        return self.value - half, self.value + half

    def p_value(self, truth: float) -> float:
        """Return how often chance would take the number at least this far from that truth."""
        if not self.error:
            return float(self.value == truth)
        return float(2 * t.sf(abs(self.value - truth) / self.error, self.freedom))

    @property
    def detectable(self) -> float:
        """Return the smallest difference that would be seen eight times out of ten with this noise."""
        return float(t.ppf((1 + CONFIDENCE) / 2, self.freedom) + t.ppf(POWER, self.freedom)) * self.error


def groups(block: Ints) -> Ints:
    """Number the blocks, or deal them evenly into `GROUPS` groups if there are more.

    Leaving out one account at a time would mean hundreds of thousands of measures.
    """
    names, number = np.unique(block, return_inverse=True)
    if len(names) <= GROUPS:
        return number
    return (np.random.default_rng(0).permutation(len(names)) % GROUPS)[number]


def measured(value: Callable[[Sample], float], samples: Sequence[Sample]) -> Window:
    """Measure the seeds of a model over the same targets: whole, without each group, and day by day."""
    first = samples[0]
    return Window(
        by_seed=np.array([value(one) for one in samples]),
        without=np.array(
            [[value(one.without(one.block == gone)) for one in samples] for gone in np.unique(first.block)]
        ),
        by_stretch=np.array(
            [[value(one.part(one.stretch == day)) for one in samples] for day in np.unique(first.stretch)]
        ),
    )


def estimate(windows: Sequence[Window]) -> Estimate:
    """Join what changes with the blocks and what changes with the seeds.

    The first part is the jackknife inside each window. The degrees of freedom are those of Welch
    and Satterthwaite.
    """
    if any(len(window.by_seed) < 2 for window in windows):
        raise ValueError("it takes two seeds to know how much another training changes the result")
    if any(len(window.without) < 2 for window in windows):
        raise ValueError("it takes two blocks in each window to know how much other blocks change the result")
    count = len(windows)
    blocks = sum((len(w.without) - 1) * float(np.var(w.without.mean(axis=1))) for w in windows) / count**2
    seeds = sum(float(np.var(w.by_seed, ddof=1)) / len(w.by_seed) for w in windows) / count**2
    free_blocks = sum(len(window.without) - 1 for window in windows)
    free_seeds = sum(len(window.by_seed) - 1 for window in windows)
    spread = blocks**2 / free_blocks + seeds**2 / free_seeds
    return Estimate(
        value=float(np.mean([window.by_seed.mean() for window in windows])),
        error=(blocks + seeds) ** 0.5,
        freedom=(blocks + seeds) ** 2 / spread if spread else 1.0,
    )
