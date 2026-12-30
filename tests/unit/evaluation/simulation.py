"""Two or more models that nobody trained, in worlds that change as much as the measured ones.

In the public data, the difference between two models moves between 0.03 and 0.10 of average precision
from one step to the next, and between 0 and 0.03 when the same model is trained again.
"""

import numpy as np

from graphsentinel.contracts.arrays import Floats, Ints, Mask
from graphsentinel.evaluation.intervals import groups
from graphsentinel.evaluation.metrics import Sample

type Trained = list[tuple[Sample, ...]]  # the seeds of each model


def _samples(score: Floats, illicit: Mask, block: Ints) -> Trained:
    known, day = np.ones(len(illicit), dtype=np.bool_), np.zeros(len(illicit), dtype=np.int64)
    dealt = groups(block)
    return [tuple(Sample.of(seed, illicit, known, day, dealt) for seed in model) for model in score]


def steps(
    rng: np.random.Generator, *, effects: tuple[float, ...] = (0, 0), windows: int = 4, seeds: int = 3
) -> list[Trained]:
    """Windows of five steps. What a model does well or badly in a step, it does in the whole step."""
    found: list[Trained] = []
    for _ in range(windows):
        size = rng.integers(100, 250, 5)
        step = np.repeat(np.arange(5), size)
        illicit = rng.random(len(step)) < rng.uniform(0.05, 0.3, 5)[step]
        illicit[np.searchsorted(step, np.arange(5))] = True
        common, base = rng.normal(0, 0.2, 5), rng.normal(size=len(step))
        score = np.array(
            [
                illicit * (2 + effect + common + rng.normal(0, 0.2, 5))[step] + 0.7 * base + 0.7 * noise
                for effect in effects
                for noise in rng.normal(size=(1, len(step)))
            ]
        )
        again = illicit * rng.normal(0, 0.15, (len(effects), seeds, 1))  # what another training changes
        found.append(_samples(score[:, None] + again, illicit, step))
    return found


def accounts(rng: np.random.Generator, *, effect: float = 0, seeds: int = 3) -> list[Trained]:
    """One window with hundreds of accounts, a few of them very busy, and models that know some better."""
    size = np.minimum(rng.zipf(1.8, 400), 60)
    account = np.repeat(np.arange(400), size)
    guilty = rng.random(400) < 0.2
    illicit = guilty[account] & (rng.random(len(account)) < 0.4)
    illicit[:3] = True
    common = 0.3 * rng.normal(size=400)[account] + 0.7 * rng.normal(size=len(account))
    own = 0.3 * rng.normal(size=(2, 400))[:, account] + 0.7 * rng.normal(size=(2, len(account)))
    better = illicit * np.array([[1.8], [1.8 + effect]])
    again = illicit * rng.normal(0, 0.15, (2, seeds, 1))
    return [_samples((better + common + own)[:, None] + again, illicit, account)]
