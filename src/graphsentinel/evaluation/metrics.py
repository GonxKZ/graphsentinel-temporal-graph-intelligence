"""What a set of scores is worth. A class that nobody knows never takes part in any number."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from itertools import pairwise
from math import isnan, nan
from typing import Final, Literal, Self

import numpy as np

from graphsentinel.contracts.arrays import Floats, Ints, Mask
from graphsentinel.evaluation.costs import cost_threshold

QUEUES: Final = (50, 100, 1000)  # targets that can be reviewed in a step or a day
RATIOS: Final = (5, 10, 50)  # what a missed illicit target costs, in useless reviews
ENOUGH: Final = 10  # illicit targets that a step or a day needs to be a point of a curve


def ranking(score: Floats) -> Ints:
    """Return the targets from the most to the least suspicious. Equal scores keep the canonical order."""
    return np.argsort(-score, kind="stable")


@dataclass(frozen=True, slots=True, eq=False)
class Sample:
    """Scored targets, in the order of `ranking`.

    Two samples are never equal, so that a cache can use them as keys.
    """

    score: Floats
    illicit: Mask  # false where the class is unknown, whatever was stored there
    known: Mask
    stretch: Ints  # step or day
    block: Ints  # targets that come and go together when an interval is computed
    place: Ints | None = None  # in the queue of its stretch; absent until somebody asks
    probability: Floats | None = None  # absent when there was no earlier window to calibrate with
    threshold: float = 0.0  # score from which there is an alert, fixed before looking at these targets

    @classmethod
    def of(cls, score: Floats, illicit: Mask, known: Mask, stretch: Ints, block: Ints | None = None) -> Self:
        """Take the targets in canonical order."""
        order = ranking(score)
        block = stretch if block is None else block
        return cls(score[order], (illicit & known)[order], known[order], stretch[order], block[order])

    def with_probability(self, calibrate: Callable[[Floats], Floats], threshold: float) -> Self:
        return replace(self, probability=calibrate(self.score), threshold=threshold)

    def places(self) -> Ints:
        """Return the position of each target in the queue of its stretch, from 0."""
        if self.place is not None:
            return self.place
        order = np.argsort(self.stretch, kind="stable")
        together = self.stretch[order]
        places = np.empty(len(order), dtype=np.int64)
        places[order] = np.arange(len(order)) - np.searchsorted(together, together, side="left")
        return places

    def part(self, kept: Mask) -> Self:
        """Return a group. Its targets keep their place in the queue that everybody shares."""
        return self._only(kept, self.places()[kept])

    def without(self, gone: Mask) -> Self:
        """Return the rest as if those had never existed: the queue closes up."""
        return self._only(~gone, None)

    def _only(self, kept: Mask, place: Ints | None) -> Self:
        return type(self)(
            self.score[kept],
            self.illicit[kept],
            self.known[kept],
            self.stretch[kept],
            self.block[kept],
            place,
            None if self.probability is None else self.probability[kept],
            self.threshold,
        )


@dataclass(frozen=True, slots=True)
class Metric:
    value: Callable[[Sample], float]  # not a number when these targets do not define it
    better: Literal["high", "low"] | None  # None: it describes the targets, it does not judge anybody
    calibrated: bool = False  # it reads probabilities, so it needs an earlier window
    at_once: Callable[[Sample], Floats] | None = None  # what `without` gives, if there is a quicker way

    def without(self, sample: Sample) -> Floats:
        """Measure what is left without each block, in the order of their numbers."""
        if self.at_once is not None:
            return self.at_once(sample)
        return np.array(
            [self.value(sample.without(sample.block == gone)) for gone in np.unique(sample.block)]
        )


def _found(sample: Sample) -> tuple[Ints, Ints]:
    """Count the illicit targets, and all of them, down to each score. Equal scores are found together."""
    score, illicit = sample.score[sample.known], sample.illicit[sample.known]
    last = np.flatnonzero(np.append(score[1:] != score[:-1], True)[: len(score)])
    return np.cumsum(illicit)[last], last + 1


def _average_precision(sample: Sample) -> float:
    found, seen = _found(sample)
    if not found.any():
        return nan
    return float(np.diff(found, prepend=0) @ (found / seen) / found[-1])


def _average_precision_without(sample: Sample) -> Floats:
    """Leave out every block in a single pass. With millions of targets, one by one takes minutes.

    Only the scores where some illicit target is found count, and they are few. What each block has down
    to each of them is taken away from what there is.
    """
    names, block = np.unique(sample.block, return_inverse=True)
    found, seen = _found(sample)
    steps = np.flatnonzero(np.diff(found, prepend=0))
    found, seen = found[steps], seen[steps]
    # The first of those scores that counts each target, or one more for those below all of them.
    first = np.searchsorted(seen, np.arange(np.count_nonzero(sample.known)), side="right")
    cell = first * len(names) + block[sample.known]

    def left(whole: Ints, cells: Ints) -> Ints:
        shape = len(steps) + 1, len(names)
        each = np.bincount(cells, minlength=shape[0] * shape[1]).reshape(shape)
        return whole[:, None] - each[:-1].cumsum(axis=0)

    found, seen = left(found, cell[sample.illicit[sample.known]]), left(seen, cell)
    total = sample.illicit.sum() - np.bincount(block[sample.illicit], minlength=len(names))
    gained = np.diff(found, axis=0, prepend=0) * found / np.maximum(seen, 1)
    return gained.sum(axis=0) / np.where(total, total, nan)


def _normalized_average_precision(sample: Sample) -> float:
    share = _share(sample)
    return (_average_precision(sample) - share) / (1 - share) if share < 1 else nan


def _roc_auc(sample: Sample) -> float:
    found, seen = _found(sample)
    illicit, licit = (np.append(0, one) for one in (found, seen - found))
    pairs = int(illicit[-1] * licit[-1])
    return float(np.trapezoid(illicit, licit)) / pairs if pairs else nan


def _f1(sample: Sample, *, macro: bool = False) -> float:
    illicit, alert = (one[sample.known] for one in (sample.illicit, sample.score >= sample.threshold))
    if not illicit.any() or (macro and illicit.all()):
        return nan
    both = [(illicit, alert), (~illicit, ~alert)] if macro else [(illicit, alert)]
    return float(np.mean([2 * (real & said).sum() / (real.sum() + said.sum()) for real, said in both]))


def _brier(sample: Sample) -> float:
    if sample.probability is None or not sample.known.any():
        return nan
    return float(np.mean((sample.probability - sample.illicit)[sample.known] ** 2))


def _brier_skill(sample: Sample) -> float:
    share = _share(sample)
    return 1 - _brier(sample) / (share * (1 - share)) if 0 < share < 1 else nan


def calibration_error(sample: Sample, bins: int = 15) -> float:
    """Compare what was said with what happened, in bins with the same number of targets.

    What chance alone explains is taken away, as Kumar et al. (2019) propose. Without that, a bin with
    few targets looks badly calibrated even if it is not. The root is taken at the end, and it is never
    below zero.
    """
    if sample.probability is None or sample.known.sum() < 2:
        return nan
    said, illicit = sample.probability[sample.known], sample.illicit[sample.known]
    bins = min(bins, len(said) // 2)
    square = 0.0
    for p, y in zip(np.array_split(said, bins), np.array_split(illicit, bins), strict=True):
        share = y.mean()
        square += len(p) / len(said) * ((p.mean() - share) ** 2 - share * (1 - share) / (len(p) - 1))
    return float(max(square, 0) ** 0.5)


def _cost(sample: Sample, ratio: int, *, relative: bool) -> float:
    if sample.probability is None or not sample.known.any():
        return nan
    alert, illicit = (sample.probability >= cost_threshold(ratio))[sample.known], sample.illicit[sample.known]
    spent = int((alert & ~illicit).sum()) + ratio * int((illicit & ~alert).sum())
    if not relative:
        return 1000 * spent / len(illicit)
    trivial = min(int((~illicit).sum()), ratio * int(illicit.sum()))  # reviewing everything, or nothing
    return spent / trivial if trivial else nan


def queue(sample: Sample, size: int) -> dict[str, float]:
    """Look at the first `size` targets of each step or day.

    Nobody knows the precision when some of them have no class, but it lies between `low`, if none
    of those were illicit, and `high`, if all of them were.
    """
    first = sample.places() < size
    total, known, illicit = (int(np.sum(first & one)) for one in (first, sample.known, sample.illicit))
    return {
        f"precision_at_{size}": _ratio(illicit, known),
        f"precision_at_{size}_low": _ratio(illicit, total),
        f"precision_at_{size}_high": _ratio(illicit + total - known, total),
        f"coverage_at_{size}": _ratio(known, total),
        f"recall_at_{size}": _ratio(illicit, int(sample.illicit.sum())),
    }


def _ratio(part: int, whole: int) -> float:
    return part / whole if whole else nan


def _share(sample: Sample) -> float:
    return _ratio(int(sample.illicit.sum()), int(sample.known.sum()))


def area_over_time(sample: Sample, name: str) -> float:
    """Return the area under a metric taken step by step, or day by day, as in TESSERACT.

    A stretch with fewer than `ENOUGH` illicit targets has no point in the curve.
    """
    points = [METRICS[name].value(one) for _, one in curve(sample)]
    return float(np.mean([(a + b) / 2 for a, b in pairwise(points)])) if points[1:] else nan


def curve(sample: Sample) -> list[tuple[int, Sample]]:
    """Split the targets into the steps or days that have enough illicit ones to be measured alone."""
    stretches, found = np.unique(sample.stretch[sample.illicit], return_counts=True)
    return [(int(one), sample.part(sample.stretch == one)) for one in stretches[found >= ENOUGH]]


def _in_queue(size: int) -> dict[str, Metric]:
    def one(name: str) -> Callable[[Sample], float]:
        return lambda sample: queue(sample, size)[name]

    names = [f"precision_at_{size}{end}" for end in ("", "_low", "_high")] + [f"recall_at_{size}"]
    return {name: Metric(one(name), "high") for name in names} | {
        f"coverage_at_{size}": Metric(one(f"coverage_at_{size}"), None)
    }


METRICS: Final[Mapping[str, Metric]] = {
    "average_precision": Metric(_average_precision, "high", at_once=_average_precision_without),
    "normalized_average_precision": Metric(_normalized_average_precision, "high"),
    "roc_auc": Metric(_roc_auc, "high"),
    "f1": Metric(_f1, "high"),
    "macro_f1": Metric(partial(_f1, macro=True), "high"),
    **{name: metric for size in QUEUES for name, metric in _in_queue(size).items()},
    "brier": Metric(_brier, "low", calibrated=True),
    "brier_skill": Metric(_brier_skill, "high", calibrated=True),
    "ece": Metric(calibration_error, "low", calibrated=True),
    **{
        f"{name}_{ratio}": Metric(partial(_cost, ratio=ratio, relative=relative), "low", calibrated=True)
        for name, relative in (("cost_per_thousand", False), ("relative_cost", True))
        for ratio in RATIOS
    },
    "average_precision_over_time": Metric(partial(area_over_time, name="average_precision"), "high"),
    "f1_over_time": Metric(partial(area_over_time, name="f1"), "high"),
    "targets": Metric(lambda sample: len(sample.score), None),
    "labelled": Metric(lambda sample: int(sample.known.sum()), None),
    "illicit": Metric(lambda sample: int(sample.illicit.sum()), None),
    "alerts": Metric(lambda sample: int((sample.known & (sample.score >= sample.threshold)).sum()), None),
    "share_illicit": Metric(_share, None),
}


def measure(sample: Sample, names: Iterable[str] = METRICS) -> dict[str, float]:
    """Return every metric that these targets define."""
    ready = replace(sample, place=sample.places())
    found = {name: float(METRICS[name].value(ready)) for name in names}
    return {name: value for name, value in found.items() if not isnan(value)}
