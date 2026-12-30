"""Answers the questions of an experiment with one rule, the same for everybody."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from graphsentinel.evaluation import ExperimentError
from graphsentinel.evaluation.experiment import Comparison
from graphsentinel.evaluation.intervals import Estimate, Window, estimate
from graphsentinel.evaluation.metrics import METRICS
from graphsentinel.evaluation.results import ComparisonResult

SIGNIFICANT: Final = 0.05
MOST: Final = 0.75  # part of the windows that has to agree with the mean


@dataclass(frozen=True, slots=True)
class Faced:
    """A question that has been measured and waits for the rest of its family."""

    asked: Comparison
    estimate: Estimate
    bar: float  # difference that has to be passed
    rounds: tuple[bool, ...]  # won in each window, or in each step or day if there is only one
    pairs: tuple[bool, ...]  # won in each window with each seed

    @property
    def p_value(self) -> float:
        return self.estimate.p_value(self.bar)


def _upwards(asked: Comparison) -> bool:
    """Tell whether the difference has to be above its bar for the answer to be yes."""
    return (METRICS[asked.metric].better == "high") is not (asked.expects == "worse")


def face(asked: Comparison, windows: Sequence[Window]) -> Faced:
    """Put together what one side has over the other in the windows that decide a question."""
    if any(not (np.isfinite(one.by_seed).all() and np.isfinite(one.without).all()) for one in windows):
        raise ExperimentError(
            f"{asked.name}: some window, or what is left without a block, does not define {asked.metric}"
        )
    # The margin is a demand when something better is expected, and a concession when it is not.
    way = 1 if _upwards(asked) else -1
    bar = way * (-asked.margin if asked.expects == "not_worse" else asked.margin)
    rounds = np.array([one.by_seed.mean() for one in windows])
    if len(windows) == 1:
        alone = windows[0].by_stretch.mean(axis=1)
        rounds = alone[np.isfinite(alone)] if np.isfinite(alone).any() else rounds
    return Faced(
        asked,
        estimate(windows),
        bar,
        rounds=tuple((way * rounds > way * bar).tolist()),
        pairs=tuple(bool(way * one > way * bar) for window in windows for one in window.by_seed),
    )


def holm(p_values: Sequence[float]) -> list[float]:
    """Correct several questions asked at once (Holm, 1979)."""
    order, count = np.argsort(p_values, kind="stable"), len(p_values)
    steps = np.array(p_values)[order] * (count - np.arange(count))
    adjusted = np.empty(count)
    adjusted[order] = np.minimum(np.maximum.accumulate(steps), 1)
    return adjusted.tolist()


def answers(faced: Sequence[Faced]) -> tuple[ComparisonResult, ...]:
    """Answer the questions of an experiment. Those of a family are corrected together."""
    adjusted = [0.0] * len(faced)
    for family in {one.asked.family for one in faced}:
        members = [number for number, one in enumerate(faced) if one.asked.family == family]
        for number, value in zip(members, holm([faced[n].p_value for n in members]), strict=True):
            adjusted[number] = value
    return tuple(_result(one, value) for one, value in zip(faced, adjusted, strict=True))


def _result(faced: Faced, adjusted: float) -> ComparisonResult:
    asked, found = faced.asked, faced.estimate
    won, rounds = sum(faced.rounds), len(faced.rounds)
    beyond = (found.value > faced.bar) is _upwards(asked)
    # Against a number there is nobody to beat window by window: the interval decides alone.
    agree = isinstance(asked.against, float) or (won if beyond else rounds - won) >= MOST * rounds
    seen = adjusted < SIGNIFICANT and agree
    return ComparisonResult(
        name=asked.name,
        difference=found.value,
        interval=found.interval,
        p_value=faced.p_value,
        adjusted_p_value=adjusted,
        periods_won=(won, rounds),
        pairs_won=(sum(faced.pairs), len(faced.pairs)),
        detectable=found.detectable,
        answer=("yes" if beyond else "no") if seen else "cannot_tell",
        asked=asked,
    )
