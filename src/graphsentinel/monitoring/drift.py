"""Tells whether a window of operations looks like the days on which a model was judged before its release.

The score and the quality of the input give an alert. The columns do not: with the usual limit of 0.25
they would do it almost every day. They are put in order to help look for the cause.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from graphsentinel.contracts.arrays import Floats, Ints, Mask
from graphsentinel.contracts.monitoring import ColumnReference, DriftReference, Span

STRETCH_MINUTES: Final = 360
BINS: Final = 10
FEW_VALUES: Final = 20  # up to this many, each value has its own bin: codes, and counts that hardly change
# Part of the operations that may be unknown or late without an alert. A reference made from a file has
# none of either, and with a limit of zero the first one would give it.
TOLERATED: Final = 0.01
_ROUNDING: Final = 1e-9  # a mean depends in its last digits on the order of the sum


@dataclass(frozen=True, slots=True)
class Observed:
    """Operations that a model has scored, sorted by minute, and what it read about them."""

    minute: Ints
    probability: Floats
    unknown: Mask  # with a currency or a payment format that the model does not know
    late: Mask  # they arrived when later ones had already been scored
    columns: Mapping[str, NDArray[np.floating[Any]]]

    def __post_init__(self) -> None:
        each = {"probability": self.probability, "unknown": self.unknown, "late": self.late, **self.columns}
        for name, values in each.items():
            if len(values) != len(self.minute):
                raise ValueError(f"{name} does not have one value for each operation")
        if np.any(np.diff(self.minute) < 0):
            raise ValueError("operations must be sorted by minute")


def reference(seen: Observed, threshold: float, stretch_minutes: int = STRETCH_MINUTES) -> DriftReference:
    """Write down how far each measure went, over days that the model had not learnt from.

    The ranges cover every stretch of that length, whatever the minute when it starts: a window of the
    same days never leaves them. A column without a single value is left out.
    """
    first, end = (int(seen.minute[0]), int(seen.minute[-1]) + 1) if len(seen.minute) else (0, 0)
    if end - first < 2 * stretch_minutes:
        raise ValueError(f"a reference needs at least two stretches of {stretch_minutes} minutes")
    # A stretch only changes when it leaves an operation behind or reaches another one.
    starts = np.unique(np.concatenate([[first], seen.minute + 1, seen.minute + 1 - stretch_minutes]))
    starts = starts[(starts >= first) & (starts <= end - stretch_minutes)]
    low, high = (np.searchsorted(seen.minute, edge) for edge in (starts, starts + stretch_minutes))
    low, high = low[high > low], high[high > low]

    def span(values: Floats | Mask) -> Span:
        total = np.concatenate([[0.0], np.cumsum(values, dtype=np.float64)])
        mean = (total[high] - total[low]) / (high - low)
        return Span(low=float(mean.min()), high=float(mean.max()))

    def tolerant(values: Mask) -> Span:
        return Span(low=0, high=max(span(values).high, TOLERATED))

    whole = (end - first) // stretch_minutes
    stretch = np.minimum((seen.minute - first) // stretch_minutes, whole)  # the last one may be incomplete
    known = {name: values for name, values in seen.columns.items() if not np.isnan(values).all()}
    return DriftReference(
        stretch_minutes=stretch_minutes,
        score_mean=span(seen.probability),
        alert_rate=span(seen.probability >= threshold),
        unknown_rate=tolerant(seen.unknown),
        late_rate=tolerant(seen.late),
        columns={name: _column(values, stretch, whole) for name, values in known.items()},
    )


def _column(values: NDArray[np.floating[Any]], stretch: Ints, whole: int) -> ColumnReference:
    present = np.sort(_as_read(values[~np.isnan(values)]))
    distinct = np.unique(present)
    few = len(distinct) <= FEW_VALUES
    edges = distinct if few else np.unique(np.quantile(present, np.arange(1, BINS) / BINS))
    bins = len(edges) + 2
    counts = np.bincount(stretch * bins + _bin(values, edges), minlength=(whole + 1) * bins).reshape(-1, bins)
    total = counts.sum(axis=0)
    rest = total - counts[:whole]
    apart = [
        _distance(others / others.sum(), one)
        for others, one in zip(rest, counts[:whole], strict=True)
        if others.any() and one.any()
    ]
    return ColumnReference(
        edges=tuple(edges.tolist()),
        shares=tuple((total / total.sum()).tolist()),
        seen=Span(low=float(present[0]), high=float(present[-1])),
        worst=max(apart, default=0.0),
    )


def _as_read(values: NDArray[np.floating[Any]]) -> Floats:
    """Round to what the models read, so that a number is the same in a file and in the service."""
    return values.astype(np.float32).astype(np.float64)


def _bin(values: NDArray[np.floating[Any]], edges: ArrayLike) -> Ints:
    """Return the bin of each value; the missing ones have the last."""
    limits = np.asarray(edges, dtype=np.float64)
    place = np.searchsorted(limits, _as_read(values), side="right")
    return np.where(np.isnan(values), len(limits) + 1, place).astype(np.int64)


def distance(shares: Sequence[float], values: NDArray[np.floating[Any]], edges: ArrayLike) -> float:
    """Return the population stability index between a column of the reference and some values."""
    return _distance(np.asarray(shares), np.bincount(_bin(values, edges), minlength=len(shares)))


def _distance(shares: Floats, counts: Ints) -> float:
    """Sum (q - p) ln(q / p) over the bins, with p the part of the reference and q that of the window.

    Half a case more in each bin avoids dividing by zero. The reference adds it to the cases that it
    would have in a window of this size, so equal shares are always at no distance.
    """
    cases = counts.sum()
    p, q = ((one + 0.5) / (cases + 0.5 * len(counts)) for one in (shares * cases, counts))
    return float(((q - p) * np.log(q / p)).sum())


@dataclass(frozen=True, slots=True)
class Measure:
    """Something that gives an alert when it leaves its usual range."""

    name: str
    value: float
    usual: Span

    @property
    def alert(self) -> bool:
        return not self.usual.low - _ROUNDING <= self.value <= self.usual.high + _ROUNDING


@dataclass(frozen=True, slots=True)
class ColumnDrift:
    name: str
    distance: float
    worst: float  # the largest one between a stretch of the reference and the rest


@dataclass(frozen=True, slots=True)
class Drift:
    """A window of operations next to the reference."""

    operations: int
    measures: tuple[Measure, ...]
    columns: tuple[ColumnDrift, ...]  # first the one that goes furthest beyond its own worst

    @property
    def alerts(self) -> tuple[str, ...]:
        return tuple(one.name for one in self.measures if one.alert)


def compare(usual: DriftReference, window: Observed, threshold: float, *, minutes: int) -> Drift:
    """Compare with the reference a window of `minutes`, which has to last the same as its stretches.

    A shorter one moves more by chance, and would give alerts for nothing. Its operations do not tell how
    long it was, because it may start or end without any, so whoever cuts the window has to say it.
    """
    if minutes != usual.stretch_minutes:
        raise ValueError(f"the window lasts {minutes} minutes, and has to last {usual.stretch_minutes}")
    if not len(window.minute):
        raise ValueError("there are no operations in the window")
    if window.minute[-1] - window.minute[0] >= minutes:
        raise ValueError(f"the operations of the window do not fit in {minutes} minutes")
    values = {
        "score_mean": window.probability,
        "alert_rate": window.probability >= threshold,
        "unknown_rate": window.unknown,
        "late_rate": window.late,
    }
    columns = [
        ColumnDrift(name, distance(one.shares, window.columns[name], one.edges), one.worst)
        for name, one in usual.columns.items()
    ]
    measures = tuple(Measure(name, float(one.mean()), getattr(usual, name)) for name, one in values.items())
    columns.sort(key=lambda one: one.worst - one.distance)
    return Drift(len(window.minute), measures, tuple(columns))
