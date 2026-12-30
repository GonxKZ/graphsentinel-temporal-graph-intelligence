"""Compares the methods that order the candidates of a case. All of them mark the same number.

With S the marked candidates, G all of them and f the score: the necessity is what the score changes
without S, and the sufficiency, what it changes with S alone. A larger S always looks better, so two
methods are only comparable at the same size, and with few candidates any method looks perfect.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from itertools import combinations
from typing import Any, Final

import numpy as np

from graphsentinel.contracts.arrays import Floats, Mask
from graphsentinel.contracts.events import Attempts
from graphsentinel.contracts.explanations import Fidelity
from graphsentinel.explain.cases import Case, MovableCase
from graphsentinel.explain.rankers import RankerSpec

SIZE: Final = 5  # candidates that are marked, unless another number is asked for
SAMPLES: Final = 50
ERASED: Final = 0.1  # chance of taking out each candidate in one of those samples
SEEDS: Final = 5
SAME_SCORE: Final = 0.05  # a copy that moves the score more than this asks for another explanation


def marked(importance: Floats, size: int, seed: int) -> Mask:
    """Mark the `size` most important candidates. Any other rule than a lot for the ties favours a method."""
    lot = np.random.default_rng(seed).permutation(len(importance))
    marks = np.zeros(len(importance), dtype=np.bool_)
    marks[np.lexsort((lot, -importance))[:size]] = True
    return marks


def fidelity(case: Case, marks: Mask, seed: int = 0, samples: int = SAMPLES) -> Fidelity:
    """Measure how much the score depends on the marked candidates.

    The robust measures take out one in ten at random and average, so that the model stays near
    what it has seen (Zheng et al., arXiv:2310.01820). They are given without a sign, like the plain
    ones: if not, marks that raise the score and marks that lower it would cancel out in a mean.
    """
    erased = np.random.default_rng(seed).random((samples, case.candidates)) < ERASED
    kept = np.vstack([np.ones_like(marks), ~marks, marks, ~(erased & marks), ~(erased & ~marks)])
    scores = case.probabilities(kept)
    necessity, sufficiency = np.abs(scores[0] - scores[1:3]).tolist()
    robust = np.abs((scores[0] - scores[3:]).reshape(2, samples).mean(axis=1)).tolist()
    enough = 1 - sufficiency
    return Fidelity(
        size=int(marks.sum()),
        necessity=necessity,
        sufficiency=sufficiency,
        characterisation=2 * necessity * enough / (necessity + enough) if necessity + enough > 0 else 0.0,
        robust_necessity=robust[0],
        robust_sufficiency=robust[1],
    )


def overlap(one: Mask, other: Mask) -> float:
    """Return the part of the candidates marked by any of the two that both have marked."""
    return float((one & other).sum() / (one | other).sum())


def steady_copies(case: Case, seed: int = 0) -> list[Case]:
    """Return the same case told with slightly different numbers, as long as its score stays."""
    if not isinstance(case, MovableCase):
        return []
    whole = np.ones((1, case.candidates), dtype=np.bool_)
    copies = [case.moved(number) for number in _numbers(seed)]
    score = case.probabilities(whole)[0]
    return [copy for copy in copies if abs(copy.probabilities(whole)[0] - score) < SAME_SCORE]


def _numbers(seed: int) -> range:
    """Give each case its own seeds, so that chance does not repeat itself from one to the next."""
    return range(seed * SEEDS, (seed + 1) * SEEDS)


@dataclass(frozen=True, slots=True)
class Measured:
    """What one method got in one case, averaged over the seeds if it depends on them."""

    method: str
    candidates: int
    size: int  # that was asked for; if there were fewer candidates, all of them are marked
    fidelity: Fidelity
    under_noise: float | None  # overlap with the marks of the steady copies
    between_seeds: float | None  # overlap between its own marks; None if it uses no chance
    right: float | None  # part of the marked ones that are in the truth
    found: float | None  # part of the truth that is marked


def measure(
    case: Case,
    methods: Mapping[str, RankerSpec[Any]],
    size: int = SIZE,
    *,
    seed: int,
    truth: Mask | None = None,
) -> tuple[Measured, ...]:
    """Try on one case every method that fits it. `seed` has to be a different one for each case.

    Without candidates there is nothing to order, so the case gives no measures.
    """
    if not case.candidates:
        return ()
    copies = steady_copies(case, seed)
    known = truth if truth is not None and truth.any() else None
    found = list[Measured]()
    for name, spec in methods.items():
        if not spec.fits(case):
            continue
        orders = [spec.rank(case, number) for number in _numbers(seed)]
        by_chance = any(not np.array_equal(orders[0], other) for other in orders[1:])
        marks = [marked(order, size, seed) for order in (orders if by_chance else orders[:1])]
        moved = [marked(spec.rank(copy, _numbers(seed)[0]), size, seed) for copy in copies]
        found.append(
            Measured(
                method=name,
                candidates=case.candidates,
                size=size,
                fidelity=_mean_fidelity([fidelity(case, one, seed) for one in marks], size),
                under_noise=_mean(overlap(marks[0], other) for other in moved),
                between_seeds=_mean(overlap(one, other) for one, other in combinations(marks, 2)),
                right=None if known is None else _mean((one & known).sum() / one.sum() for one in marks),
                found=None if known is None else _mean((one & known).sum() / known.sum() for one in marks),
            )
        )
    return tuple(found)


@dataclass(frozen=True, slots=True)
class Average:
    """One method over the cases that had a similar number of candidates."""

    method: str
    fewest: int  # candidates
    most: int | None  # None: any number from `fewest`
    cases: int
    fidelity: Fidelity
    under_noise: float | None
    between_seeds: float | None
    right: float | None
    found: float | None


def averages(measured: Sequence[Measured]) -> tuple[Average, ...]:
    """Average each method apart for each range of candidates. In the first one everything is marked."""
    sizes = {one.size for one in measured}
    if len(sizes) > 1:
        raise ValueError(
            f"methods are only compared when all mark the same number, and here there are {sorted(sizes)}"
        )
    found = list[Average]()
    for size in sizes:
        for fewest, most in ((1, size), (size + 1, 2 * size), (2 * size + 1, 4 * size), (4 * size + 1, None)):
            here = [one for one in measured if fewest <= one.candidates <= (most or one.candidates)]
            for method in dict.fromkeys(one.method for one in here):
                rows = [one for one in here if one.method == method]
                found.append(
                    Average(
                        method,
                        fewest,
                        most,
                        len(rows),
                        _mean_fidelity([one.fidelity for one in rows], size),
                        _mean(one.under_noise for one in rows),
                        _mean(one.between_seeds for one in rows),
                        _mean(one.right for one in rows),
                        _mean(one.found for one in rows),
                    )
                )
    return tuple(found)


def _mean(values: Iterable[float | None]) -> float | None:
    known = [value for value in values if value is not None]
    return float(np.mean(known)) if known else None


def _mean_fidelity(each: Sequence[Fidelity], size: int) -> Fidelity:
    names = [one.name for one in fields(Fidelity) if one.name != "size"]
    return Fidelity(size, **{name: float(np.mean([getattr(one, name) for one in each])) for name in names})


def same_attempt(attempts: Attempts, event: int, candidates: Sequence[int]) -> Mask:
    """Tell which candidates belong to the laundering scheme of `event`."""
    mine = attempts.attempt[attempts.event == event]
    return np.isin(candidates, attempts.event[np.isin(attempts.attempt, mine)])
