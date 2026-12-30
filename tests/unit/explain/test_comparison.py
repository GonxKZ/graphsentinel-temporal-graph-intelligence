"""The measures, against cases where they can be worked out by hand."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from math import comb
from typing import Any

import numpy as np
import pytest

from graphsentinel.contracts.arrays import Floats, Mask
from graphsentinel.contracts.events import Attempts
from graphsentinel.explain.cases import Case
from graphsentinel.explain.comparison import (
    Measured,
    averages,
    fidelity,
    marked,
    measure,
    same_attempt,
    steady_copies,
)
from graphsentinel.explain.rankers import RANKERS, RankerSpec
from tests.unit.explain.toys import Additive

METHODS = {name: RANKERS.load(name) for name in ("largest", "latest", "nearest", "occlusion", "random")}


def mask(count: int, *chosen: int) -> Mask:
    return np.isin(np.arange(count), chosen)


def test_the_measures_of_a_case_that_can_be_worked_out_by_hand() -> None:
    case = Additive((0.4, 0.1, -0.2, 0.05))
    found = fidelity(case, mask(4, 0, 2), samples=20_000)
    assert found.size == 2
    assert found.necessity == pytest.approx(0.2)  # what the two marked ones add together
    assert found.sufficiency == pytest.approx(0.15)  # what is missing with only those two
    assert found.characterisation == pytest.approx(1 / (0.5 / 0.2 + 0.5 / 0.85))
    # Each one goes away one time out of ten, so a tenth of the total is lost on average.
    assert found.robust_necessity == pytest.approx(0.02, abs=0.003)
    assert found.robust_sufficiency == pytest.approx(0.015, abs=0.001)


def test_marks_that_lower_the_score_are_as_necessary_as_those_that_raise_it() -> None:
    up, down = (fidelity(Additive((weight, 0.0), base=0.5), mask(2, 0)) for weight in (0.3, -0.3))
    assert up.necessity == pytest.approx(down.necessity) == pytest.approx(0.3)
    assert up.robust_necessity == pytest.approx(down.robust_necessity)
    assert up.robust_necessity > 0


def test_useless_marks_explain_nothing_and_marking_everything_is_always_enough() -> None:
    case = Additive((0.3, 0.0, 0.0))
    useless, everything = fidelity(case, mask(3, 1)), fidelity(case, mask(3, 0, 1, 2))
    assert useless.necessity == useless.robust_necessity == useless.characterisation == 0
    assert everything.sufficiency == everything.robust_sufficiency == 0


def test_the_robust_measures_take_out_one_in_ten_at_a_time() -> None:
    @dataclass(frozen=True, slots=True)
    class Counted(Additive):
        def probabilities(self, kept: Mask) -> Floats:
            gone.append((~kept).sum(axis=1))
            return np.zeros(len(kept))

    gone = list[Any]()
    fidelity(Counted((0.0,) * 40), mask(40, *range(20)), samples=2000)
    whole, without, only, *some = np.concatenate(gone).tolist()
    assert (whole, without, only) == (0, 20, 20)
    assert np.mean(some) == pytest.approx(2, abs=0.1)
    assert len(some) == 4000


def test_exactly_the_most_important_are_marked_and_ties_are_broken_by_lot() -> None:
    importance = np.array([0.1, 0.9, 0.5, 0.5, 0.5, 0.0])
    marks = np.array([marked(importance, 3, seed) for seed in range(600)])
    assert (marks.sum(axis=1) == 3).all()
    assert marks.mean(axis=0) == pytest.approx([0, 1, 2 / 3, 2 / 3, 2 / 3, 0], abs=0.07)
    assert marked(importance, 9, 0).all()


def mean(values: Iterable[float | None]) -> float:
    return float(np.mean([value for value in values if value is not None]))


def test_occlusion_finds_what_counts_and_chance_finds_what_it_should() -> None:
    weights, truth = np.zeros(12), mask(12, 2, 7, 11)
    weights[truth] = 0.1, 0.2, -0.3
    case = Additive(tuple(weights.tolist()))
    rows = [row for seed in range(300) for row in measure(case, METHODS, 4, seed=seed, truth=truth)]
    by_occlusion, by_chance = (
        [one for one in rows if one.method == name] for name in ("occlusion", "random")
    )
    assert mean(one.right for one in by_occlusion) == pytest.approx(3 / 4)  # it had to mark four
    assert mean(one.found for one in by_occlusion) == pytest.approx(1)
    assert mean(one.right for one in by_chance) == pytest.approx(3 / 12, abs=0.02)
    assert mean(one.found for one in by_chance) == pytest.approx(4 / 12, abs=0.03)


def test_with_fewer_candidates_than_asked_the_part_that_is_right_is_of_those_marked() -> None:
    case, occlusion = Additive((0.1, 0.2, 0.3)), {"occlusion": METHODS["occlusion"]}
    one = measure(case, occlusion, 5, seed=0, truth=mask(3, 1))[0]
    assert (one.right, one.found) == (pytest.approx(1 / 3), 1)


def test_methods_that_mark_the_same_get_the_same_measures() -> None:
    weights = (0.3, 0.2, 0.0, 0.0, 0.1, 0.0)
    ages, amounts = np.array([1.0, 2, 5, 6, 3, 4]), np.array([60.0, 50, 10, 20, 40, 30])
    case = Additive(weights, {"age": ages, "usd_cents": amounts})
    rows = {one.method: one for one in measure(case, METHODS, 3, seed=0)}
    assert rows.keys() == {"largest", "latest", "occlusion", "random"}  # there is no distance
    assert rows["largest"].fidelity == rows["latest"].fidelity == rows["occlusion"].fidelity
    assert rows["random"].fidelity != rows["occlusion"].fidelity


def test_only_a_method_with_chance_has_a_stability_between_seeds() -> None:
    case = Additive(tuple(np.linspace(0.01, 0.1, 10).tolist()))
    rows = [row for seed in range(200) for row in measure(case, METHODS, 5, seed=seed)]
    assert all(one.between_seeds is None for one in rows if one.method == "occlusion")
    # Two draws of 5 out of 10 share k of them, and leave 10 - k marked by at least one.
    expected = sum(comb(5, k) * comb(5, 5 - k) / comb(10, 5) * k / (10 - k) for k in range(6))
    assert mean(one.between_seeds for one in rows) == pytest.approx(expected, abs=0.02)


@dataclass(frozen=True, slots=True)
class Moving(Additive):
    """A case whose copies are written by hand."""

    copies: tuple[Case, ...] = ()

    def moved(self, seed: int) -> Case:
        return self.copies[seed % len(self.copies)]


def test_stability_counts_only_the_copies_that_keep_the_score() -> None:
    weights = (0.3, 0.2, 0.0, 0.0)
    same = Additive(weights)
    other = Additive((0.3, 0.0, 0.2, 0.0))  # the same score for another reason
    far = Additive((0.0, 0.0, 0.0, 0.1))
    case = Moving(weights, copies=(same, other, far, far, far))
    assert steady_copies(case) == [same, other]
    occlusion = {"occlusion": METHODS["occlusion"]}
    assert measure(case, occlusion, 2, seed=0)[0].under_noise == pytest.approx((1 + 1 / 3) / 2)
    assert measure(Moving(weights, copies=(far,)), occlusion, 2, seed=0)[0].under_noise is None
    assert measure(same, occlusion, 2, seed=0)[0].under_noise is None  # it does not know how to move


def test_each_case_moves_in_its_own_way() -> None:
    weights = (0.3, 0.2, 0.0, 0.0)
    same, other, far = Additive(weights), Additive((0.3, 0.0, 0.2, 0.0)), Additive((0.0, 0.0, 0.0, 0.1))
    case = Moving(weights, copies=(same, *[far] * 4, other, *[far] * 4))
    assert steady_copies(case, 1) == [other]
    occlusion = {"occlusion": METHODS["occlusion"]}
    told = [measure(case, occlusion, 2, seed=seed)[0].under_noise for seed in (0, 1)]
    assert told == [1, pytest.approx(1 / 3)]


def measured_with(size: int, candidates: int, methods: Mapping[str, float]) -> list[Measured]:
    """Return the same case measured for several methods, each with the necessity that it is given."""
    case = Additive((0.1,) * candidates)
    made = measure(case, {"occlusion": METHODS["occlusion"]}, size, seed=0)[0]
    return [
        replace(made, method=name, fidelity=replace(made.fidelity, necessity=value))
        for name, value in methods.items()
    ]


def test_cases_are_averaged_apart_by_how_many_candidates_they_had() -> None:
    measured = [
        *measured_with(5, 3, {"one": 1.0, "other": 1.0}),
        *measured_with(5, 5, {"one": 1.0, "other": 1.0}),
        *measured_with(5, 6, {"one": 0.2, "other": 0.4}),
        *measured_with(5, 10, {"one": 0.4, "other": 0.8}),
        *measured_with(5, 20, {"one": 0.5, "other": 0.3}),
        *measured_with(5, 41, {"one": 0.7, "other": 0.1}),
    ]
    found = [
        (one.method, one.fewest, one.most, one.cases, one.fidelity.necessity) for one in averages(measured)
    ]
    assert found == [
        ("one", 1, 5, 2, 1.0),  # everything is marked, whatever the method says
        ("other", 1, 5, 2, 1.0),
        ("one", 6, 10, 2, pytest.approx(0.3)),
        ("other", 6, 10, 2, pytest.approx(0.6)),
        ("one", 11, 20, 1, 0.5),
        ("other", 11, 20, 1, 0.3),
        ("one", 21, None, 1, 0.7),
        ("other", 21, None, 1, 0.1),
    ]


def test_marks_of_different_sizes_are_never_compared() -> None:
    with pytest.raises(ValueError, match="same number"):
        averages([*measured_with(5, 20, {"one": 0.1}), *measured_with(4, 20, {"other": 0.1})])


def test_what_a_case_does_not_know_is_left_out_of_the_mean() -> None:
    one, other = measured_with(5, 20, {"one": 0.1}) * 2
    known = [
        replace(one, right=0.4, found=0.2, under_noise=None),
        replace(other, right=None, found=None, under_noise=0.9),
    ]
    mean = averages(known)[0]
    assert (mean.right, mean.found, mean.under_noise, mean.between_seeds) == (0.4, 0.2, 0.9, None)


def test_a_case_without_candidates_is_not_measured() -> None:
    assert measure(Additive(()), METHODS, seed=0) == ()


def test_the_truth_is_the_scheme_of_the_operation() -> None:
    attempts = Attempts(
        event=np.array([3, 5, 8, 9, 12]), attempt=np.array([0, 1, 0, 1, 0]), kind=("cycle", "fan-in")
    )
    assert same_attempt(attempts, 12, (2, 3, 5, 8)).tolist() == [False, True, False, True]
    assert not same_attempt(attempts, 7, (2, 3, 5, 8)).any()


@pytest.mark.parametrize("truth", [None, np.zeros(3, dtype=np.bool_)])
def test_without_a_truth_nobody_is_right_or_wrong(truth: Mask | None) -> None:
    ranker: Callable[[Case, int], Floats] = METHODS["occlusion"].rank
    one = measure(Additive((0.1, 0.2, 0.3)), {"it": RankerSpec[Case](ranker)}, 2, seed=0, truth=truth)[0]
    assert (one.method, one.right, one.found) == ("it", None, None)
