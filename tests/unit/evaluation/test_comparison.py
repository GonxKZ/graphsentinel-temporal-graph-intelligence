"""The rule that says that one variant is better than another."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from graphsentinel.contracts.arrays import Floats, Ints
from graphsentinel.evaluation import ExperimentError
from graphsentinel.evaluation.comparison import answers, face, holm
from graphsentinel.evaluation.experiment import Comparison
from graphsentinel.evaluation.intervals import Window, measured
from graphsentinel.evaluation.metrics import METRICS, Sample
from graphsentinel.evaluation.results import ComparisonResult
from tests.unit.evaluation.simulation import steps


def question(**changes: Any) -> Comparison:
    given = {"name": "one", "question": "?", "variant": "ours", "against": "theirs", **changes}
    return Comparison.model_validate(given)


type Side = Sequence[Sample] | float


def ask(asked: Comparison, windows: Sequence[tuple[Sequence[Sample], Side]]) -> ComparisonResult:
    metric = METRICS[asked.metric]
    differences = [
        measured(metric, ours).minus(measured(metric, theirs) if isinstance(theirs, Sequence) else theirs)
        for ours, theirs in windows
    ]
    (answer,) = answers([face(asked, differences)])
    return answer


def ranking(first: Sequence[int], *, probability: float = 0.5) -> Sample:
    """Four days with ten targets each; the illicit one of each day has as many licit ones above as said."""
    illicit = np.zeros((4, 10), dtype=np.bool_)
    illicit[np.arange(4), np.array(first)] = True
    stretch: Ints = np.repeat(np.arange(4), 10)
    score: Floats = np.tile(-np.arange(10.0), 4)
    sample = Sample.of(score, illicit.ravel(), np.ones(40, np.bool_), stretch)
    return sample.with_probability(lambda s: np.full(len(s), probability), threshold=0.0)


def steady(difference: float) -> Window:
    """A window where another block, or another seed, changes almost nothing."""
    seeds = difference + np.array([-0.001, 0.001])
    return Window(by_seed=seeds, without=np.array([seeds, seeds + 0.001]), by_stretch=seeds[None])


def test_holm_worked_out_by_hand() -> None:
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.9, 0.8]) == [1, 1]
    assert holm([]) == []


def test_each_family_is_corrected_on_its_own() -> None:
    asked = [question(name=name, family=family) for name, family in (("a", "h1"), ("b", "h2"), ("c", "h1"))]
    first, alone, second = answers([face(one, [steady(0.01)]) for one in asked])
    assert first.adjusted_p_value == second.adjusted_p_value == pytest.approx(2 * first.p_value)
    assert alone.adjusted_p_value == alone.p_value


@pytest.mark.parametrize(
    ("differences", "answer"),
    [
        ((0.4, 0.4, 0.4, -0.1), "yes"),
        ((0.6, 0.6, -0.1, -0.1), "cannot_tell"),  # the mean is just as clear
        ((-0.4, -0.4, -0.4, 0.1), "no"),
        ((-0.6, -0.6, 0.1, 0.1), "cannot_tell"),
    ],
)
def test_three_windows_out_of_four_have_to_agree_with_the_mean(
    differences: tuple[float, ...], answer: str
) -> None:
    (found,) = answers([face(question(), [steady(one) for one in differences])])
    assert found.adjusted_p_value < 0.001
    assert found.answer == answer


def test_a_clear_winner_and_its_opposite() -> None:
    windows = steps(np.random.default_rng(0), effects=(0, 1.5))
    better = ask(question(), [(strong, weak) for weak, strong in windows])
    assert (better.answer, better.periods_won, better.pairs_won) == ("yes", (4, 4), (12, 12))
    assert better.interval[0] > 0
    assert better.p_value == better.adjusted_p_value < 0.05
    worse = ask(question(), [(weak, strong) for weak, strong in windows])
    assert (worse.answer, worse.periods_won) == ("no", (0, 4))
    assert worse.difference == pytest.approx(-better.difference)


def test_a_model_never_beats_itself() -> None:
    windows = steps(np.random.default_rng(0))
    same = ask(question(), [(ours, ours) for ours, _ in windows])
    assert (same.answer, same.p_value, same.difference, same.periods_won) == ("cannot_tell", 1, 0, (0, 4))


def test_with_a_cost_the_lowest_wins() -> None:
    nobody, everybody = (ranking([0] * 4, probability=one) for one in (0.0, 1.0))
    found = ask(question(metric="cost_per_thousand_5"), [([nobody] * 2, [everybody] * 2)])
    assert found.difference == 1000 * 5 * 4 / 40 - 1000 * 36 / 40  # lets all go, against reviewing it all
    assert (found.answer, found.periods_won) == ("yes", (4, 4))


def test_with_a_single_window_each_day_counts() -> None:
    good, bad = ranking([0, 0, 0, 5]), ranking([5, 5, 5, 0])
    found = ask(question(), [([good] * 2, [bad] * 2)])
    assert (found.periods_won, found.pairs_won) == ((3, 4), (2, 2))


def test_a_margin_moves_the_bar() -> None:
    windows = steps(np.random.default_rng(0), effects=(0, 1.5))
    better = [(strong, weak) for weak, strong in windows]
    size = ask(question(), better).difference
    assert ask(question(margin=2 * size), better).answer == "no"
    assert ask(question(margin=size), better).answer == "cannot_tell"
    slightly_worse = [(theirs, ours) for ours, theirs in steps(np.random.default_rng(0), effects=(0, 0))]
    assert ask(question(expects="not_worse", margin=0.5), slightly_worse).answer == "yes"


@pytest.mark.parametrize(
    ("bar", "expects", "answer"),
    [(0.05, "better", "yes"), (0.05, "worse", "no"), (0.99, "worse", "yes"), (0.99, "better", "no")],
)
def test_a_variant_can_be_asked_about_a_number(bar: float, expects: str, answer: str) -> None:
    windows = [(ours, bar) for ours, *_ in steps(np.random.default_rng(0), effects=(0,))]
    asked = question(against=bar, expects=expects, metric="normalized_average_precision")
    found = ask(asked, windows)
    assert found.answer == answer
    assert found.interval[0] < found.difference < found.interval[1]


def test_what_a_window_does_not_define_is_an_error_and_not_an_answer() -> None:
    nothing = ranking([0] * 4)
    silent = Sample.of(nothing.score, nothing.illicit & False, nothing.known, nothing.stretch)
    with pytest.raises(ExperimentError, match="average_precision"):
        ask(question(), [([silent] * 2, [silent] * 2)])


def test_five_variants_that_improve_nothing_are_almost_never_taken_for_good() -> None:
    asked = [question(name=f"v{number}", family="useless") for number in range(5)]
    metric, taken, careless = METRICS["average_precision"], 0, 0
    for seed in range(300):
        windows = steps(np.random.default_rng(seed), effects=(0,) * 6, seeds=2)
        base, *rest = zip(*[[measured(metric, model) for model in models] for models in windows], strict=True)
        faced = [
            face(one, [ours.minus(theirs) for ours, theirs in zip(variant, base, strict=True)])
            for one, variant in zip(asked, rest, strict=True)
        ]
        found = answers(faced)
        taken += any(one.answer == "yes" for one in found)
        careless += any(one.p_value < 0.05 and one.difference > 0 for one in found)
    assert taken / 300 < 0.05
    assert careless > 2 * taken  # without the correction and the count of windows, many more would pass
