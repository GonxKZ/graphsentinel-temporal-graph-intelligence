"""Metrics against scikit-learn where it has them, and against cases worked out by hand where it does not."""

from dataclasses import replace

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from graphsentinel.contracts.arrays import Floats, Ints, Mask
from graphsentinel.evaluation.metrics import (
    METRICS,
    Sample,
    area_over_time,
    calibration_error,
    measure,
    queue,
)
from tests.unit.evaluation import reference

ALL: Mask = np.ones(300, dtype=np.bool_)  # every class is known
DAY: Ints = np.zeros(300, dtype=np.int64)  # everything happens on the same day


@st.composite
def scored(draw: st.DrawFn, smallest: int = 4) -> tuple[Floats, Mask, Mask, Ints]:
    """Few distinct scores, so that many tie, and any mixture of known and unknown classes."""
    size = draw(st.integers(smallest, 80))
    score = draw(arrays(np.int64, size, elements=st.integers(-8, 8))) / 4
    illicit, known = (draw(arrays(np.bool_, size)) for _ in range(2))
    stretch = np.sort(draw(arrays(np.int64, size, elements=st.integers(0, 3))))
    return score, illicit, known, stretch


def sigmoid(logit: Floats) -> Floats:
    return 1 / (1 + np.exp(-logit))


@settings(deadline=None)
@given(scored())
def test_it_agrees_with_scikit_learn(case: tuple[Floats, Mask, Mask, Ints]) -> None:
    score, illicit, known, stretch = case
    seen, truth = score[known], illicit[known]
    assume(truth.any() and not truth.all())
    found = measure(Sample.of(score, illicit, known, stretch).with_probability(sigmoid, threshold=0.5))
    expected = {
        "average_precision": reference.average_precision(truth, seen),
        "roc_auc": reference.roc_auc(truth, seen),
        "f1": reference.f1(truth, seen >= 0.5, "binary"),
        "macro_f1": reference.f1(truth, seen >= 0.5, "macro"),
        "brier": reference.brier(truth, sigmoid(seen)),
        "brier_skill": reference.brier_skill(truth, sigmoid(seen)),
    }
    assert {name: found[name] for name in expected} == pytest.approx(expected, abs=1e-12)
    assert found["alerts"] == (seen >= 0.5).sum()
    share = truth.mean()
    assert found["normalized_average_precision"] == pytest.approx(
        (expected["average_precision"] - share) / (1 - share), abs=1e-12
    )


@settings(deadline=None)
@given(scored(), st.data())
def test_what_is_stored_behind_an_unknown_class_moves_nothing(
    case: tuple[Floats, Mask, Mask, Ints], data: st.DataObject
) -> None:
    score, illicit, known, stretch = case
    lies = data.draw(arrays(np.bool_, len(score)))
    honest, lying = (
        measure(Sample.of(score, classes, known, stretch).with_probability(sigmoid, threshold=0.0))
        for classes in (illicit, np.where(known, illicit, lies))
    )
    assert honest == lying


def test_the_queue_of_each_day_worked_out_by_hand() -> None:
    # Day 0: illicit, unknown, licit, illicit. Day 1: unknown, illicit, licit; its first two tie.
    score = np.array([9, 8, 7, 1, 5, 5, 2.0])
    illicit = np.array([1, 0, 0, 1, 0, 1, 0], dtype=np.bool_)
    known = np.array([1, 0, 1, 1, 0, 1, 1], dtype=np.bool_)
    sample = Sample.of(score, illicit, known, np.array([0, 0, 0, 0, 1, 1, 1]))
    assert queue(sample, 2) == {
        "precision_at_2": 1.0,  # two illicit out of the two with a class
        "precision_at_2_low": 2 / 4,
        "precision_at_2_high": 4 / 4,
        "coverage_at_2": 2 / 4,
        "recall_at_2": 2 / 3,
    }
    # The tie of day 1 is broken by position, so with one place the unknown one gets it.
    assert queue(sample, 1)["precision_at_1_high"] == 1.0
    assert queue(sample, 1)["coverage_at_1"] == 1 / 2
    # A day with fewer targets than places offers only those that it has.
    assert queue(sample, 100)["coverage_at_100"] == 5 / 7


@settings(deadline=None)
@given(scored(), st.data())
def test_the_bounds_of_the_queue_hold_the_truth_whatever_is_hidden(
    case: tuple[Floats, Mask, Mask, Ints], data: st.DataObject
) -> None:
    score, illicit, seen, stretch = case
    hide_one_class = data.draw(st.sampled_from([None, True, False]))
    known = seen if hide_one_class is None else illicit != hide_one_class
    whole, hidden = (Sample.of(score, illicit, one, stretch) for one in (np.ones_like(known), known))
    for size in (1, 3, 10, 50):
        truth, found = queue(whole, size), queue(hidden, size)
        assert found[f"precision_at_{size}_low"] <= truth[f"precision_at_{size}"]
        assert truth[f"precision_at_{size}"] <= found[f"precision_at_{size}_high"]


def test_the_calibration_error_worked_out_by_hand() -> None:
    probability = np.array([0.9, 0.7, 0.4, 0.2])
    sample = Sample.of(probability, np.array([1, 1, 0, 0], dtype=np.bool_), ALL[:4], DAY[:4])
    judged = sample.with_probability(lambda score: score, threshold=0.5)
    # Two bins, (0.8 against 1) and (0.3 against 0), and no variance to take away inside either.
    assert calibration_error(judged, bins=2) == pytest.approx((0.5 * 0.2**2 + 0.5 * 0.3**2) ** 0.5)
    # With one of each class in both bins, what chance explains is larger than what is seen.
    mixed = Sample.of(probability, np.array([1, 0, 1, 0], dtype=np.bool_), ALL[:4], DAY[:4])
    assert calibration_error(mixed.with_probability(lambda score: score, threshold=0.5), bins=2) == 0


def test_the_calibration_error_does_not_grow_because_there_are_few_cases() -> None:
    rng = np.random.default_rng(0)
    probability = rng.uniform(0.02, 0.4, (400, 300))
    illicit = rng.random(probability.shape) < probability  # perfectly calibrated
    found = [
        calibration_error(Sample.of(p, y, ALL, DAY).with_probability(lambda s: s, 0.5))
        for p, y in zip(probability, illicit, strict=True)
    ]
    usual = [_usual_error(p, y) for p, y in zip(probability, illicit, strict=True)]
    assert np.mean(np.square(found)) < np.mean(np.square(usual)) / 3


def _usual_error(probability: Floats, illicit: Mask) -> float:
    order = np.argsort(probability)
    bins = [(probability[b].mean() - illicit[b].mean()) ** 2 for b in np.array_split(order, 15)]
    return float(np.mean(bins)) ** 0.5


def test_the_cost_worked_out_by_hand() -> None:
    # Four targets with a class, one of them illicit. With 10 to 1 the alert starts at 1/11.
    probability = np.array([0.5, 0.2, 0.05, 0.01, 0.9])
    illicit = np.array([1, 0, 0, 0, 1], dtype=np.bool_)
    known = np.array([1, 1, 1, 1, 0], dtype=np.bool_)
    sample = Sample.of(probability, illicit, known, DAY[:5]).with_probability(lambda s: s, 0.5)
    found = measure(sample)
    assert found["cost_per_thousand_10"] == 1000 * 1 / 4  # one useless review
    assert found["relative_cost_10"] == 1 / 3  # reviewing everything costs three
    # With 50 to 1 it starts at 1/51, so 0.05 is an alert too.
    assert found["cost_per_thousand_50"] == 1000 * 2 / 4


def test_the_area_over_time_only_counts_stretches_with_enough_illicit_targets() -> None:
    # Day 0 is perfect, in day 1 the illicit ones come last, day 2 has nine of them and day 3 is perfect.
    rows = [(day, place, illicit) for day in range(4) for place, illicit in enumerate(_day(day))]
    stretch, place, illicit = (np.array(column) for column in zip(*rows, strict=True))
    sample = Sample.of(-place.astype(np.float64), illicit, ALL[: len(rows)], stretch)
    worst = float(np.mean([found / (10 + found) for found in range(1, 11)]))
    expected = ((1 + worst) / 2 + (worst + 1) / 2) / 2
    assert area_over_time(sample, "average_precision") == pytest.approx(expected)
    assert np.isnan(area_over_time(sample.part(sample.stretch == 0), "average_precision"))


def _day(day: int) -> list[bool]:
    return {0: [True] * 10 + [False] * 10, 1: [False] * 10 + [True] * 10, 2: [False] * 11 + [True] * 9}.get(
        day, [True] * 10 + [False] * 10
    )


def test_nothing_is_said_of_what_is_not_defined() -> None:
    nobody = measure(Sample.of(np.arange(3.0), ~ALL[:3], ALL[:3], DAY[:3]))
    assert {"average_precision", "roc_auc", "f1", "recall_at_50", "brier", "relative_cost_10"} & set(
        nobody
    ) == set()
    assert nobody["illicit"] == 0
    assert measure(Sample.of(np.empty(0), ALL[:0], ALL[:0], DAY[:0])) == {
        "targets": 0,
        "labelled": 0,
        "illicit": 0,
        "alerts": 0,
    }


@settings(deadline=None)
@given(scored(), st.data())
def test_a_group_keeps_its_places_and_a_gap_closes_up(
    case: tuple[Floats, Mask, Mask, Ints], data: st.DataObject
) -> None:
    score, illicit, known, stretch = case
    kept = data.draw(arrays(np.bool_, len(score)))
    sample = Sample.of(score, illicit, known, stretch, block=np.arange(len(score)))
    without = sample.without(~kept[sample.block])
    never_there = Sample.of(score[kept], illicit[kept], known[kept], stretch[kept])
    assert measure(without) == measure(never_there)
    np.testing.assert_array_equal(without.places(), never_there.places())
    group = sample.part(kept[sample.block])
    np.testing.assert_array_equal(group.places(), sample.places()[kept[sample.block]])


@settings(deadline=None)
@given(scored(smallest=0), st.data())
def test_leaving_every_block_out_at_once_is_the_same_as_one_by_one(
    case: tuple[Floats, Mask, Mask, Ints], data: st.DataObject
) -> None:
    score, illicit, known, stretch = case
    block = data.draw(arrays(np.int64, len(score), elements=st.integers(0, 4)))
    sample, metric = Sample.of(score, illicit, known, stretch, block), METRICS["average_precision"]
    assert metric.at_once is not None
    slowly = replace(metric, at_once=None).without(sample)
    np.testing.assert_allclose(metric.without(sample), slowly, rtol=0, atol=1e-12)


def test_every_metric_says_which_way_is_better_or_that_it_only_describes() -> None:
    assert {name for name, metric in METRICS.items() if metric.better == "low"} == {
        "brier",
        "ece",
        *(f"{cost}_{ratio}" for cost in ("cost_per_thousand", "relative_cost") for ratio in (5, 10, 50)),
    }
    assert {name for name, metric in METRICS.items() if metric.better is None} == {
        "targets",
        "labelled",
        "illicit",
        "alerts",
        "share_illicit",
        "coverage_at_50",
        "coverage_at_100",
        "coverage_at_1000",
    }


def test_a_metric_that_reads_probabilities_says_so() -> None:
    sample = Sample.of(np.linspace(-1, 1, 40), np.arange(40) % 2 == 1, ALL[:40], DAY[:40])
    calibrated = measure(sample.with_probability(sigmoid, threshold=0.0))
    assert calibrated.keys() - measure(sample).keys() == {
        name for name, metric in METRICS.items() if metric.calibrated
    }
