"""The interval has to hold the truth as often as it says, and it is told what it has to count."""

from collections.abc import Callable
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
from scipy.stats import t

from graphsentinel.evaluation.intervals import GROUPS, Estimate, Window, estimate, groups, measured
from graphsentinel.evaluation.metrics import METRICS
from tests.unit.evaluation.simulation import Trained, accounts, steps

AP = METRICS["average_precision"]


def window(by_seed: list[float], without: list[list[float]]) -> Window:
    return Window(np.array(by_seed), np.array(without), by_stretch=np.array([by_seed]))


def test_the_formula_worked_out_by_hand() -> None:
    windows = [
        # One row for each block that is left out, and the mean of both seeds is what counts.
        window([0.1, 0.3], [[0.0, 0.2], [0.1, 0.3], [0.2, 0.4]]),
        window([0.0, 0.2], [[0.1, 0.1], [0.0, 0.2], [0.4, 0.4]]),
    ]
    blocks = 2 / 3 * (0.02 + 0.06) / 4  # three blocks in each window, and two windows
    seeds = (0.02 + 0.02) / (2 * 4)
    freedom = (blocks + seeds) ** 2 / (blocks**2 / 4 + seeds**2 / 2)
    found = estimate(windows)
    assert (found.value, found.error**2, found.freedom) == pytest.approx((0.15, blocks + seeds, freedom))
    half = t.ppf(0.975, freedom) * (blocks + seeds) ** 0.5
    assert found.interval == pytest.approx((0.15 - half, 0.15 + half))
    assert found.p_value(0.15 - half) == pytest.approx(0.05)
    assert found.p_value(0.15) == pytest.approx(1)


def test_leaving_a_block_out_is_measuring_without_it() -> None:
    (ours, theirs), *_ = steps(np.random.default_rng(0), windows=1)
    found = measured(AP, ours).minus(measured(AP, theirs))
    by_hand = [AP.value(a) - AP.value(b) for a, b in zip(ours, theirs, strict=True)]
    np.testing.assert_allclose(found.by_seed, by_hand)
    ours, theirs = (tuple(one.part(one.block != 2) for one in model) for model in (ours, theirs))
    by_hand = [AP.value(a) - AP.value(b) for a, b in zip(ours, theirs, strict=True)]
    np.testing.assert_allclose(found.without[2], by_hand)
    assert found.without.shape == (5, 3)
    np.testing.assert_array_equal(found.only([2, 0]).without, found.without[:, [2, 0]])


def test_two_equal_models_differ_in_nothing() -> None:
    (ours, _), *_ = steps(np.random.default_rng(0), windows=1)
    found = estimate([measured(AP, ours).minus(measured(AP, ours))])
    assert (found.interval, found.p_value(0), found.p_value(0.1)) == ((0, 0), 1, 0)


def test_one_seed_or_one_block_cannot_tell_how_much_they_change() -> None:
    with pytest.raises(ValueError, match="two seeds"):
        estimate([window([0.1], [[0.1], [0.2]])])
    with pytest.raises(ValueError, match="two blocks"):
        estimate([window([0.1, 0.2], [[0.1, 0.2]])])


def test_blocks_are_dealt_whole_evenly_and_always_in_the_same_way() -> None:
    block = np.random.default_rng(0).integers(0, 730, 5000) * 7
    dealt = groups(block)
    assert set(dealt.tolist()) == set(range(GROUPS))
    pairs = np.unique(np.column_stack([block, dealt]), axis=0)
    names, together = np.unique(pairs[:, 0], return_counts=True)
    assert (together == 1).all()
    size = np.bincount(pairs[:, 1])
    assert len(names) // GROUPS <= size.min() <= size.max() <= len(names) // GROUPS + 1
    np.testing.assert_array_equal(dealt, groups(block))
    assert groups(np.array([30, 10, 30, 20])).tolist() == [2, 0, 2, 1]  # with few, each one is alone


def test_a_difference_as_large_as_the_detectable_one_is_seen_eight_times_out_of_ten() -> None:
    rng, freedom = np.random.default_rng(0), 8
    detectable = Estimate(0, 1, freedom).detectable
    error = np.sqrt(rng.chisquare(freedom, 4000) / freedom)
    values = rng.normal(detectable, 1, 4000)
    seen = [Estimate(v, e, freedom).p_value(0) < 0.05 for v, e in zip(values, error, strict=True)]
    assert np.mean(seen) == pytest.approx(0.8, abs=0.03)


def difference(trained: Trained) -> Window:
    ours, theirs = (measured(AP, model) for model in trained)
    return theirs.minus(ours)


def calm(window: Window) -> Window:
    """The same window, for whoever forgets that another training would give something else."""
    return replace(window, by_seed=np.full_like(window.by_seed, window.by_seed.mean()))


def loose(trained: Trained) -> Trained:
    """The same models, for whoever takes every row for independent of the rest."""
    place = np.random.default_rng(1).integers(0, 10, len(trained[0][0].score))
    return [tuple(replace(one, block=place) for one in model) for model in trained]


def holds(found: list[Estimate], truth: float) -> float:
    return float(np.mean([low <= truth <= high for low, high in (one.interval for one in found)]))


@pytest.mark.parametrize(
    ("world", "told"),  # docs/matematicas/evaluacion.md gives these numbers
    [
        pytest.param(
            partial(steps, effects=(0, 0.3)), (0.964, 0.916, 0.844), id="twenty steps in four windows"
        ),
        pytest.param(
            partial(accounts, effect=0.3), (0.946, 0.884, 0.888), id="four hundred accounts in one window"
        ),
    ],
)
def test_the_interval_holds_the_truth_as_often_as_it_says(
    world: Callable[[np.random.Generator], list[Trained]], told: tuple[float, ...]
) -> None:
    worlds = [world(np.random.default_rng(seed)) for seed in range(500)]
    windows = [[difference(trained) for trained in one] for one in worlds]
    found = [estimate(one) for one in windows]
    truth = float(np.mean([one.value for one in found]))
    ours = holds(found, truth)
    no_seeds = holds([estimate([calm(window) for window in one]) for one in windows], truth)
    no_blocks = holds([estimate([difference(loose(trained)) for trained in one]) for one in worlds], truth)
    assert 0.92 <= ours <= 0.97
    assert max(no_seeds, no_blocks) < 0.92
    assert (ours, no_seeds, no_blocks) == pytest.approx(told, abs=0.01)
