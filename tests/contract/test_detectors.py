"""Rules that every detector keeps. A new module in `detectors` is tested without touching this file."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from graphsentinel.components import DATASETS, DETECTORS
from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.datasets import AnyDatasetSpec, LoadOptions, World
from graphsentinel.contracts.detectors import AnyDetectorSpec, Detector, OnlineDetector, TrainingWindow
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.timing import Moment, Period, Timing
from graphsentinel.data.synthetic import DAY
from graphsentinel.graph.memory import AccountIndex
from tests.support.worlds import beyond, poisoned

CASES = [(name, moment) for name in DETECTORS.names() for moment in sorted(DETECTORS.load(name).moments)]
TOLERANCE = 1e-4  # in logits: a network in single precision changes its last digits with the batch


@dataclass(frozen=True, slots=True)
class Trained:
    """A detector trained twice with the same seed. No test trains it again."""

    spec: AnyDetectorSpec
    world: World
    period: Period
    timing: Timing
    targets: Ints
    detector: Detector[Any]
    twin: Detector[Any]  # it learnt from data that lie about every class it had no right to know


def synthetic_source(world: type) -> AnyDatasetSpec:
    specs = (DATASETS.load(name) for name in DATASETS.names())
    found = [spec for spec in specs if spec.synthetic and spec.world is world]
    assert found, f"{world.__name__} needs a synthetic data set: without it nobody checks its detectors"
    return found[0]


@pytest.fixture(scope="module", params=CASES, ids=lambda case: f"{case[0]}-{case[1]}")
def trained(request: pytest.FixtureRequest) -> Trained:
    name, moment = request.param
    spec = DETECTORS.load(name)
    source = synthetic_source(spec.world)
    world, period = source.load(LoadOptions(root=Path())), source.validation[0]
    events = spec.world is EventLog
    timing = Timing(moment=moment, delay=DAY // 2 if moment is Moment.CLOSE and events else 0)
    known_until = period.train_end - (DAY if events else 1)  # a class takes a day, or a step, to be known
    window = TrainingWindow(period.train_start, period.train_end - timing.delay, known_until)

    def fit(data: World) -> Detector[Any]:
        detector = spec.build(spec.quick, timing)
        detector.fit(data.before(period.train_end), window, seed=0)
        return detector

    targets = world.between(period.score_start, period.score_end)[:300]
    return Trained(spec, world, period, timing, targets, fit(world), fit(poisoned(world, known_until)))


def test_only_the_seed_and_the_known_classes_decide_what_it_learns(trained: Trained) -> None:
    first, second = (one.logits(trained.world, trained.targets) for one in (trained.detector, trained.twin))
    assert np.isfinite(first).all()
    assert len(np.unique(first)) > 10  # a detector that always answers the same would pass everything
    np.testing.assert_array_equal(first, second)


def test_it_scores_the_same_when_the_later_data_are_missing(trained: Trained) -> None:
    last = trained.timing.cuts(trained.world.time[trained.targets]).max()
    enough = trained.world.before(int(last) + 1)
    found = [trained.detector.logits(world, trained.targets) for world in (enough, trained.world)]
    np.testing.assert_allclose(*found, rtol=0, atol=TOLERANCE)


def test_what_a_decision_may_not_see_does_not_move_it(trained: Trained) -> None:
    for target in trained.targets[::60].tolist():
        one = np.array([target])
        worlds = (trained.world, beyond(trained.world, trained.timing, target))
        found = [trained.detector.logits(world, one) for world in worlds]
        np.testing.assert_allclose(*found, rtol=0, atol=TOLERANCE)


def test_a_saved_detector_scores_the_same(trained: Trained, tmp_path: Path) -> None:
    trained.detector.save(tmp_path / "model")
    again = trained.spec.load(tmp_path / "model").logits(trained.world, trained.targets)
    np.testing.assert_array_equal(again, trained.detector.logits(trained.world, trained.targets))


def test_one_by_one_is_the_same_as_in_bulk(trained: Trained) -> None:
    detector, world = trained.detector, trained.world
    if not isinstance(detector, OnlineDetector) or not isinstance(world, EventLog):
        pytest.skip("this detector is only used in experiments")
    index, few = AccountIndex.build(world), trained.targets[:60]
    cuts = trained.timing.cuts(world.time[few])
    bulk = trained.detector.logits(world, few)
    for event, cut, expected in zip(few.tolist(), cuts.tolist(), bulk.tolist(), strict=True):
        operation, view = world.operation(event), index.view(cut, frozenset({event}))
        logit = detector.logit(operation, view)
        assert logit == pytest.approx(expected, abs=TOLERANCE)
        parts = detector.contributions(operation, view)
        assert abs(sum(parts.values()) - logit) <= TOLERANCE + 0.01 * abs(logit - parts["base"])
