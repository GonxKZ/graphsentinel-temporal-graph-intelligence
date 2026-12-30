"""What a training may look at, and when it is not done again."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel

from graphsentinel.components import DETECTORS
from graphsentinel.contracts.arrays import Floats, Ints
from graphsentinel.contracts.datasets import World
from graphsentinel.contracts.detectors import Detector, FitReport, TrainingWindow
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.evaluation import ExperimentError
from graphsentinel.evaluation.controls import CONTROLS
from graphsentinel.evaluation.plan import Planner
from graphsentinel.evaluation.training import Library, obtain
from graphsentinel.runs import Request, fingerprint
from graphsentinel.settings import data_root
from tests.unit.evaluation.folders import experiment, trainings

EVENTS = """
dataset = "synthetic_events"
seeds = [0]
label_delay = 1440
calibration = "none"

[[variant]]
name = "close"
detector = "event_boosting"
timing = { moment = "close", delay = 720 }
params = { trees = { trees = 10, depth = 3, threads = 1 } }
periods = [0]
"""


@pytest.fixture
def asked(root: object) -> Request:
    """Ask for one training that waits twelve hours before each decision."""
    assert root
    (request,) = Planner(Library(data_root())).plan(experiment(data_root().parent, text=EVENTS)).requests()
    return request


def changed(change: Callable[[World], World], asked: Request) -> tuple[Request, Library]:
    """Return a library whose data are others, and the same question about them."""
    library = Library(data_root())
    loaded = library.load(asked.dataset)
    world = change(loaded.world)
    data = replace(loaded, world=world, sha256=fingerprint(world))
    other = Library(data_root(), {(asked.dataset, False): data})
    return asked.model_copy(update={"dataset_sha256": data.sha256, "scored_on_sha256": data.sha256}), other


def scores(change: Callable[[World], World], asked: Request) -> tuple[Ints, Floats]:
    return obtain(*changed(change, asked)).scores()


def test_scoring_at_close_does_not_read_what_comes_after_the_window(asked: Request) -> None:
    targets, logits = obtain(asked, Library(data_root())).scores()
    cut, again = scores(lambda world: world.before(asked.period.score_end), asked)
    np.testing.assert_array_equal(cut, targets)
    np.testing.assert_array_equal(again, logits)
    time = Library(data_root()).load(asked.dataset).world.time
    # Those whose wait would end after the window are not scored.
    assert time[targets].min() >= asked.period.score_start
    assert asked.period.score_end - 730 < time[targets].max() < asked.period.score_end - 720


class Watched:
    """A detector that remembers until when it was told, to learn and to score."""

    def __init__(self, detector: Detector[EventLog]) -> None:
        self._detector = detector
        self.window: TrainingWindow | None = None
        self.told: list[int] = []

    def fit(self, data: EventLog, window: TrainingWindow, *, seed: int) -> FitReport:
        self.window = window
        self.told.append(int(data.time[-1]))
        return self._detector.fit(data, window, seed=seed)

    def logits(self, data: EventLog, targets: Ints) -> Floats:
        self.told.append(int(data.time[-1]))
        return self._detector.logits(data, targets)

    def save(self, folder: Path) -> None:
        self._detector.save(folder)


def test_a_detector_is_given_nothing_that_comes_later(
    asked: Request, monkeypatch: pytest.MonkeyPatch
) -> None:
    # It also cuts what it reads by itself, so its scores would not tell.
    spec = DETECTORS.load(asked.detector)
    watched = Watched(spec.build(spec.params.model_validate(asked.params), asked.timing))

    def build(_: BaseModel, __: Timing) -> Watched:
        return watched

    monkeypatch.setattr("graphsentinel.detectors.event_boosting.SPEC", replace(spec, build=build))
    obtain(asked, Library(data_root()))
    period, (learnt, scored) = asked.period, watched.told
    assert learnt < period.train_end <= scored < period.score_end
    # The whole wait has to fit before the end of training, and the class has to be known by then.
    assert watched.window == TrainingWindow(
        loss_start=period.train_start,
        loss_end=period.train_end - asked.timing.delay,
        labels_before=period.train_end - asked.label_delay,
    )


def test_it_learns_only_from_classes_that_were_known_in_time(asked: Request) -> None:
    whole = scores(lambda world: world, asked)[1]
    instant = asked.period.train_end - asked.label_delay

    def hidden_from(start: int) -> Callable[[World], World]:
        return lambda world: world.with_labels(world.labels.hide(world.time >= start))

    np.testing.assert_array_equal(scores(hidden_from(instant), asked)[1], whole)
    assert not np.array_equal(scores(hidden_from(instant - 1440), asked)[1], whole)


def test_it_can_learn_only_from_the_last_days(asked: Request) -> None:
    last = asked.model_copy(update={"train_last": 2 * 1440})
    start = asked.period.train_end - 2 * 1440

    def without_the_first(world: World) -> World:
        return world.with_labels(world.labels.hide(world.time < start))

    np.testing.assert_array_equal(scores(without_the_first, asked)[1], scores(lambda world: world, last)[1])


def test_a_window_where_nothing_happened_is_told(asked: Request) -> None:
    with pytest.raises(ExperimentError, match="synthetic_events has nothing to score in 2023-11-19"):
        scores(lambda world: world.before(asked.period.score_start), asked)
    assert trainings() == set()


def test_what_is_done_is_not_done_again(asked: Request) -> None:
    library = Library(data_root())
    first, again = obtain(asked, library), obtain(asked, library)
    assert again.record.provenance.started_at == first.record.provenance.started_at
    assert trainings() == {asked.sha256}


def test_another_data_set_is_scored_with_the_same_model(asked: Request) -> None:
    library = Library(data_root())
    loaded = library.load(asked.dataset)
    twin = replace(loaded, sha256="f" * 64)
    both = Library(data_root(), {(asked.dataset, False): loaded, ("twin", False): twin})
    elsewhere = asked.model_copy(update={"scored_on": "twin", "scored_on_sha256": twin.sha256})
    found = obtain(elsewhere, both)
    assert trainings() == {asked.sha256, elsewhere.sha256}  # the one that scored its own data is there too
    assert found.record.detector_sha256 == obtain(asked, both).record.detector_sha256
    np.testing.assert_array_equal(found.scores()[1], obtain(asked, both).scores()[1])


@pytest.mark.parametrize("name", ["shuffled_labels", "held_out_accounts", "missing_history"])
def test_a_control_acts_only_where_it_says(name: str, asked: Request) -> None:
    library, control, spec = Library(data_root()), CONTROLS.load(name), DETECTORS.load(asked.detector)
    world, period, timing = library.load(asked.dataset).world, asked.period, Timing(moment=Moment.ARRIVAL)
    past, seen = world.before(period.train_end), world.before(period.score_end)
    if control.stage == "training":
        past = control.apply(past, 0)
    else:
        seen = control.apply(seen, 0)
    detector = spec.build(spec.params.model_validate(asked.params), timing)
    window = TrainingWindow(period.train_start, period.train_end, period.train_end - asked.label_delay)
    detector.fit(past, window, seed=0)
    run = obtain(asked.model_copy(update={"timing": timing, "control": name}), library)
    targets, logits = run.scores()
    np.testing.assert_allclose(logits, detector.logits(seen, targets), rtol=1e-6)
    there = seen.between(period.score_start, period.score_end)
    assert (len(targets) < len(there)) is (name == "missing_history")
