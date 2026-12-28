"""Nobody but `Timing` decides up to which instant a decision looks."""

import numpy as np
import pytest
from pydantic import ValidationError

from graphsentinel.contracts.detectors import TrainingWindow
from graphsentinel.contracts.labels import Labels
from graphsentinel.contracts.timing import Moment, Period, Timing
from graphsentinel.contracts.transactions import TransactionGraph

MINUTES = np.array([0, 59, 60, 125])


@pytest.mark.parametrize(
    ("timing", "expected"),
    [
        (Timing(), [0, 59, 60, 125]),
        (Timing(snapshot=60), [0, 0, 60, 120]),
        (Timing(moment=Moment.CLOSE, delay=30), [30, 89, 90, 155]),
    ],
)
def test_the_cut_of_each_decision(timing: Timing, expected: list[int]) -> None:
    assert timing.cuts(MINUTES).tolist() == expected


def test_a_decision_on_arrival_cannot_wait() -> None:
    with pytest.raises(ValidationError, match="cannot wait"):
        Timing(delay=60)


def test_a_decision_at_close_sees_every_minute() -> None:
    with pytest.raises(ValidationError, match="every minute"):
        Timing(moment=Moment.CLOSE, delay=60, snapshot=60)


def test_a_period_never_scores_what_it_trained_on() -> None:
    Period(train_start=0, train_end=5, score_start=5, score_end=6)
    with pytest.raises(ValidationError, match="train_end <= score_start"):
        Period(train_start=0, train_end=5, score_start=4, score_end=6)


def test_a_detector_learns_only_from_classes_known_in_time() -> None:
    step = np.arange(1, 7)
    nothing = np.empty(0, dtype=np.int64)
    known_at = step + np.array([0, 0, 0, 5, 0, 0])  # the class of step 4 took five steps to arrive
    labels = Labels.from_optional([False, True, None, True, False, True], known_at)
    world = TransactionGraph(step, np.zeros((6, 1), np.float32), ("c",), nothing, nothing, labels)
    targets, illicit = TrainingWindow(loss_start=2, loss_end=6, labels_before=6).targets(world)
    assert targets.tolist() == [1, 4]  # step 1 is before the loss, 3 has no class and 4 is known too late
    assert illicit.tolist() == [True, False]
