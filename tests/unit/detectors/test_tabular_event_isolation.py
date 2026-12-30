"""The isolation forest: what is rare, without a single class. Being rare and being illicit are two things."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.ensemble import IsolationForest  # pyright: ignore[reportMissingTypeStubs]

from graphsentinel.contracts.detectors import TrainingWindow
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.timing import Timing
from graphsentinel.data.synthetic import DAY, START, synthetic_events
from graphsentinel.detectors._tabular import Isolation, IsolationSettings, sample
from graphsentinel.detectors.event_isolation import EventIsolation, EventIsolationParams
from graphsentinel.graph.columns import HistoryColumns
from graphsentinel.graph.history import history_table

LOG, END = synthetic_events(1).log, START + 7 * DAY
WINDOW = TrainingWindow(START + DAY, END, END - DAY)
TARGETS = LOG.between(END, END + DAY)
SETTINGS = IsolationSettings(trees=20, fraction=0.2)


def fitted(log: EventLog, window: TrainingWindow = WINDOW) -> EventIsolation:
    detector = EventIsolation(EventIsolationParams(isolation=SETTINGS), Timing())
    detector.fit(log, window, seed=3)
    return detector


def test_a_saved_forest_isolates_as_scikit_learn(tmp_path: Path) -> None:
    fitted(LOG).save(tmp_path)
    logits = EventIsolation.load(tmp_path).logits(LOG, TARGETS)
    drawn = sample(LOG, WINDOW, 0.2)
    learnt, asked = (history_table(LOG, some, HistoryColumns(), LOG.time[some]) for some in (drawn, TARGETS))
    same: dict[str, Any] = {"n_estimators": 20, "max_samples": 256, "random_state": 3}
    model: Any = IsolationForest(**same)
    model.fit(learnt)
    np.testing.assert_allclose(1 / (1 + np.exp(-logits)), -model.score_samples(asked), rtol=1e-12)


def test_it_reads_no_class() -> None:
    logits = fitted(LOG).logits(LOG, TARGETS)
    everything = np.ones(len(LOG), dtype=np.bool_)
    unknown = LOG.with_labels(LOG.labels.hide(everything))
    swapped = LOG.with_labels(LOG.labels.take(np.arange(len(LOG))[::-1]))
    for log in (unknown, swapped):
        np.testing.assert_array_equal(fitted(log).logits(log, TARGETS), logits)
    nothing_known_yet = TrainingWindow(WINDOW.loss_start, WINDOW.loss_end, START)
    np.testing.assert_array_equal(fitted(LOG, nothing_known_yet).logits(LOG, TARGETS), logits)


def test_what_is_far_from_everything_is_isolated_sooner() -> None:
    crowd = np.random.default_rng(0).normal(size=(500, 2)).astype(np.float32)
    forest = Isolation.fit(crowd, ["x", "y"], IsolationSettings(), seed=0)
    middle, alone = forest.logits(np.array([[0, 0], [9, -9]], dtype=np.float32)).tolist()
    assert middle < 0 < alone  # zero is what a row of the size of the sample would take on average


def test_a_crowd_smaller_than_its_sample_is_used_whole() -> None:
    few = np.arange(10, dtype=np.float32)[:, None]
    logits = Isolation.fit(few, ["x"], IsolationSettings(trees=50), seed=0).logits(few)
    assert logits[[0, 9]].min() > logits[4:6].max()


def test_a_single_row_isolates_nothing() -> None:
    with pytest.raises(ValueError, match="two"):
        Isolation.fit(np.zeros((1, 1), dtype=np.float32), ["x"], IsolationSettings(), seed=0)
