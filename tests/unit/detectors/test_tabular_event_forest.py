"""Random forests kept as arrays: they answer the same as scikit-learn, and nothing has to be unpickled."""

import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier  # pyright: ignore[reportMissingTypeStubs]

from graphsentinel.contracts.arrays import Columns, Floats
from graphsentinel.contracts.detectors import TrainingWindow
from graphsentinel.contracts.timing import Timing
from graphsentinel.data.synthetic import DAY, START, synthetic_events
from graphsentinel.detectors._tabular import ForestSettings, RandomForest, known_rows
from graphsentinel.detectors.event_forest import EventForest, EventForestParams
from graphsentinel.graph.columns import HistoryColumns
from graphsentinel.graph.history import history_table

LOG, END = synthetic_events(1).log, START + 7 * DAY
WINDOW = TrainingWindow(START + DAY, END, END)


def table(targets: Any) -> Columns:
    return history_table(LOG, targets, HistoryColumns(), LOG.time[targets])


@pytest.mark.parametrize(
    ("settings", "same"),
    [
        (ForestSettings(trees=10), {}),
        (ForestSettings(trees=10, row_share=0.2, depth=6), {"max_samples": 0.2, "max_depth": 6}),
        (ForestSettings(trees=10, split_columns=20, min_leaf=5), {"max_features": 20, "min_samples_leaf": 5}),
    ],
    ids=["whole", "short", "wide"],
)
def test_a_saved_forest_votes_as_scikit_learn(
    tmp_path: Path, settings: ForestSettings, same: dict[str, Any]
) -> None:
    detector = EventForest(EventForestParams(forest=settings), Timing())
    detector.fit(LOG, WINDOW, seed=3)
    detector.save(tmp_path)
    targets = LOG.between(END, END + 2 * DAY)
    logits = EventForest.load(tmp_path).logits(LOG, targets)
    rows, illicit = known_rows(LOG, WINDOW, 1, lambda _, chosen: table(chosen))
    model: Any = RandomForestClassifier(10, random_state=3, **same)
    model.fit(rows, illicit)
    votes: Floats = 10 * model.predict_proba(table(targets))[:, 1] + illicit.mean()
    assert len(np.unique(votes)) > 5
    np.testing.assert_allclose(logits, np.log(votes / (11 - votes)), rtol=1e-12, atol=1e-12)


def noisy(count: int, seed: int) -> tuple[Columns, Any]:
    """Rows with nulls, and a class that a few of the columns explain."""
    rng = np.random.default_rng(seed)
    rows = rng.normal(size=(count, 6)).astype(np.float32)
    rows[rng.random(rows.shape) < 0.1] = np.nan
    return rows, np.nan_to_num(rows[:, 0]) + rng.normal(size=count) > 1


def test_a_null_goes_where_scikit_learn_sends_it() -> None:
    """Also in a column that had none when it learnt."""
    rows, illicit = noisy(500, 0)
    rows[:, 1] = np.nan_to_num(rows[:, 1])
    forest = RandomForest.fit(rows, illicit, list("abcdef"), ForestSettings(trees=30), seed=0)
    model: Any = RandomForestClassifier(30, random_state=0)
    model.fit(rows, illicit)
    asked, _ = noisy(2000, 1)
    np.testing.assert_array_equal(forest.mean(asked), model.predict_proba(asked)[:, 1])


def test_a_unanimous_forest_is_not_certain_and_its_mean_does_not_move() -> None:
    """One more tree votes, and it only knows that one row in ten is illicit."""
    rows = np.repeat([0, 1], [90, 10])[:, None].astype(np.float32)
    forest = RandomForest.fit(rows, rows[:, 0] == 1, ["x"], ForestSettings(trees=20), seed=0)
    risk = 1 / (1 + np.exp(-forest.logits(rows)))
    assert risk[[0, 99]].tolist() == pytest.approx([0.1 / 21, 20.1 / 21])
    assert risk.mean() == pytest.approx(0.1)
    assert forest.logits(rows[:0]).shape == (0,)


def test_there_must_be_something_to_tell_apart() -> None:
    rows = np.zeros((10, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="both classes"):
        RandomForest.fit(rows, np.zeros(10, dtype=np.bool_), ["x"], ForestSettings(), seed=0)


class Bomb:
    """Leaves a trace if somebody unpickles it."""

    def __init__(self, trace: Path) -> None:
        self.trace = trace

    def __reduce__(self) -> tuple[Callable[..., None], tuple[Path]]:
        return Path.touch, (self.trace,)


def test_opening_a_forest_never_runs_what_it_carries(tmp_path: Path) -> None:
    rows, illicit = noisy(100, 0)
    path = tmp_path / "model.npz"
    RandomForest.fit(rows, illicit, list("abcdef"), ForestSettings(trees=3), seed=0).save(tmp_path)
    with np.load(path) as arrays:
        content = dict(arrays)
    content["value"] = np.array([Bomb(tmp_path / "trace")], dtype=object)
    np.savez(path, allow_pickle=True, **content)
    with pytest.raises(ValueError, match="allow_pickle"):
        RandomForest.load(tmp_path)
    path.write_bytes(pickle.dumps(Bomb(tmp_path / "trace")))
    with pytest.raises(ValueError, match="allow_pickle"):
        RandomForest.load(tmp_path)
    assert [file.name for file in tmp_path.iterdir()] == ["model.npz"]
