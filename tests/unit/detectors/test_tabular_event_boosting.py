"""XGBoost on the history of each account: what is not in the contract that every detector keeps."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xgboost as xgb
from pydantic import ValidationError

from graphsentinel.components import DETECTORS
from graphsentinel.contracts.datasets import World
from graphsentinel.contracts.detectors import TrainingWindow
from graphsentinel.contracts.timing import Timing
from graphsentinel.data.synthetic import DAY, START, synthetic_events, synthetic_transactions
from graphsentinel.detectors._boosting import Trees, TreeSettings
from graphsentinel.detectors.event_boosting import EventBoosting, EventBoostingParams
from graphsentinel.graph.memory import AccountIndex

LOG, END = synthetic_events(1).log, START + 7 * DAY


def fitted(**settings: float) -> EventBoosting:
    trees = TreeSettings.model_validate({"trees": 20, "depth": 4, **settings})
    detector = EventBoosting(EventBoostingParams(trees=trees), Timing())
    detector.fit(LOG.before(END), TrainingWindow(START + DAY, END, END), seed=0)
    return detector


@pytest.mark.parametrize("licit_fraction", [1, 0.2])
def test_the_contributions_add_up_to_the_logit_also_after_sampling(licit_fraction: float) -> None:
    detector, index = fitted(licit_fraction=licit_fraction), AccountIndex.build(LOG)
    for event in LOG.between(END, END + DAY)[:40].tolist():
        operation, view = LOG.operation(event), index.view(int(LOG.time[event]))
        parts = detector.contributions(operation, view)
        assert sum(parts.values()) == pytest.approx(detector.logit(operation, view), abs=1e-4)


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("trees", 10),
        ("depth", 2),
        ("learning_rate", 0.3),
        ("row_share", 0.4),
        ("column_share", 0.4),
        ("min_child_weight", 20),
        ("l2", 50),
        ("licit_fraction", 0.5),
    ],
)
def test_every_setting_reaches_the_model(setting: str, value: float) -> None:
    """One that did nothing would leave its study comparing a model with itself."""
    targets = LOG.between(END, END + DAY)
    assert (fitted(**{setting: value}).logits(LOG, targets) != fitted().logits(LOG, targets)).mean() > 0.5


@pytest.mark.parametrize(
    ("name", "world", "window"),
    [
        ("event_boosting", LOG, TrainingWindow(START + DAY, END, END)),
        ("transaction_boosting", synthetic_transactions(1), TrainingWindow(1, 9, 9)),
    ],
    ids=["operations", "transactions"],
)
def test_an_opened_model_scores_with_the_threads_of_its_settings(
    name: str, world: World, window: TrainingWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """XGBoost does not save them, and left to itself it takes every core to score a single row."""
    spec = DETECTORS.load(name)
    detector = spec.build(spec.params.model_validate({"trees": {"trees": 2, "threads": 3}}), Timing())
    detector.fit(world, window, seed=0)
    detector.save(tmp_path)
    predict, threads = xgb.Booster.predict, list[str]()

    def watched(model: xgb.Booster, *asked: Any, **how: Any) -> Any:
        threads.append(json.loads(model.save_config())["learner"]["generic_param"]["nthread"])
        return predict(model, *asked, **how)

    monkeypatch.setattr(xgb.Booster, "predict", watched)
    spec.load(tmp_path).logits(world, np.arange(1))
    assert threads == ["3"]


@pytest.mark.parametrize(
    "wrong",
    [
        {"windows": ()},
        {"windows": (0, 1440)},
        {"windows": (60, 60)},
        {"trees": {"licit_fraction": 0}},
        {"trees": {"row_share": 1.5}},
        {"trees": {"column_share": 0}},
        {"trees": {"trees": 0}},
    ],
)
def test_parameters_without_a_meaning_are_rejected(wrong: dict[str, object]) -> None:
    (field,) = wrong
    with pytest.raises(ValidationError, match=field):
        EventBoostingParams.model_validate(wrong)


def test_trees_need_something_to_tell_apart() -> None:
    rows = np.zeros((10, 1), dtype=np.float32)
    for illicit in (np.zeros(10, dtype=np.bool_), np.ones(10, dtype=np.bool_)):
        with pytest.raises(ValueError, match="both classes"):
            Trees.fit(rows, illicit, ["column"], TreeSettings(trees=1), seed=0)


def test_a_detector_that_has_learnt_nothing_says_so() -> None:
    with pytest.raises(RuntimeError, match="has not been fitted"):
        EventBoosting(EventBoostingParams(), Timing()).logits(LOG, np.arange(3))
