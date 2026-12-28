"""XGBoost on the history of each account: what is not in the contract that every detector keeps."""

import numpy as np
import pytest
from pydantic import ValidationError

from graphsentinel.contracts.detectors import TrainingWindow
from graphsentinel.contracts.timing import Timing
from graphsentinel.data.synthetic import DAY, START, synthetic_events
from graphsentinel.detectors._boosting import Trees, TreeSettings, sample
from graphsentinel.detectors.event_boosting import EventBoosting, EventBoostingParams
from graphsentinel.graph.memory import AccountIndex

LOG, END = synthetic_events(1).log, START + 7 * DAY


def fitted(licit_fraction: float) -> EventBoosting:
    trees = TreeSettings(trees=20, depth=4, threads=1, licit_fraction=licit_fraction)
    detector = EventBoosting(EventBoostingParams(trees=trees), Timing())
    detector.fit(LOG.before(END), TrainingWindow(START + DAY, END, END), seed=0)
    return detector


@pytest.mark.parametrize("licit_fraction", [1, 0.2])
def test_the_contributions_add_up_to_the_logit_also_after_sampling(licit_fraction: float) -> None:
    detector, index = fitted(licit_fraction), AccountIndex.build(LOG)
    for event in LOG.between(END, END + DAY)[:40].tolist():
        operation, view = LOG.operation(event), index.view(int(LOG.time[event]))
        parts = detector.contributions(operation, view)
        assert sum(parts.values()) == pytest.approx(detector.logit(operation, view), abs=1e-4)


def test_leaving_licit_operations_out_does_not_inflate_the_risk() -> None:
    targets, illicit = LOG.labels.select(LOG.between(END, END + 3 * DAY))
    logits = fitted(0.05).logits(LOG, targets)
    assert (1 / (1 + np.exp(-logits))).mean() < 3 * illicit.mean()


def test_the_sample_keeps_every_illicit_target() -> None:
    illicit = np.arange(100_000) % 100 == 0
    kept = sample(illicit, 0.2, seed=0)
    assert kept[illicit].all()
    assert kept[~illicit].mean() == pytest.approx(0.2, abs=0.01)
    assert sample(illicit, 1.0, seed=0).all()


@pytest.mark.parametrize(
    "wrong",
    [
        {"windows": ()},
        {"windows": (0, 1440)},
        {"trees": {"licit_fraction": 0}},
        {"trees": {"sampling": 1.5}},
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
