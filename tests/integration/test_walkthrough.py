"""The whole path, from the data to an explained alert, as the demonstration walks it."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from graphsentinel.components import DETECTORS
from graphsentinel.contracts.arrays import Floats
from graphsentinel.contracts.detectors import TrainingWindow
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.data.sources.synthetic_events import SEED
from graphsentinel.data.synthetic import DAY, synthetic_events
from graphsentinel.explain.occlusion import explain
from graphsentinel.graph.memory import AccountIndex
from graphsentinel.provenance import CodeVersion
from graphsentinel.releases import ReleasedModel
from graphsentinel.signals.risk import account_risk, risky_groups
from graphsentinel.walkthrough import PERIOD, Lesson, fit_platt, learn, release, score
from tests.support.ranking import average_precision
from tests.support.releases import trained_members

LOG = synthetic_events(SEED).log
SCORED = LOG.between(PERIOD.score_start, PERIOD.score_end)


@pytest.fixture(scope="module")
def lesson() -> Lesson:
    return learn(LOG)


@pytest.fixture(scope="module")
def model(lesson: Lesson, tmp_path_factory: pytest.TempPathFactory) -> ReleasedModel:
    folder = tmp_path_factory.mktemp("releases") / "synthetic"
    release(folder, lesson, LOG)
    return ReleasedModel.open(folder)


def precision_and_prevalence(logits: Floats) -> tuple[float, float]:
    known = LOG.labels.known()[SCORED]
    _, illicit = LOG.labels.select(SCORED)
    return average_precision(illicit, logits[known]), float(illicit.mean())


def test_it_finds_laundering_on_arrival_and_not_by_looking_at_the_trap(lesson: Lesson) -> None:
    precision, prevalence = precision_and_prevalence(lesson.logits(LOG, SCORED))
    assert 3 * prevalence < precision < 0.7


def test_the_trap_catches_whoever_looks_one_hour_ahead() -> None:
    spec, hour = DETECTORS.load("event_boosting"), 60
    cheat = spec.build(spec.quick, Timing(moment=Moment.CLOSE, delay=hour))
    window = TrainingWindow(PERIOD.train_start, PERIOD.train_end - hour, PERIOD.train_end)
    cheat.fit(LOG.before(PERIOD.train_end), window, seed=0)
    precision, _ = precision_and_prevalence(cheat.logits(LOG, SCORED))
    assert precision > 0.9


def test_nothing_that_was_learnt_comes_from_the_days_that_are_scored(lesson: Lesson) -> None:
    hidden = LOG.labels.hide(np.isin(np.arange(len(LOG)), SCORED))
    again = learn(replace(LOG, labels=hidden))
    assert again.calibration == lesson.calibration
    assert again.prior_risk == lesson.prior_risk
    np.testing.assert_array_equal(again.logits(LOG, SCORED), lesson.logits(LOG, SCORED))


def test_it_is_calibrated_with_a_day_that_its_model_had_not_seen(lesson: Lesson) -> None:
    day, end = PERIOD.train_end - DAY, PERIOD.train_end
    targets, illicit = LOG.labels.select(LOG.between(day, end))
    logits = [member.logits(LOG, targets) for member in trained_members(LOG, 3, end=day)]
    slope, intercept = fit_platt(np.mean(logits, axis=0), illicit)
    found = lesson.calibration
    assert (found.slope, found.intercept) == pytest.approx((slope, intercept))
    assert (found.start, found.end) == (day, end)


def test_the_release_answers_what_was_scored_in_bulk(lesson: Lesson, model: ReleasedModel) -> None:
    scored, index = score(lesson, LOG), AccountIndex.build(LOG)
    np.testing.assert_array_equal(scored.event, SCORED)
    for place in np.argsort(-scored.probability)[:20].tolist():
        event = int(scored.event[place])
        answer = model.assess(LOG.operation(event), index.view(int(LOG.time[event])))
        assert answer.probability == pytest.approx(scored.probability[place], abs=1e-4)
        assert answer.interval[0] <= answer.probability <= answer.interval[1]


def test_the_strongest_alert_is_explained_and_leaves_a_trace(lesson: Lesson, model: ReleasedModel) -> None:
    scored = score(lesson, LOG)
    event = int(scored.event[scored.probability.argmax()])
    operation, view = LOG.operation(event), AccountIndex.build(LOG).view(int(LOG.time[event]))
    answer, found = model.assess(operation, view), explain(model, operation, view)
    assert found.probability == answer.probability >= model.manifest.policy.threshold
    parts = sum(column.logit for column in found.columns)
    assert parts == pytest.approx(np.mean(answer.logits), abs=1e-4)
    settings = model.manifest.signals
    for account in (operation.payer, operation.payee):
        before, after = (account_risk(scored, account, operation.minute + wait, settings) for wait in (0, 1))
        assert after.risk > before.risk
        assert after.interval[0] <= after.risk <= after.interval[1]
    groups = risky_groups(scored, settings.group_threshold)
    assert sum(event in group.events for group in groups) == 1


def test_reviewing_pays_when_a_miss_costs_more_than_the_useless_reviews(model: ReleasedModel) -> None:
    assert model.manifest.policy.threshold == pytest.approx(1 / 11)  # a miss costs ten of them


@pytest.mark.parametrize("dirty", [False, True])
def test_the_release_names_its_commit_only_if_it_holds_the_code(
    dirty: bool, lesson: Lesson, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("graphsentinel.walkthrough.code_version", lambda: CodeVersion("a" * 40, dirty))
    manifest = release(tmp_path / "synthetic", lesson, LOG)
    assert manifest.commit == (None if dirty else "a" * 40)
    assert manifest.trained_on.until.isoformat() == "2023-11-20"  # the last day that it learnt from


def test_the_calibrator_undoes_a_known_distortion() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(-2, 2, 200_000)
    illicit = rng.random(len(logits)) < 1 / (1 + np.exp(-(0.5 * logits - 1)))
    assert fit_platt(logits, illicit) == pytest.approx((0.5, -1), abs=0.03)


def test_a_few_well_separated_cases_never_promise_a_certainty() -> None:
    slope, intercept = fit_platt(np.array([-1.0, -1.0, -1.0, 1.0]), np.array([False, False, False, True]))
    found = 1 / (1 + np.exp(-(slope * np.array([-1, 1]) + intercept)))
    # Platt's smoothing: as if each group had one more case of each class.
    np.testing.assert_allclose(found, [1 / 5, 2 / 3], rtol=1e-4)
