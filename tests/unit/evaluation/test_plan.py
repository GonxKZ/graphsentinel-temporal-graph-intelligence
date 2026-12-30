"""What an experiment file asks for, and what is refused before anything is trained."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from graphsentinel.components import DATASETS, DETECTORS
from graphsentinel.contracts.datasets import AnyDatasetSpec
from graphsentinel.contracts.detectors import Detector
from graphsentinel.contracts.timing import Moment, Period, Timing
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.errors import UserError
from graphsentinel.evaluation.plan import Plan, Planned, Planner
from graphsentinel.evaluation.training import Library
from graphsentinel.settings import data_root
from tests.unit.evaluation.folders import SMALL, experiment


def planned(path: Path) -> Plan:
    return Planner(Library(data_root())).plan(path)


@pytest.fixture
def twin(monkeypatch: pytest.MonkeyPatch) -> None:
    """Find the synthetic transactions under any name, as if there were another data set of their kind."""

    def load(_: str) -> AnyDatasetSpec:
        return DATASETS.load("synthetic_transactions")

    for module in ("plan", "training"):
        monkeypatch.setattr(f"graphsentinel.evaluation.{module}.DATASETS", SimpleNamespace(load=load))


def spans(plan: Plan) -> list[tuple[str, int, int]]:
    return [(one.variant.name, one.period.score_start, one.period.score_end) for one in plan.windows]


def requests(one: Planned) -> list[tuple[int, int, int]]:
    """Return the seed of each training, where it ends and until when it scores."""
    return [
        (seed, turn.period.train_end, turn.period.score_end)
        for seed, turns in one.requests.items()
        for turn in turns
    ]


def test_every_variant_is_trained_in_every_window_with_every_seed(root: Path) -> None:
    plan = planned(experiment(root))
    assert spans(plan) == [("neighbours", 5, 7), ("neighbours", 7, 9), ("alone", 5, 7), ("alone", 7, 9)]
    assert requests(plan.windows[1]) == [(0, 7, 9), (1, 7, 9)]
    assert len(plan.requests()) == 8
    written = plan.file.variant[0].params
    whole = DETECTORS.load("transaction_boosting").params.model_validate(written).model_dump(mode="json")
    assert plan.requests()[0].params == whole
    assert whole != written  # the defaults are there too


def test_a_window_learns_its_calibrator_from_the_one_before(root: Path) -> None:
    first, second, *_ = planned(experiment(root)).windows
    assert first.earlier is None
    assert second.earlier is not None
    assert second.earlier.requests == first.requests


@pytest.mark.usefixtures("twin")
def test_a_model_goes_to_another_data_set_with_the_calibrator_of_its_own(root: Path) -> None:
    text = SMALL.replace('name = "alone"', 'name = "alone"\nscore_on = "twin"')
    last = planned(experiment(root, text=text.replace('against = "alone"', "against = 0.5"))).windows[-1]
    assert last.earlier is not None
    assert (last.variant.name, last.dataset) == ("alone", "twin")
    assert last.earlier.dataset == "synthetic_transactions"
    scored_on = {turn.scored_on for turns in last.earlier.requests.values() for turn in turns}
    assert scored_on == {"synthetic_transactions"}


def test_the_test_is_calibrated_with_the_last_window_of_the_validation(root: Path) -> None:
    plan = planned(experiment(root, text=SMALL.replace("seeds", 'partition = "test"\nseeds', 1)))
    assert spans(plan) == [("neighbours", 9, 13), ("alone", 9, 13)]
    earlier = plan.windows[0].earlier
    assert earlier is not None
    assert (earlier.period.score_start, earlier.period.score_end) == (7, 9)
    assert {one.partition for one in plan.requests()} == {"validation", "test"}


def test_without_a_calibrator_no_earlier_window_is_trained(root: Path) -> None:
    text = SMALL.replace("seeds", 'calibration = "none"\nseeds', 1)
    only_last = text.replace('name = "neighbours"', 'name = "neighbours"\nperiods = [1]').replace(
        'name = "alone"', 'name = "alone"\nperiods = [1]'
    )
    assert len(planned(experiment(root, text=only_last)).requests()) == 4


def test_two_files_that_ask_the_same_share_their_trainings(root: Path) -> None:
    first = planned(experiment(root))
    second = planned(experiment(root, "area/again", SMALL.replace("seeds", 'calibration = "none"\nseeds', 1)))
    assert {one.sha256 for one in first.requests()} == {one.sha256 for one in second.requests()}


def test_learning_again_before_each_step_uses_all_that_came_before(root: Path) -> None:
    text = SMALL.replace('name = "alone"', 'name = "alone"\nrefit = "every_step"')
    plan = planned(experiment(root, text=text))
    assert requests(plan.windows[2]) == [(0, 5, 6), (0, 6, 7), (1, 5, 6), (1, 6, 7)]
    assert {turn.period.train_start for turns in plan.windows[2].requests.values() for turn in turns} == {1}


def test_a_day_is_the_step_of_the_operations(root: Path) -> None:
    text = """
dataset = "synthetic_events"
partition = "test"
seeds = [0]
label_delay = 1440
calibration = "none"

[[variant]]
name = "again"
detector = "event_boosting"
refit = "every_step"
"""
    (window,) = planned(experiment(root, text=text)).windows
    lengths = [turn.period.score_end - turn.period.score_start for turn in window.requests[0]]
    assert lengths == [1440, 1440, 1440]


def test_a_question_may_be_about_the_variant_of_another_file(root: Path) -> None:
    experiment(root)
    text = SMALL.replace('name = "alone"', 'name = "other"').replace("hops = 0", "hops = 2")
    plan = planned(
        experiment(root, "area/more", text.replace('against = "alone"', 'against = "small/alone"'))
    )
    (question,) = plan.questions
    assert [str(one) for one in plan.others] == ["area/small"]
    assert {one.variant.name for one in question.theirs} == {"alone"}
    assert len(plan.requests()) == 12  # those of `alone` are part of what it needs


def test_a_metric_that_needs_probabilities_is_compared_where_there_are_some(root: Path) -> None:
    text = SMALL.replace('against = "alone"', 'against = "alone"\nmetric = "brier"')
    (question,) = planned(experiment(root, text=text)).questions
    assert [one.period.score_start for one in question.ours] == [7]


@pytest.mark.parametrize(
    ("there", "instead", "message"),
    [
        ("label_delay = 1", "label_delay = 0\ncalibration = 'magic'", "no calibration called 'magic'"),
        ('"stretch"]', '"payment_format"]', "payment_format cannot split"),
        ('"stretch"]', '"colour"]', "no 'colour'"),
        ("hops = 0", "hops = 9", "params.hops"),
        ("hops = 0", "jumps = 0", "params.jumps"),
        ('detector = "transaction_boosting"\nparams', 'detector = "event_boosting"\nparams', "this kind"),
        ('detector = "transaction_boosting"\nparams', 'detector = "magic"\nparams', "no 'magic'"),
        ('name = "alone"', 'name = "alone"\ncontrol = "missing_history"', "does not change this kind"),
        ('name = "alone"', 'name = "alone"\nperiods = [2]', "only 2 windows"),
        ('name = "alone"', 'name = "alone"\nperiods = [0]\nseeds = [5, 6]', "two seeds in common"),
        ('name = "alone"', 'name = "alone"\nscore_on = "synthetic_events"', "another kind of data"),
        ('against = "alone"', 'against = "alone"\nmetric = "magic"', "who is better"),
        ('against = "alone"', 'against = "alone"\nmetric = "targets"', "who is better"),
        ('against = "alone"', 'against = "alone"\nmetric = "ece"\nperiods = [0]', "do not define ece"),
        ('against = "alone"', 'against = "small/nobody"', "no variant called nobody"),
        ('against = "alone"', 'against = "missing/alone"', "missing.toml"),
        ('moment = "close" }', 'moment = "close", delay = 1 }', "nothing to predict"),
        ('moment = "close" }', 'moment = "close", delay = 2 }', "nothing to predict"),
        ("seeds = [0, 1]", "seed = [0, 1]", "seeds"),
    ],
)
def test_what_cannot_be_done_is_refused_before_training(
    there: str, instead: str, message: str, root: Path
) -> None:
    assert there in SMALL
    with pytest.raises(UserError, match=message):
        planned(experiment(root, text=SMALL.replace(there, instead)))


def test_a_wait_has_to_leave_something_to_score(root: Path) -> None:
    text = """
dataset = "synthetic_events"
partition = "test"
seeds = [0]
label_delay = 5760
calibration = "none"

[[variant]]
name = "late"
detector = "event_boosting"
timing = { moment = "close", delay = 1440 }
"""
    (window,) = planned(experiment(root, text=text)).windows
    whole = window.period.score_end - window.period.score_start
    again = text.replace('name = "late"', 'name = "late"\nrefit = "every_step"')
    # Now the wait lasts as long as the window, or as the day before which it learns again.
    for one in (text.replace("delay = 1440", f"delay = {whole}"), again):
        with pytest.raises(UserError, match="late: with that wait nothing is left to score"):
            planned(experiment(root, text=one))


def test_a_detector_may_refuse_what_only_it_knows_that_it_cannot_do(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = DETECTORS.load("transaction_boosting")

    def build(params: BaseModel, timing: Timing) -> Detector[TransactionGraph]:
        if timing.snapshot > 1:
            raise UserError("a snapshot would do nothing")
        return spec.build(params, timing)

    monkeypatch.setattr("graphsentinel.detectors.transaction_boosting.SPEC", replace(spec, build=build))
    assert planned(experiment(root)).windows
    text = SMALL.replace('name = "alone"', 'name = "alone"\ntiming = { snapshot = 3 }')
    with pytest.raises(UserError, match="area/small: alone: a snapshot would do nothing"):
        planned(experiment(root, text=text))


def test_a_detector_may_not_know_how_to_wait(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = DETECTORS.load("transaction_boosting")
    hasty = replace(spec, moments=frozenset({Moment.ARRIVAL}))
    monkeypatch.setattr("graphsentinel.detectors.transaction_boosting.SPEC", hasty)
    with pytest.raises(UserError, match="neighbours: transaction_boosting does not decide at that moment"):
        planned(experiment(root))


@pytest.mark.usefixtures("twin")
def test_both_sides_of_a_question_are_about_the_same_data(root: Path) -> None:
    experiment(root, "area/last", SMALL.replace("seeds", 'partition = "test"\nseeds', 1))
    with pytest.raises(UserError, match="area/last is about other data"):
        planned(experiment(root, text=SMALL.replace('against = "alone"', 'against = "last/alone"')))
    text = SMALL.replace('name = "alone"', 'name = "alone"\nscore_on = "twin"')
    with pytest.raises(UserError, match="each side scored a different data set"):
        planned(experiment(root, text=text))


def test_two_windows_of_the_test_are_never_averaged(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = DATASETS.load("synthetic_transactions")
    halves = tuple(Period(train_start=1, train_end=9, score_start=t, score_end=t + 2) for t in (9, 11))
    twice = replace(source, test=halves)
    monkeypatch.setattr("graphsentinel.data.sources.synthetic_transactions.SOURCE", twice)
    text = SMALL.replace("seeds", 'partition = "test"\nseeds', 1)
    with pytest.raises(UserError, match="never averaged"):
        planned(experiment(root, text=text))
    chosen = text.replace('against = "alone"', 'against = "alone"\nperiods = [1]')
    (question,) = planned(experiment(root, text=chosen)).questions
    assert [one.period.score_start for one in question.ours] == [11]


def test_a_file_that_is_nowhere_an_experiment_should_be_is_refused(root: Path) -> None:
    path = root / "small.toml"
    path.write_text(SMALL, encoding="utf-8")
    with pytest.raises(UserError, match="is not in experiments/<area>/"):
        planned(path)
