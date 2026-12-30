"""A result says what its saved scores are worth, and nothing else moves it."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from graphsentinel.contracts.detectors import FitReport
from graphsentinel.contracts.labels import NEVER, Labels
from graphsentinel.evaluation import ExperimentError
from graphsentinel.evaluation.calibration import CALIBRATORS
from graphsentinel.evaluation.judge import Judge
from graphsentinel.evaluation.metrics import ranking
from graphsentinel.evaluation.plan import Plan, Planner
from graphsentinel.evaluation.results import ExperimentResult, VariantResult, write
from graphsentinel.evaluation.training import Library, obtain
from graphsentinel.provenance import CodeVersion
from graphsentinel.runs import Run, RunError
from graphsentinel.settings import data_root
from tests.unit.evaluation import reference
from tests.unit.evaluation.folders import SMALL, experiment


def judged(path: Path, library: Library | None = None) -> tuple[Plan, ExperimentResult]:
    library = library or Library(data_root())
    plan = Planner(library).plan(path)
    for request in plan.requests():
        obtain(request, library)
    return plan, Judge(library).judge(plan)


@pytest.fixture
def library(root: Path) -> Library:
    assert root
    return Library(data_root())


def window(result: ExperimentResult, variant: str, start: int) -> VariantResult:
    (found,) = (one for one in result.variants if (one.variant, one.period.score_start) == (variant, start))
    return found


def test_each_seed_and_their_mean_get_what_scikit_learn_says(root: Path, library: Library) -> None:
    _, result = judged(experiment(root), library)
    labels = library.load("synthetic_transactions").world.labels
    for one in result.variants:
        runs = [Run.open(data_root() / "runs" / name) for name in one.runs]
        said = [run.scores() for run in runs]
        targets = said[0][0]
        known, illicit = labels.known()[targets], labels.select(targets)[1]
        mean = np.mean([logits for _, logits in said], axis=0)
        found = [card.metrics["average_precision"] for card in (*one.by_seed, one.ensemble)]
        expected = [
            reference.average_precision(illicit, logits[known]) for logits in (*(x for _, x in said), mean)
        ]
        assert found == pytest.approx(expected)
        assert one.ensemble.metrics["targets"] == len(targets) == 300


def test_it_is_calibrated_with_the_window_before_and_classes_known_in_time(
    root: Path, library: Library
) -> None:
    _, result = judged(experiment(root), library)
    first, second = window(result, "alone", 5), window(result, "alone", 7)
    assert first.ensemble.calibration is None
    assert "brier" not in first.ensemble.metrics
    said = [Run.open(data_root() / "runs" / name).scores() for name in first.runs]
    labels = library.load("synthetic_transactions").world.labels
    targets, logits = said[0][0], np.mean([one for _, one in said], axis=0)
    # The classes of step 6 are known one step later: when step 7 begins, not before it.
    in_time = labels.known(before=6)[targets]
    line = CALIBRATORS["platt"](logits[in_time], labels.select(targets, before=6)[1]).line
    found = second.ensemble.calibration
    assert found is not None
    assert (found.slope, found.intercept) == pytest.approx(line)
    assert (found.start, found.end) == (5, 6)
    assert [card.calibration for card in second.by_seed] == [found, found]  # the same one for every seed


def test_what_is_stored_behind_an_unknown_class_changes_no_number(root: Path, library: Library) -> None:
    path = experiment(root)
    _, result = judged(path, library)
    loaded = library.load("synthetic_transactions")
    labels, everything = loaded.world.labels, np.arange(len(loaded.world))
    known, illicit = labels.known(), np.ones(len(everything), dtype=np.bool_)
    illicit[known] = labels.select(everything)[1]
    world = loaded.world.with_labels(Labels(illicit, np.where(known, loaded.world.time, NEVER)))
    lying = Library(data_root(), {("synthetic_transactions", False): replace(loaded, world=world)})
    assert judged(path, lying)[1] == result


def test_the_groups_of_a_split_add_up_and_share_the_queue(root: Path, library: Library) -> None:
    _, result = judged(experiment(root), library)
    for one in result.variants:
        whole = one.ensemble.metrics
        for groups in one.ensemble.strata.values():
            for count in ("targets", "labelled", "illicit", "alerts"):
                assert sum(found[count] for found in groups.values()) == whole[count]
        assert list(one.ensemble.strata["stretch"]) == ["1", "2"]


def test_a_comparison_repeats_what_the_windows_say(root: Path, library: Library) -> None:
    _, result = judged(experiment(root), library)
    (found,) = result.comparisons
    sides = [
        [
            card.metrics["average_precision"]
            for start in (5, 7)
            for card in window(result, name, start).by_seed
        ]
        for name in ("neighbours", "alone")
    ]
    assert found.difference == pytest.approx(np.mean(sides[0]) - np.mean(sides[1]))
    assert found.pairs_won == (sum(a > b for a, b in zip(*sides, strict=True)), 4)
    (ours, theirs) = result.estimates
    assert (ours.value, theirs.value) == pytest.approx((np.mean(sides[0]), np.mean(sides[1])))
    assert ours.interval[0] < ours.value < ours.interval[1]


def test_a_number_may_be_the_other_side_of_a_question(root: Path, library: Library) -> None:
    text = SMALL.replace('against = "alone"', "against = 0.5")
    _, result = judged(experiment(root, text=text), library)
    (found,), ours = result.comparisons, result.estimates[0]
    assert found.difference == pytest.approx(ours.value - 0.5)
    assert found.interval == pytest.approx([end - 0.5 for end in ours.interval])


def test_a_single_seed_has_no_interval(root: Path, library: Library) -> None:
    text = SMALL.split("[[comparison]]")[0].replace("seeds = [0, 1]", "seeds = [0]")
    _, result = judged(experiment(root, text=text), library)
    assert len(result.variants) == 4
    assert result.estimates == ()


def test_what_nobody_has_done_is_not_judged(root: Path, library: Library) -> None:
    with pytest.raises(RunError, match="nobody has done the run"):
        Judge(library).judge(Planner(library).plan(experiment(root)))


def test_the_seeds_of_a_variant_have_to_score_the_same_targets(root: Path, library: Library) -> None:
    plan = Planner(library).plan(experiment(root))
    done, other = (turns[0] for turns in plan.windows[0].requests.values())
    run = obtain(done, library)
    targets, logits = run.scores()
    report = FitReport(epochs=1, losses=(), parameters=1, seconds=0)
    Run.save(other, run.record.provenance, report, run.detector(), (targets[1:], logits[1:]))
    with pytest.raises(ExperimentError, match="seeds of neighbours did not score the same targets"):
        judged(plan.place.path, library)


EVENTS = """
dataset = "synthetic_events"
seeds = [0, 1]
label_delay = 1440
strata = ["payment_format", "new_account", "degree", "attempt"]

[[variant]]
name = "arrival"
detector = "event_boosting"
params = { trees = { trees = 10, depth = 3, threads = 1 } }

[[variant]]
name = "close"
detector = "event_boosting"
timing = { moment = "close", delay = 720 }
params = { trees = { trees = 10, depth = 3, threads = 1 } }

[[comparison]]
name = "wait"
question = "Is it worth waiting for twelve hours?"
variant = "close"
against = "arrival"
"""


def test_two_moments_are_compared_over_the_targets_that_both_scored(root: Path, library: Library) -> None:
    plan, result = judged(experiment(root, text=EVENTS), library)
    (found,) = result.comparisons
    labels = library.load("synthetic_events").world.labels
    differences: list[float] = []
    for ours, theirs in zip(plan.questions[0].ours, plan.questions[0].theirs, strict=True):
        for seed in (0, 1):
            (few, late), (many, soon) = (
                Run.open(data_root() / "runs" / one.requests[seed][0].sha256).scores()
                for one in (ours, theirs)
            )
            assert len(few) < len(many)
            kept = np.isin(many, few)
            known, illicit = labels.known()[few], labels.select(few)[1]
            late, soon = late[known], soon[kept][known]
            differences.append(
                reference.average_precision(illicit, late) - reference.average_precision(illicit, soon)
            )
    assert found.difference == pytest.approx(np.mean(differences))


def test_whoever_only_looks_at_the_seeds_that_both_have_compares_the_same(
    root: Path, library: Library
) -> None:
    text = SMALL.replace('name = "alone"', 'name = "alone"\nseeds = [1, 2, 0]')
    (found,) = judged(experiment(root, text=text), library)[1].comparisons
    (expected,) = judged(experiment(root, "area/same"), library)[1].comparisons
    assert found == expected


def test_without_a_calibrator_the_threshold_is_one_half(root: Path, library: Library) -> None:
    text = SMALL.replace("seeds", 'calibration = "none"\nseeds', 1)
    _, result = judged(experiment(root, text=text), library)
    one = window(result, "alone", 5)
    targets, logits = Run.open(data_root() / "runs" / one.runs[0]).scores()
    known = library.load("synthetic_transactions").world.labels.known()[targets]
    assert one.by_seed[0].metrics["alerts"] == (logits[known] >= 0).sum()
    assert one.ensemble.calibration is None
    assert "brier" in one.ensemble.metrics


def test_a_share_that_no_longer_seems_the_one_that_was_learnt_is_told(root: Path, library: Library) -> None:
    _, result = judged(experiment(root), library)
    for name in ("neighbours", "alone"):
        before, now = (window(result, name, start).ensemble for start in (5, 7))
        assert "expected_share_illicit" not in before.metrics
        # The calibrator learnt from step 5: the classes of step 6 were not known in time.
        learnt, seems = before.strata["stretch"]["1"]["share_illicit"], now.metrics["expected_share_illicit"]
        told = [note for note in result.notes if note.startswith(f"{name}, steps 7 to 8:")]
        assert len(told) == (not learnt / 2 <= seems <= learnt * 2)
        assert all(f"{seems:.1%}" in note and f"{learnt:.1%}" in note for note in told)


@pytest.mark.parametrize("dirty", [False, True])
def test_code_that_is_in_no_commit_is_told(
    dirty: bool, root: Path, library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    def version() -> CodeVersion:
        return CodeVersion("a" * 40, dirty=dirty)

    monkeypatch.setattr("graphsentinel.provenance.code_version", version)
    _, result = judged(experiment(root), library)
    assert any("in no commit" in note for note in result.notes) is dirty


def test_trainings_with_different_libraries_are_told(
    root: Path, library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = experiment(root)
    assert not any("versions" in note for note in judged(path, library)[1].notes)

    def packages() -> dict[str, str]:
        return {"python": "3.12.0", "numpy": "0.1"}

    monkeypatch.setattr("graphsentinel.provenance.packages", packages)
    experiment(root, text=SMALL.replace("hops = 0", "hops = 2"))
    (told,) = (note for note in judged(path, library)[1].notes if "versions" in note)
    assert told == "these trainings were done with different versions of numpy, python"


def test_a_result_is_written_with_one_line_for_each_thing(root: Path, library: Library) -> None:
    _, result = judged(experiment(root), library)
    path = root / "results" / "area" / "small.json"
    write(result, path)
    text = path.read_text(encoding="utf-8")
    assert len(text.splitlines()) < 40
    again = ExperimentResult.model_validate_json(text)
    assert again.runs[0].params == result.runs[0].params
    assert again.variants[1].ensemble.calibration == result.variants[1].ensemble.calibration
    ours, theirs = (one.variants[1].ensemble.metrics for one in (again, result))
    assert ours == pytest.approx(theirs, rel=1e-5)
    assert [one.name for one in path.parent.iterdir()] == ["small.json"]


def test_the_order_of_equal_scores_is_the_canonical_one() -> None:
    assert ranking(np.array([0.5, 0.9, 0.5, 0.9])).tolist() == [1, 3, 0, 2]
