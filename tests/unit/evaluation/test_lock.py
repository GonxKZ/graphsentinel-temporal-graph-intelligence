"""The test period is opened once, for a file that was locked and committed before."""

import json
import subprocess
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

import pytest

from graphsentinel.cli import main
from graphsentinel.evaluation.lock import LockError, allowed, lock
from graphsentinel.evaluation.plan import Place
from graphsentinel.evaluation.results import write
from graphsentinel.evaluation.runner import Runner
from tests.unit.evaluation.folders import SMALL, experiment, trainings

FINAL = SMALL.replace("seeds", 'partition = "test"\nseeds', 1)


def git(folder: Path, *order: str) -> str:
    return subprocess.run(["git", *order], cwd=folder, capture_output=True, text=True, check=True).stdout


def commit(folder: Path, message: str = "test: something") -> str:
    git(folder, "add", "--all", "experiments")
    git(folder, "commit", "--quiet", "--message", message)
    return git(folder, "rev-parse", "HEAD").strip()


@pytest.fixture
def repository(root: Path) -> Path:
    """A repository with a final experiment that is committed and not locked."""
    for order in (
        ["init", "--quiet"],
        ["config", "user.name", "Somebody"],
        ["config", "user.email", "somebody@example.org"],
        ["config", "commit.gpgsign", "false"],
        ["config", "core.hooksPath", "/dev/null"],
    ):
        git(root, *order)
    experiment(root, "final/small", FINAL)
    commit(root)
    return root


def run(root: Path) -> Path:
    return Runner().run(root / "experiments" / "final" / "small.toml", lambda _: None)[1]


def test_the_lock_names_the_file_its_hash_and_the_commit_that_held_it(repository: Path) -> None:
    held = git(repository, "rev-parse", "HEAD").strip()
    (entry,) = lock(repository)
    digest = sha256((repository / "experiments" / "final" / "small.toml").read_bytes()).hexdigest()
    assert (entry.file, entry.sha256, entry.commit) == ("experiments/final/small.toml", digest, held)
    saved = json.loads((repository / "experiments" / "lock.json").read_text(encoding="utf-8"))
    assert [one["sha256"] for one in saved["entries"]] == [digest]


def test_what_is_locked_stays_and_adding_more_needs_a_reason(repository: Path) -> None:
    (first,) = lock(repository)
    with pytest.raises(LockError, match="nothing new"):
        lock(repository)
    experiment(repository, "final/again", FINAL.replace("hops = 1", "hops = 2"))
    commit(repository)
    with pytest.raises(LockError, match="--reason"):
        lock(repository)
    (second,) = lock(repository, "the first one had one hop too few")
    saved = json.loads((repository / "experiments" / "lock.json").read_text(encoding="utf-8"))
    assert [one["sha256"] for one in saved["entries"]] == [first.sha256, second.sha256]
    assert second.reason == "the first one had one hop too few"


def test_a_file_that_is_in_no_commit_is_not_locked(repository: Path) -> None:
    experiment(repository, "final/small", f"{FINAL}\n")
    with pytest.raises(LockError, match="commit it"):
        lock(repository)


def open_without_a_lock(root: Path) -> None:
    assert not (root / "experiments" / "lock.json").exists()


def open_after_changing_it(root: Path) -> None:
    lock(root)
    experiment(root, "final/small", f"{FINAL}\n")
    commit(root)


def open_with_unsaved_changes(root: Path) -> None:
    lock(root)
    commit(root)
    experiment(root, "final/small", f"{FINAL}\n")


def open_with_the_lock_out_of_git(root: Path) -> None:
    lock(root)


def open_twice(root: Path) -> None:
    lock(root)
    commit(root)
    run(root)


def open_when_the_same_file_was_answered_with_another_name(root: Path) -> None:
    open_twice(root)
    (root / "results" / "final" / "small.json").rename(root / "results" / "final" / "other.json")


def ask_about_another(root: Path) -> None:
    """Lock an experiment that compares itself with another one, and that other one too."""
    experiment(root, "final/small", FINAL.replace('against = "alone"', 'against = "other/alone"'))
    experiment(root, "final/other", FINAL)
    commit(root)
    lock(root)
    commit(root)


def open_after_changing_the_one_that_it_asks_about(root: Path) -> None:
    ask_about_another(root)
    experiment(root, "final/other", FINAL.replace("hops = 0", "hops = 2"))
    commit(root)


@pytest.mark.parametrize(
    ("prepare", "message"),
    [
        (open_without_a_lock, "nothing is locked: commit experiments/final/small.toml"),
        (open_after_changing_it, "is not in experiments/lock.json as it is now"),
        (open_with_unsaved_changes, "in no commit: experiments/final/small.toml"),
        (open_with_the_lock_out_of_git, "in no commit: experiments/lock.json"),
        (open_twice, "already opened"),
        (open_when_the_same_file_was_answered_with_another_name, "already opened"),
        (open_after_changing_the_one_that_it_asks_about, "final/other.toml is not in experiments/lock.json"),
    ],
)
def test_the_test_stays_closed(prepare: Callable[[Path], None], message: str, repository: Path) -> None:
    prepare(repository)
    before = trainings()
    with pytest.raises(LockError, match=message):
        run(repository)
    assert trainings() == before  # nobody trained or scored anything


def test_it_is_opened_for_a_locked_file_and_the_result_says_which_commit_locked_it(repository: Path) -> None:
    lock(repository)
    held = commit(repository)
    written = run(repository)
    assert json.loads(written.read_text(encoding="utf-8"))["locked_by"] == held


def test_the_answer_of_the_test_goes_where_everybody_sees_it(repository: Path, tmp_path: Path) -> None:
    lock(repository)
    commit(repository)
    with pytest.raises(ValueError, match="everybody"):
        Runner(tmp_path / "elsewhere").run(
            repository / "experiments" / "final" / "small.toml", lambda _: None
        )


def test_the_answers_to_other_questions_do_not_close_it(repository: Path) -> None:
    experiment(repository, "area/small")
    result, _ = Runner().run(repository / "experiments" / "area" / "small.toml", lambda _: None)
    write(result, repository / "results" / "area" / "small.json")
    (repository / "results" / "area" / "shape.json").write_text("{}", encoding="utf-8")  # a table, or so
    lock(repository)
    held = commit(repository)
    place = Place.of(repository / "experiments" / "final" / "small.toml")
    assert allowed(place, (), repository / "results") == held


def test_the_one_that_it_asks_about_may_have_its_answer_already(repository: Path) -> None:
    ask_about_another(repository)
    Runner().run(repository / "experiments" / "final" / "other.toml", lambda _: None)
    before = trainings()
    assert run(repository).is_file()
    assert trainings() == before  # both ask for the same variants


def test_without_a_repository_nothing_is_opened(root: Path) -> None:
    experiment(root, "final/small", FINAL)
    (root / "experiments" / "lock.json").write_text("{}", encoding="utf-8")
    with pytest.raises(LockError, match="Git cannot tell"):
        run(root)


def test_without_git_nothing_is_opened(repository: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock(repository)
    commit(repository)
    monkeypatch.setenv("PATH", str(repository))
    with pytest.raises(LockError, match="without Git"):
        run(repository)


def test_a_lock_that_is_broken_is_not_taken_for_an_empty_one(repository: Path) -> None:
    (repository / "experiments" / "lock.json").write_text('{"entry": []}', encoding="utf-8")
    with pytest.raises(LockError, match="is not a lock"):
        lock(repository)


def test_the_commands_lock_an_experiment_and_open_the_test_once(
    repository: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(repository)
    assert main(["experiments", "lock"]) == 0
    assert "  experiments/final/small.toml\n" in capsys.readouterr().out
    commit(repository)
    assert main(["experiments", "run", "experiments/final/small.toml"]) == 0
    told = capsys.readouterr().out
    assert "Do the neighbours help?" in told
    assert "results/final/small.json" in told
    assert main(["experiments", "run", "experiments/final/small.toml"]) == 1
    assert "the test was already opened for final/small" in capsys.readouterr().err
