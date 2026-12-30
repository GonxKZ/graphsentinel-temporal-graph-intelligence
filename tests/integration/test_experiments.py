"""Experiments as a person runs them: from a file, with the command, and stopping them half way."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from graphsentinel.evaluation.experiment import ExperimentFile
from graphsentinel.evaluation.plan import Place, checked
from graphsentinel.evaluation.results import ExperimentResult
from tests.support.repository import ROOT, held

TREES = "trees = { trees = 10, depth = 3, threads = 1 }"
VARIANT = """
[[variant]]
name = "{name}"
detector = "transaction_boosting"
timing = {{ moment = "close" }}
params = {{ hops = {hops}, {trees} }}
"""


def write(root: Path, name: str, *variants: str, seeds: int, more: str = "") -> Path:
    path = root / "experiments" / "area" / f"{name}.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    head = f'dataset = "synthetic_transactions"\nseeds = {list(range(seeds))}\nlabel_delay = 1\n'
    path.write_text(head + "".join(variants) + more, encoding="utf-8")
    return path


def variant(name: str, hops: int, control: str = "") -> str:
    text = VARIANT.format(name=name, hops=hops, trees=TREES)
    return f'{text}control = "{control}"\n' if control else text


def order(root: Path, *files: Path) -> tuple[list[str], dict[str, str]]:
    program = Path(sys.executable).with_name("graphsentinel")
    return [str(program), "experiments", "run", *map(str, files)], {
        **os.environ,
        "GRAPHSENTINEL_DATA": str(root / "data"),
    }


def run(root: Path, *files: Path) -> str:
    command, environment = order(root, *files)
    done = subprocess.run(command, env=environment, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    return done.stdout


def runs(root: Path) -> dict[str, float]:
    """Return when each training was finished."""
    folders = (root / "data" / "runs").glob("[0-9a-f]*")
    return {one.name: (one / "record.json").stat().st_mtime for one in folders}


def result(root: Path, name: str) -> ExperimentResult:
    return ExperimentResult.model_validate_json((root / "results" / "area" / f"{name}.json").read_bytes())


def without_the_clock(found: ExperimentResult) -> dict[str, Any]:
    """Leave out what changes each time: when it was done and how long it took."""
    told = found.model_dump(mode="json")
    for one in told["runs"]:
        del one["provenance"]
    return told


def test_a_runner_that_is_killed_goes_on_where_it_was(tmp_path: Path) -> None:
    whole, cut = tmp_path / "whole", tmp_path / "cut"
    variants = variant("neighbours", 1), variant("alone", 0)
    question = '[[comparison]]\nname = "a"\nquestion = "?"\nvariant = "neighbours"\nagainst = "alone"\n'
    run(whole, write(whole, "small", *variants, seeds=4, more=question))
    file = write(cut, "small", *variants, seeds=4, more=question)
    command, environment = order(cut, file)
    with subprocess.Popen(command, env=environment, stdout=subprocess.DEVNULL) as process:
        while len(runs(cut)) < 3:
            assert process.poll() is None, "it ended before anybody could stop it"
            time.sleep(0.005)
        process.send_signal(signal.SIGKILL)
    before = runs(cut)
    assert 3 <= len(before) < 16
    assert not (cut / "results").exists()
    told = run(cut, file)
    assert told.count("already done") == len(before)
    after = runs(cut)
    assert len(after) == 16
    assert {name: after[name] for name in before} == before
    assert without_the_clock(result(cut, "small")) == without_the_clock(result(whole, "small"))


def test_two_experiments_that_ask_the_same_train_it_once(tmp_path: Path) -> None:
    first = write(tmp_path, "first", variant("neighbours", 1), variant("alone", 0), seeds=2)
    second = write(tmp_path, "second", variant("again", 1), variant("farther", 2), seeds=2)
    told = run(tmp_path, first, second)
    assert told.count("already done") == 4
    assert len(runs(tmp_path)) == 12  # three variants, two windows and two seeds
    ours, theirs = result(tmp_path, "first").variants[0], result(tmp_path, "second").variants[0]
    assert ours.model_copy(update={"variant": "again"}) == theirs


def test_with_shuffled_classes_it_is_worth_what_chance_is(tmp_path: Path) -> None:
    names = "honest", "shuffled"
    question = "".join(
        f'[[comparison]]\nname = "{name}"\nquestion = "?"\nvariant = "{name}"\nagainst = 0.1\n'
        'metric = "normalized_average_precision"\n'
        for name in names
    )
    file = write(
        tmp_path,
        "leak",
        variant("honest", 1),
        variant("shuffled", 1, "shuffled_labels"),
        seeds=12,
        more=question,
    )
    run(tmp_path, file)
    found = result(tmp_path, "leak")
    # Zero is what a list in any order gets: its average precision is the share of illicit targets.
    honest, shuffled = (one for one in found.estimates if one.metric == "normalized_average_precision")
    assert honest.interval[0] > 0
    assert shuffled.interval[0] < 0 < shuffled.interval[1]
    assert shuffled.value < honest.value / 3


def test_a_mistake_in_the_file_is_told_without_a_traceback(tmp_path: Path) -> None:
    file = write(tmp_path, "wrong", variant("alone", 7), seeds=2)
    command, environment = order(tmp_path, file)
    done = subprocess.run(command, env=environment, capture_output=True, text=True, check=False)
    assert done.returncode == 1
    assert "area/wrong: alone: params.hops" in done.stderr
    assert "Traceback" not in done.stderr
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("path", sorted(held("experiments/*/*.toml")))
def test_every_experiment_of_the_repository_asks_for_something_possible(path: str) -> None:
    assert isinstance(checked(Place.of(ROOT / path)), ExperimentFile)


@pytest.mark.parametrize("path", sorted(held("results/smoke/*.json")))
def test_the_small_experiments_were_run_with_code_that_is_in_a_commit(path: str) -> None:
    found = json.loads((ROOT / path).read_text(encoding="utf-8"))
    assert found["runs"]
    assert not any(one["provenance"]["dirty"] for one in found["runs"])
