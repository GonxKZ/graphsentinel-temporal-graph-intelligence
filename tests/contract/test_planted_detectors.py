"""Plants detectors, sound and faulty, and checks that the contract tests find each one and its fault."""

import os
import subprocess
import sys

import pytest

from tests.support.repository import ROOT

RUN = """
import sys
import pytest
import graphsentinel.detectors
graphsentinel.detectors.__path__.append(sys.argv[1])
sys.exit(pytest.main(sys.argv[2:]))
"""

SOUND = """
from dataclasses import replace
from pathlib import Path
import time
import numpy as np
from graphsentinel.contracts.timing import Moment
from graphsentinel.detectors import event_boosting
from graphsentinel.detectors._boosting import Trees, sample
from graphsentinel.graph.history import history_table

class Planted(event_boosting.EventBoosting):
    def fit(self, data, window, *, seed):
        with (Path(__file__).parent / "fits.txt").open("a") as file:
            file.write(f"{Path(__file__).stem} {self._timing.moment}\\n")
        return super().fit(data, window, seed=seed)

{fault}

SPEC = replace(event_boosting.SPEC, moments=frozenset({moments}), build=Planted, load=Planted.load)
"""

LEARNING = "test_only_the_seed_and_the_known_classes_decide_what_it_learns"
SEEING = "test_what_a_decision_may_not_see_does_not_move_it"
MISSING = "test_it_scores_the_same_when_the_later_data_are_missing"
SAVING = "test_a_saved_detector_scores_the_same"
SERVING = "test_one_by_one_is_the_same_as_in_bulk"

FAULTS = {
    "planted_sound": ("", set[str]()),
    "planted_clock": (
        """
    def fit(self, data, window, *, seed):  # the seed is not the one that was asked for
        return super().fit(data, window, seed=time.perf_counter_ns() % 2**31)
""",
        {LEARNING},
    ),
    "planted_curious": (
        """
    def fit(self, data, window, *, seed):  # learns from classes that nobody knows yet
        targets = data.between(window.loss_start, window.loss_end)
        rows = self._rows(data, targets)
        settings = self._params.trees
        self._trees = Trees.fit(rows, data.labels._illicit[targets], self._columns.names, settings, seed)
""",
        {LEARNING},
    ),
    "planted_ahead": (
        """
    def _rows(self, data, targets):  # looks one hour ahead
        return history_table(data, targets, self._columns, self._timing.cuts(data.time[targets]) + 60)
""",
        {SEEING, MISSING, SERVING},
    ),
    "planted_same_minute": (
        """
    def _rows(self, data, targets):  # looks at the rest of its own minute
        return history_table(data, targets, self._columns, self._timing.cuts(data.time[targets]) + 1)
""",
        {SEEING},
    ),
    "planted_forgetful": (
        """
    def save(self, folder):  # writes something else than what it learnt
        self._params = self._params.model_copy(update={"windows": (60, 120)})
        super().save(folder)
""",
        {SAVING},
    ),
    "planted_two_faced": (
        """
    def logit(self, operation, view):  # answers one thing in bulk and another one by one
        return super().logit(operation, view) + 0.01
""",
        {SERVING},
    ),
    "planted_vague": (
        """
    def contributions(self, operation, view):  # they do not add up
        return {"base": 0.0, "usd": 1.0}
""",
        {SERVING},
    ),
}


# This one breaks only if some operation of that test shares its minute with another of its accounts.
BY_CHANCE = {"planted_same_minute": {SERVING}}


@pytest.fixture(scope="module")
def planted(tmp_path_factory: pytest.TempPathFactory) -> tuple[list[str], list[str]]:
    """Run the contract tests over the planted detectors: what each test said, and who was trained."""
    folder = tmp_path_factory.mktemp("planted")
    for name, (fault, _) in FAULTS.items():
        moments = "Moment" if name == "planted_sound" else "{Moment.ARRIVAL}"
        code = SOUND.replace("{fault}", fault).replace("{moments}", moments)
        (folder / f"{name}.py").write_text(code, encoding="utf-8")
    run = subprocess.run(
        [sys.executable, "-c", RUN, folder, "tests/contract/test_detectors.py", "-k", "planted", "-rpf"],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": "src"},
        capture_output=True,
        text=True,
        check=False,
    )
    return run.stdout.splitlines(), (folder / "fits.txt").read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize("name", FAULTS)
def test_each_fault_breaks_the_rule_it_ignores(planted: tuple[list[str], list[str]], name: str) -> None:
    said = {"PASSED": set[str](), "FAILED": set[str]()}
    for line in planted[0]:
        verdict, _, test = line.partition(" ")
        if verdict in said and f"[{name}-" in test:
            said[verdict].add(test.split("::")[1].split("[")[0])
    assert said["FAILED"] - BY_CHANCE.get(name, set[str]()) == FAULTS[name][1]
    assert said["PASSED"] | said["FAILED"] == {LEARNING, SEEING, MISSING, SAVING, SERVING}


def test_each_detector_is_trained_twice_for_each_moment(planted: tuple[list[str], list[str]]) -> None:
    assert sorted(line for line in planted[1] if line.startswith("planted_sound")) == [
        "planted_sound arrival",
        "planted_sound arrival",
        "planted_sound close",
        "planted_sound close",
    ]
