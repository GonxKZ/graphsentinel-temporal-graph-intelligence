"""Runs an experiment in two steps: it trains and scores what is missing, and then judges what is saved.

Whatever stops the first step loses only the training that it was doing. Changing a metric repeats only the
second one.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from graphsentinel.evaluation import ExperimentError
from graphsentinel.evaluation.judge import Judge
from graphsentinel.evaluation.lock import allowed
from graphsentinel.evaluation.plan import Planner
from graphsentinel.evaluation.results import RESULTS, ExperimentResult, write
from graphsentinel.evaluation.training import Library, obtain
from graphsentinel.runs import Run
from graphsentinel.settings import data_root


@dataclass(frozen=True, slots=True)
class Step:
    """One training of an experiment, as soon as it is there."""

    number: int
    total: int
    variant: str  # the first one that needs it
    run: Run
    repeated: bool  # somebody had already done it


class Runner:
    """Runs experiments one after another. They share the data in memory and the trainings on disk."""

    def __init__(self, results: Path | None = None) -> None:
        self._library = Library(data_root())
        self._planner, self._judge = Planner(self._library), Judge(self._library)
        self._results = results  # by default, the folder next to the one of the experiments

    def run(self, path: Path, tell: Callable[[Step], None]) -> tuple[ExperimentResult, Path]:
        """Return the result and the file where it is."""
        plan = self._planner.plan(path)
        results, locked_by = self._results or plan.place.root / RESULTS, None
        if plan.file.partition == "test":
            if self._results is not None:
                raise ExperimentError("the test is opened once, so its result goes where everybody sees it")
            locked_by = allowed(plan.place, plan.others, results)
        trainings = plan.trainings()
        for number, (variant, request) in enumerate(trainings, 1):
            repeated = Run.find(request) is not None
            tell(Step(number, len(trainings), variant, obtain(request, self._library), repeated))
        result, target = self._judge.judge(plan, locked_by), results / f"{plan.place}.json"
        write(result, target)
        return result, target
