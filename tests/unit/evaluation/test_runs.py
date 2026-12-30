"""A training is kept whole, and it is found again only by what decided its result."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from graphsentinel.components import DATASETS, DETECTORS
from graphsentinel.contracts.arrays import Mask
from graphsentinel.contracts.datasets import LoadOptions
from graphsentinel.contracts.detectors import FitReport
from graphsentinel.contracts.labels import NEVER, Labels
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.provenance import Clock
from graphsentinel.runs import Request, Run, RunError, code, fingerprint
from graphsentinel.settings import data_root

ASKED: dict[str, Any] = {
    "detector": "transaction_boosting",
    "params": {"hops": 1, "trees": {"depth": 3, "trees": 10}},
    "control": None,
    "dataset": "synthetic_transactions",
    "dataset_sha256": "a" * 64,
    "partition": "validation",
    "retrospective": False,
    "timing": {"moment": "close", "delay": 0, "snapshot": 1},
    "period": {"train_start": 1, "train_end": 5, "score_start": 5, "score_end": 7},
    "label_delay": 1,
    "train_last": None,
    "scored_on": "synthetic_transactions",
    "scored_on_sha256": "a" * 64,
    "seed": 0,
    "code": "b" * 64,
}
SCORES = np.arange(5), np.linspace(-1, 1, 5)


def asked(**changes: Any) -> Request:
    return Request.model_validate(ASKED | changes)


class Notebook:
    """A detector that learnt one word."""

    def __init__(self, word: str = "one") -> None:
        self.word = word

    def save(self, folder: Path) -> None:
        folder.mkdir()
        (folder / "word.txt").write_text(self.word, encoding="utf-8")


def save(request: Request, detector: Any, scores: Any = SCORES) -> Run:
    return Run.save(request, Clock.start().stop(), FitReport(3, (0.5, 0.4, 0.3), 12, 1.0), detector, scores)


@pytest.mark.usefixtures("root")
def test_a_run_is_found_again_with_its_scores() -> None:
    assert Run.find(asked()) is None
    kept = save(asked(), Notebook())
    found = Run.find(asked())
    assert found == kept
    assert found is not None
    assert (found.record.run_sha256, found.record.scored, found.record.losses) == (
        asked().sha256,
        5,
        (0.5, 0.4, 0.3),
    )
    for one, other in zip(found.scores(), SCORES, strict=True):
        np.testing.assert_array_equal(one, other)


def test_the_order_in_which_the_parameters_are_written_decides_nothing() -> None:
    assert asked(params={"trees": {"trees": 10, "depth": 3}, "hops": 1}).sha256 == asked().sha256


@pytest.mark.parametrize(
    "change",
    [
        {"params": {"hops": 2, "trees": {"depth": 3, "trees": 10}}},
        {"control": "shuffled_labels"},
        {"dataset_sha256": "c" * 64},
        {"timing": {"moment": "arrival", "delay": 0, "snapshot": 1}},
        {"label_delay": 2},
        {"train_last": 3},
        {"seed": 1},
        {"code": "d" * 64},
    ],
)
def test_whatever_decides_the_result_names_another_run(change: dict[str, Any]) -> None:
    assert asked(**change).sha256 != asked().sha256


@pytest.mark.usefixtures("root")
def test_a_training_that_cannot_be_saved_leaves_nothing_behind() -> None:
    class Broken(Notebook):
        def save(self, folder: Path) -> None:
            super().save(folder)
            raise OSError("the disk is full")

    with pytest.raises(OSError, match="full"):
        save(asked(), Broken())
    assert Run.find(asked()) is None
    assert list((data_root() / "runs").iterdir()) == []


@pytest.mark.usefixtures("root")
def test_when_two_finish_the_same_training_the_first_one_stays() -> None:
    first = save(asked(), Notebook("one"))
    second = save(asked(), Notebook("two"))
    assert second.record == first.record
    assert (first.folder / "detector" / "word.txt").read_text(encoding="utf-8") == "one"


@pytest.mark.usefixtures("root")
@pytest.mark.parametrize("name", ["record.json", "scores.parquet"])
def test_a_damaged_run_is_told_and_never_used(name: str) -> None:
    kept = save(asked(), Notebook())
    (kept.folder / name).write_bytes(b"{")
    with pytest.raises(RunError, match="Delete it"):
        Run.open(kept.folder).scores()


def test_what_is_behind_an_unknown_class_does_not_change_the_data() -> None:
    world = DATASETS.load("synthetic_transactions").load(LoadOptions(Path()))
    assert isinstance(world, TransactionGraph)
    known, illicit = world.labels.known(), np.zeros(len(world), dtype=np.bool_)
    illicit[known] = world.labels.select(np.arange(len(world)))[1]

    def with_classes(classes: Mask) -> str:
        return fingerprint(world.with_labels(Labels(classes, np.where(known, world.time, NEVER))))

    assert with_classes(illicit) == with_classes(illicit | ~known) == fingerprint(world)
    illicit[np.flatnonzero(known)[0]] ^= True
    assert with_classes(illicit) != fingerprint(world)
    assert fingerprint(replace(world, columns=world.columns + 1)) != fingerprint(world)


@pytest.fixture
def package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A package with a detector that uses one module, a family of layers and nothing else."""
    folder = tmp_path / "graphsentinel"
    for name, text in {
        "__init__.py": "",
        "detectors/__init__.py": "",
        "detectors/tree.py": "from graphsentinel import layers\nfrom ..graph import past\nX = 1\n",
        "detectors/other.py": "X = 1\n",
        "graph/__init__.py": "",
        "graph/past.py": "def look():\n    from ..units import DAY\n    return DAY\n",
        "layers/__init__.py": "",
        "layers/sage.py": "X = 1\n",
        "units.py": "DAY = 1440\n",
        "evaluation/__init__.py": "",
        "evaluation/training.py": "from graphsentinel.evaluation import report\nX = 1\n",
        "evaluation/report.py": "X = 1\n",
    }.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    monkeypatch.setattr("graphsentinel.runs._PACKAGE", folder)
    return folder


def code_of_the_tree() -> str:
    return code("graphsentinel.detectors.tree", alone="graphsentinel.evaluation.training")


@pytest.mark.parametrize(
    ("name", "matters"),
    [
        ("detectors/tree.py", True),
        ("graph/past.py", True),
        ("units.py", True),  # it is imported inside a function
        ("layers/sage.py", True),  # it is found by its name while the program runs
        ("evaluation/training.py", True),
        ("evaluation/report.py", False),  # the module that trains counts alone
        ("detectors/other.py", False),
    ],
)
def test_only_the_code_that_decides_the_result_names_the_run(name: str, matters: bool, package: Path) -> None:
    before = code_of_the_tree()
    path = package / name
    text = path.read_text(encoding="utf-8")
    path.write_text(f'"""What it is for."""\n\n# Why.\n{text}', encoding="utf-8")
    assert code_of_the_tree() == before
    path.write_text(f"{text}Y = 2\n", encoding="utf-8")
    assert (code_of_the_tree() != before) is matters


def test_every_detector_has_a_code_and_two_of_them_do_not_share_it() -> None:
    found = {
        name: code(f"{DETECTORS.package}.{name}", alone="graphsentinel.evaluation.training")
        for name in DETECTORS.names()
    }
    assert len(set(found.values())) == len(found) > 1
    with pytest.raises(LookupError):
        code(alone="graphsentinel.nowhere")
