"""What the three detectors of transactions share, apart from the contract of every detector."""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from graphsentinel.components import DETECTORS
from graphsentinel.contracts.detectors import TrainingWindow
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.data.synthetic import synthetic_transactions

WORLD = synthetic_transactions(3, steps=8, size=80)
WINDOW = TrainingWindow(loss_start=2, loss_end=7, labels_before=6)
TASKS = {"pretext": "edge_reconstruction", "pretext_epochs": 2, "auxiliary": "edge_reconstruction"}
CASES: Mapping[str, Mapping[str, object]] = {
    "transaction_network": TASKS,
    "ancestor_transformer": {},
    "graph_autoencoder": {},
}


@pytest.mark.parametrize("name", CASES)
def test_only_what_is_inside_the_window_teaches_anything(name: str, tmp_path: Path) -> None:
    """Neither the scale of the columns nor a task without classes may look at another step."""
    spec = DETECTORS.load(name)
    params = spec.params.model_validate(spec.quick.model_dump() | CASES[name])
    outside = (WORLD.time < WINDOW.loss_start) | (WORLD.time >= WINDOW.loss_end)
    changed = replace(WORLD, columns=np.where(outside[:, None], 50, WORLD.columns).astype(np.float32))
    saved = list[dict[str, bytes]]()
    for folder, data in ((tmp_path / "first", WORLD), (tmp_path / "second", changed)):
        detector = spec.build(params, Timing(moment=Moment.CLOSE))
        detector.fit(data, WINDOW, seed=0)
        detector.save(folder)
        saved.append({path.name: path.read_bytes() for path in folder.iterdir()})
    assert saved[0].keys() == {"detector.json", "weights.safetensors"}
    assert saved[0] == saved[1]


@pytest.mark.parametrize("name", CASES)
def test_the_settings_say_the_whole_recipe(name: str) -> None:
    """Also what nobody can choose yet: they are all that the record of a run keeps about it."""
    said = DETECTORS.load(name).params().model_dump()
    recipe = {"epochs", "learning_rate", "weight_decay", "clip", "schedule", "optimizer", "precision"}
    assert recipe | {"hidden", "layers", "dropout"} <= said.keys()


@pytest.mark.parametrize("name", CASES)
def test_it_does_not_score_before_learning(name: str) -> None:
    spec = DETECTORS.load(name)
    with pytest.raises(RuntimeError, match="fitted"):
        spec.build(spec.quick, Timing()).logits(WORLD, np.arange(3))


@pytest.mark.parametrize("name", CASES)
def test_a_window_without_transactions_is_an_error(name: str) -> None:
    spec, empty = DETECTORS.load(name), TrainingWindow(loss_start=20, loss_end=30, labels_before=30)
    with pytest.raises(ValueError, match="no transactions"):
        spec.build(spec.quick, Timing()).fit(WORLD, empty, seed=0)
