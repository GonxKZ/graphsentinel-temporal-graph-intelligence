"""The network of a transaction from end to end: what it learns from, what it keeps and what it says."""

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from safetensors import SafetensorError
from safetensors.torch import load_file  # pyright: ignore[reportUnknownVariableType]  # its path is untyped
from torch import Tensor

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.detectors import FitReport, TrainingWindow
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.data.synthetic import synthetic_transactions
from graphsentinel.detectors.transaction_network import TransactionNetwork, TransactionNetworkParams
from graphsentinel.nn.losses import LossName
from graphsentinel.nn.training import device
from tests.support.ranking import average_precision
from tests.unit.nn.graphs import LAYER_NAMES

WORLD = synthetic_transactions(3, steps=8, size=80)
WINDOW = TrainingWindow(loss_start=2, loss_end=7, labels_before=6)
SMALL = {"hidden": 16, "epochs": 4, "pretext_epochs": 4}


def fitted(
    changes: Mapping[str, object] = {}, data: TransactionGraph = WORLD, seed: int = 0
) -> tuple[TransactionNetwork, FitReport]:
    params = TransactionNetworkParams.model_validate({**SMALL, **changes})
    detector = TransactionNetwork(params, Timing(moment=Moment.CLOSE))
    return detector, detector.fit(data, WINDOW, seed=seed)


def weights(detector: TransactionNetwork, folder: Path) -> Mapping[str, Tensor]:
    detector.save(folder)
    return load_file(folder / "weights.safetensors")


def same(first: Mapping[str, Tensor], second: Mapping[str, Tensor], part: str = "") -> bool:
    names = [name for name in first if name.startswith(part)]
    assert names
    return first.keys() == second.keys() and all(torch.equal(first[name], second[name]) for name in names)


def other_classes(data: TransactionGraph) -> TransactionGraph:
    """Give each transaction the class of another one, known or not."""
    order = np.random.default_rng(0).permutation(len(data)).astype(np.int64)
    return data.with_labels(data.labels.take(order))


def scored(steps: tuple[int, int], data: TransactionGraph) -> tuple[Ints, np.ndarray]:
    return data.labels.select(data.between(*steps))


@pytest.mark.parametrize("moment", list(Moment))
def test_any_layer_with_edges_beats_the_one_without(moment: Moment) -> None:
    """What a transaction inherits along its edges is not in its own columns. All learn the same way."""
    data = synthetic_transactions(0, steps=18, size=400)
    window = TrainingWindow(loss_start=1, loss_end=13, labels_before=13)
    targets, illicit = scored((13, 19), data)
    found = dict[str, float]()
    for layer in LAYER_NAMES:
        params = TransactionNetworkParams(layer=layer, hidden=32, dropout=0.2, epochs=100, learning_rate=0.01)
        detector = TransactionNetwork(params, Timing(moment=moment))
        detector.fit(data.before(13), window, seed=0)
        found[layer] = average_precision(illicit, detector.logits(data, targets))
    alone = found.pop("none")
    assert alone > 3 * illicit.mean()
    assert min(found.values()) > alone + 0.05, found


def test_the_weights_are_in_safetensors_and_the_seed_decides_them(tmp_path: Path) -> None:
    folders = [tmp_path / name for name in ("first", "again", "other")]
    for folder, seed in zip(folders, (0, 0, 1), strict=True):
        fitted(seed=seed)[0].save(folder)
        assert {path.name for path in folder.iterdir()} == {"detector.json", "weights.safetensors"}
    first, again, other = ((folder / "weights.safetensors").read_bytes() for folder in folders)
    assert first == again
    assert first != other


def test_the_weights_of_another_network_are_refused(tmp_path: Path) -> None:
    fitted()[0].save(tmp_path)
    path = tmp_path / "detector.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    for change in ({"layers": 3}, {"layers": 1}, {"hidden": 32}, {"layer": "gcn"}):
        path.write_text(json.dumps(saved | {"params": saved["params"] | change}), encoding="utf-8")
        with pytest.raises(RuntimeError, match="state_dict"):
            TransactionNetwork.load(tmp_path)


class Bait:
    """Leaves a file behind if somebody opens it with `pickle`."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __reduce__(self) -> tuple[object, ...]:
        return (Path.touch, (self.path,))


def test_a_pickle_in_the_place_of_the_weights_does_not_run(tmp_path: Path) -> None:
    bait, trace = tmp_path / "bait.pt", tmp_path / "it ran"
    torch.save(Bait(trace), bait)
    fitted()[0].save(tmp_path / "model")
    (tmp_path / "model" / "weights.safetensors").write_bytes(bait.read_bytes())
    with pytest.raises(SafetensorError):
        TransactionNetwork.load(tmp_path / "model")
    assert not trace.exists()
    torch.load(bait, weights_only=False)
    assert trace.exists()  # the bait works, for whoever swallows it


def test_only_what_is_inside_the_window_teaches_anything(tmp_path: Path) -> None:
    """Neither the scale of the columns nor the task without classes may look at another step."""
    outside = (WORLD.time < WINDOW.loss_start) | (WORLD.time >= WINDOW.loss_end)
    changed = replace(WORLD, columns=np.where(outside[:, None], 50, WORLD.columns).astype(np.float32))
    tasks = {"pretext": "edge_reconstruction", "auxiliary": "edge_reconstruction"}
    first, second = (fitted(tasks, data)[0] for data in (WORLD, changed))
    assert same(weights(first, tmp_path / "first"), weights(second, tmp_path / "second"))
    facts = [json.loads((tmp_path / name / "detector.json").read_text()) for name in ("first", "second")]
    assert facts[0] == facts[1]


def test_a_task_moves_the_place_where_the_classes_start(tmp_path: Path) -> None:
    plain, report = fitted()
    pretrained, longer = fitted({"pretext": "edge_reconstruction"})
    assert not same(weights(plain, tmp_path / "plain"), weights(pretrained, tmp_path / "pretrained"))
    assert "pretext_loss" in longer.diagnostics
    assert "pretext_loss" not in report.diagnostics


def test_a_frozen_encoder_only_keeps_what_the_task_taught_it(tmp_path: Path) -> None:
    still = {"pretext": "edge_reconstruction", "frozen": True}
    (first, report), (second, _) = (fitted(still, data) for data in (WORLD, other_classes(WORLD)))
    kept, others = weights(first, tmp_path / "first"), weights(second, tmp_path / "second")
    assert same(kept, others, "encoder.")
    assert not same(kept, others, "readout.")
    assert report.parameters == SMALL["hidden"] + 1  # one for each number of the vector, and the constant
    untrained = weights(fitted({"frozen": True})[0], tmp_path / "untrained")
    assert not same(kept, untrained, "encoder.")


def test_an_extra_term_without_weight_is_the_same_as_none(tmp_path: Path) -> None:
    cases: Mapping[str, Mapping[str, object]] = {
        "none": {},
        "zero": {"auxiliary": "edge_reconstruction", "auxiliary_weight": 0},
        "some": {"auxiliary": "edge_reconstruction", "auxiliary_weight": 0.1},
    }
    found = {name: weights(fitted(changes)[0], tmp_path / name) for name, changes in cases.items()}
    assert same(found["none"], found["zero"])
    assert not same(found["none"], found["some"])


@pytest.mark.parametrize("loss", ["root_weighted", "weighted"])
def test_the_weight_of_the_loss_is_taken_out_of_the_logits(loss: LossName) -> None:
    """Without the correction, the average probability would be several times what there is."""
    data = synthetic_transactions(1, steps=12, size=300)
    window = TrainingWindow(loss_start=1, loss_end=10, labels_before=10)
    targets, illicit = scored((10, 13), data)
    params = TransactionNetworkParams(hidden=32, epochs=60, loss=loss)
    detector = TransactionNetwork(params, Timing(moment=Moment.CLOSE))
    detector.fit(data.before(10), window, seed=0)
    logits = detector.logits(data, targets)
    assert (1 / (1 + np.exp(-logits))).mean() == pytest.approx(illicit.mean(), abs=0.04)


@pytest.mark.parametrize("loss", ["cross_entropy", "root_weighted", "weighted", "focal"])
def test_every_loss_goes_down(loss: LossName) -> None:
    _, report = fitted({"loss": loss, "epochs": 30})
    assert len(report.losses) == report.epochs == 30
    assert report.losses[-1] < report.losses[0]


def test_it_says_how_deep_its_layers_are() -> None:
    _, report = fitted({"layers": 3})
    layers = {f"{name}_layer_{place}" for name in ("energy", "rank") for place in (1, 2, 3)}
    assert set(report.diagnostics) == layers | {f"jacobian_hop_{hops}" for hops in range(4)}
    assert (report.peak_memory_mb is None) == (device().type == "cpu")


@pytest.mark.parametrize("field", ["layer", "pretext", "auxiliary"])
def test_a_name_that_does_not_exist_is_said_when_the_file_is_read(field: str) -> None:
    with pytest.raises(ValidationError, match="'gat' is not one of"):
        TransactionNetworkParams.model_validate({field: "gat"})


def test_an_extra_term_cannot_teach_a_frozen_encoder() -> None:
    with pytest.raises(ValidationError, match="frozen"):
        TransactionNetworkParams(frozen=True, auxiliary="edge_reconstruction")


def test_it_does_not_score_before_learning() -> None:
    detector = TransactionNetwork(TransactionNetworkParams(), Timing())
    with pytest.raises(RuntimeError, match="fitted"):
        detector.logits(WORLD, np.arange(3))


def test_a_window_without_transactions_is_an_error() -> None:
    detector = TransactionNetwork(TransactionNetworkParams(), Timing())
    with pytest.raises(ValueError, match="no transactions"):
        detector.fit(WORLD, TrainingWindow(loss_start=20, loss_end=30, labels_before=30), seed=0)
