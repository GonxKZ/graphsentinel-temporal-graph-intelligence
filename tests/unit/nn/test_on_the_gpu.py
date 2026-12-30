"""What only a graphics card can show: that it repeats itself, and that the processor agrees with it."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
import torch

from graphsentinel.components import DETECTORS
from graphsentinel.contracts.detectors import TrainingWindow
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.data.synthetic import synthetic_transactions
from tests.unit.nn.graphs import LAYER_NAMES

pytestmark = pytest.mark.gpu

WORLD = synthetic_transactions(3, steps=8, size=80)
WINDOW = TrainingWindow(loss_start=1, loss_end=7, labels_before=7)
TASKS = {"pretext": "edge_reconstruction", "pretext_epochs": 5, "auxiliary": "edge_reconstruction"}
CASES: Mapping[str, tuple[str, Mapping[str, object]]] = {
    **{layer: ("transaction_network", {"layer": layer}) for layer in LAYER_NAMES},
    "tasks": ("transaction_network", TASKS),
    "ancestors": ("ancestor_transformer", {}),
    "gae": ("graph_autoencoder", {}),
    "vgae": ("graph_autoencoder", {"variational": True}),
}


@pytest.mark.parametrize("moment", list(Moment))
@pytest.mark.parametrize(("name", "changes"), CASES.values(), ids=CASES.keys())
def test_the_seed_decides_the_weights_and_the_processor_scores_the_same(
    name: str, changes: Mapping[str, object], moment: Moment, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, targets = DETECTORS.load(name), WORLD.between(7, 9)
    params = spec.params.model_validate(spec.quick.model_dump() | changes)
    weights, scores = list[bytes](), list[np.ndarray]()
    for folder in (tmp_path / "first", tmp_path / "again"):
        detector = spec.build(params, Timing(moment=moment))
        assert detector.fit(WORLD, WINDOW, seed=0).peak_memory_mb
        detector.save(folder)
        weights.append((folder / "weights.safetensors").read_bytes())
        scores.append(detector.logits(WORLD, targets))
    assert weights[0] == weights[1]
    np.testing.assert_array_equal(scores[0], scores[1])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    np.testing.assert_allclose(spec.load(tmp_path / "first").logits(WORLD, targets), scores[0], atol=1e-4)
