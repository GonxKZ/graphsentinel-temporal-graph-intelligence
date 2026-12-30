"""The network that only learns who spends from whom, and what it finds strange."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import Tensor

from graphsentinel.contracts.arrays import Ints, Mask
from graphsentinel.contracts.detectors import TrainingWindow
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.data.synthetic import synthetic_transactions
from graphsentinel.detectors.graph_autoencoder import GraphAutoencoder, GraphAutoencoderParams, ranking
from tests.support.ranking import average_precision

STEPS, SIZE, GROUPS = 8, 120, 4
WINDOW = TrainingWindow(loss_start=1, loss_end=7, labels_before=7)
BOTH_KINDS = pytest.mark.parametrize("variational", [False, True], ids=["gae", "vgae"])


def grouped() -> tuple[TransactionGraph, Mask]:
    """Everyone spends from the four groups in a fixed order: 0, 1, 2, 3, 0… But for a few intruders.

    The columns say the group. The intruders spend from a group that is not theirs.
    """
    rng = np.random.default_rng(0)
    base = synthetic_transactions(0, steps=STEPS, size=SIZE)
    group = rng.integers(0, GROUPS, len(base))
    intruder = rng.random(len(base)) < 0.1
    spent, spender = list[int](), list[int]()
    for node in range(len(base)):
        first = node - node % SIZE
        wanted = (group[node] - (3 if intruder[node] else 1)) % GROUPS
        earlier = first + np.flatnonzero(group[first:node] == wanted)
        if len(earlier):
            chosen = rng.choice(earlier, min(2, len(earlier)), replace=False)
            spent += chosen.tolist()
            spender += [node] * len(chosen)
    columns = np.eye(GROUPS)[group] * 3 + rng.normal(0, 0.3, (len(base), GROUPS))
    graph = replace(
        base,
        columns=columns.astype(np.float32),
        names=tuple(f"group{one}" for one in range(GROUPS)),
        spent=np.array(spent, dtype=np.int64),
        spender=np.array(spender, dtype=np.int64),
    )
    return graph, intruder


GROUPED, INTRUDERS = grouped()


def fitted(
    data: TransactionGraph = GROUPED, moment: Moment = Moment.ARRIVAL, **params: object
) -> tuple[GraphAutoencoder, dict[str, float]]:
    chosen = GraphAutoencoderParams.model_validate({"hidden": 32, "epochs": 80, "dropout": 0} | params)
    detector = GraphAutoencoder(chosen, Timing(moment=moment))
    return detector, dict(detector.fit(data.before(7), WINDOW, seed=0).diagnostics)


def spenders(start: int, end: int) -> Ints:
    rows = GROUPED.between(start, end)
    return rows[np.isin(rows, GROUPED.spender)]


@BOTH_KINDS
def test_it_rebuilds_the_edges_that_it_was_not_shown(variational: bool) -> None:
    _, found = fitted(variational=variational)
    assert found["held_out_ranking"] > 0.8
    _, blind = fitted(variational=variational, epochs=1, learning_rate=1e-9)
    assert abs(blind["held_out_ranking"] - 0.5) < 0.15  # without learning, it is a coin toss


@pytest.mark.parametrize("moment", list(Moment))
@BOTH_KINDS
def test_an_unusual_payment_gets_a_higher_score(variational: bool, moment: Moment) -> None:
    """Only if it judges each payment without having read it: otherwise, even the strangest looks obvious."""
    detector, _ = fitted(moment=moment, variational=variational)
    targets = spenders(7, 9)
    share = INTRUDERS[targets].mean()
    assert average_precision(INTRUDERS[targets], detector.logits(GROUPED, targets)) > 4 * share


def test_it_reads_no_class() -> None:
    nobody_knows = GROUPED.labels.hide(np.ones(len(GROUPED), dtype=np.bool_))
    first, _ = fitted(epochs=3)
    second, _ = fitted(replace(GROUPED, labels=nobody_knows), epochs=3)
    targets = GROUPED.between(7, 9)
    np.testing.assert_array_equal(first.logits(GROUPED, targets), second.logits(GROUPED, targets))


def test_the_columns_about_what_it_spends_from_are_never_read() -> None:
    detector, _ = fitted(epochs=3, about_spent=("group1",))
    noise = GROUPED.columns.copy()
    noise[:, 1] = 100
    targets = GROUPED.between(7, 9)
    changed = detector.logits(replace(GROUPED, columns=noise), targets)
    np.testing.assert_array_equal(detector.logits(GROUPED, targets), changed)


def test_a_transaction_without_edges_is_still_compared() -> None:
    detector, _ = fitted(epochs=3)
    alone = np.setdiff1d(GROUPED.between(7, 9), GROUPED.spender)
    found = detector.logits(GROUPED, alone)
    assert np.isfinite(found).all()
    assert len(np.unique(found)) == len(alone) > 5


@pytest.mark.parametrize(
    ("real", "others", "expected"),
    [
        ([3.0, 2.0], [1.0, 0.0], 1),
        ([0.0, 1.0], [2.0, 3.0], 0),
        ([1.0, 1.0], [1.0, 1.0], 0.5),  # a tie counts as half
        ([2.0, 0.0], [1.0, 0.0], (1 + 1 + 0 + 0.5) / 4),
    ],
)
def test_the_ranking_is_how_often_the_real_one_wins(
    real: list[float], others: list[float], expected: float
) -> None:
    def tensor(values: list[float]) -> Tensor:
        return torch.tensor(values)

    assert ranking(tensor(real), tensor(others)) == pytest.approx(expected)
