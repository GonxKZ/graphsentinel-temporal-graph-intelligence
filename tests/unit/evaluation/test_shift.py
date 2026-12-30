"""The notice that the share of illicit targets is not the one that the calibrator learnt."""

import numpy as np
import pytest

from graphsentinel.contracts.arrays import Floats
from graphsentinel.evaluation.shift import expected_share, has_changed


def calibrated(learnt: float, real: float, size: int = 20_000) -> Floats:
    """Probabilities that are right where the share is `learnt`, of targets where it is `real`."""
    rng = np.random.default_rng(0)
    illicit = rng.random(size) < real
    evidence = rng.normal(np.where(illicit, 1.0, -1.0), 1.0)  # its logarithmic likelihood ratio is 2x
    return 1 / (1 + np.exp(-(2 * evidence + np.log(learnt / (1 - learnt)))))


@pytest.mark.parametrize("real", [0.01, 0.05, 0.2, 0.5])
def test_it_finds_the_new_share_without_any_class(real: float) -> None:
    said = calibrated(0.2, real)
    assert expected_share(said, 0.2) == pytest.approx(real, abs=0.01)
    assert has_changed(expected_share(said, 0.2), 0.2) is (real in {0.01, 0.05, 0.5})


def test_the_mean_of_the_probabilities_falls_short() -> None:
    said = calibrated(0.2, 0.01)
    assert said.mean() > 3 * expected_share(said, 0.2)


def test_it_repeats_the_two_steps_of_saerens_until_nothing_moves() -> None:
    said, share = calibrated(0.2, 0.05, 500), 0.2
    for _ in range(5000):
        illicit, licit = said * share / 0.2, (1 - said) * (1 - share) / 0.8
        share = float(np.mean(illicit / (illicit + licit)))
    assert expected_share(said, 0.2) == pytest.approx(share, abs=1e-6)


def test_all_or_nothing_is_also_an_answer() -> None:
    assert expected_share(np.full(10, 0.001), 0.2) == 0
    assert expected_share(np.full(10, 0.999), 0.2) == 1
    assert expected_share(np.array([0.0, 0.0, 1.0, 0.0]), 0.2) == pytest.approx(0.25)
