"""Rules that every data set keeps. A new module in `data/sources` is tested without touching this file."""

from pathlib import Path

import pytest

from graphsentinel.components import DATASETS
from graphsentinel.contracts.datasets import LoadOptions

EVERY = DATASETS.names()
SYNTHETIC = [name for name in EVERY if DATASETS.load(name).synthetic]


@pytest.mark.parametrize("name", EVERY)
def test_the_test_is_later_than_everything_used_to_choose(name: str) -> None:
    spec = DATASETS.load(name)
    assert spec.test
    chosen_until = max((period.score_end for period in spec.validation), default=None)
    assert chosen_until is None or chosen_until <= min(period.score_start for period in spec.test)


@pytest.mark.parametrize("name", SYNTHETIC)
def test_every_window_has_both_classes_to_learn_from_and_to_judge(name: str) -> None:
    spec = DATASETS.load(name)
    world = spec.load(LoadOptions(root=Path()))
    assert isinstance(world, spec.world)
    for period in (*spec.validation, *spec.test):
        for start, end in (
            (period.train_start, period.train_end),
            (period.score_start, period.score_end),
        ):
            illicit = world.labels.select(world.between(start, end))[1]
            assert 0 < illicit.sum() < len(illicit)
