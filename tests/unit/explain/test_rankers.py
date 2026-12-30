"""Each method orders the candidates by what it says that it looks at, and by nothing else."""

from typing import Any

import numpy as np
import pytest

from graphsentinel.contracts.arrays import Floats
from graphsentinel.explain.cases import Case
from graphsentinel.explain.rankers import RANKERS, RankerSpec
from tests.unit.explain.toys import Additive

WEIGHTS = (0.05, -0.3, 0.0, 0.2)
CASE = Additive(
    WEIGHTS,
    {
        "age": np.array([10.0, 30, 5, 20]),
        "usd_cents": np.array([-1.0, 700, 0, 50]),
        "distance": np.array([2.0, 1, 3, 4]),
    },
)


def order(method: str, case: Case = CASE, seed: int = 0) -> list[int]:
    importance: Floats = RANKERS.load(method).rank(case, seed)
    assert importance.shape == (case.candidates,)
    assert np.isfinite(importance).all()
    return np.argsort(-importance, kind="stable").tolist()


def test_every_method_that_does_not_look_inside_the_model_is_there() -> None:
    assert set(RANKERS.names()) >= {"largest", "latest", "nearest", "occlusion", "random"}


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("occlusion", [1, 3, 0, 2]),  # the one that lowers the score most also counts most
        ("latest", [2, 0, 3, 1]),
        ("largest", [1, 3, 2, 0]),  # an amount without a rate goes last
        ("nearest", [1, 0, 2, 3]),
    ],
)
def test_the_order_is_the_one_that_the_name_promises(method: str, expected: list[int]) -> None:
    assert order(method) == order(method, seed=5) == expected


def test_occlusion_finds_the_events_that_count() -> None:
    weights = np.zeros(30)
    weights[[4, 17, 29]] = 0.1, -0.2, 0.3
    assert order("occlusion", Additive(tuple(weights.tolist())))[:3] == [29, 17, 4]


def test_chance_depends_only_on_the_seed() -> None:
    other = Additive(WEIGHTS[::-1])
    assert order("random", seed=3) == order("random", other, seed=3)
    assert len({tuple(order("random", seed=seed)) for seed in range(50)}) > 10


def test_a_method_says_whether_a_case_has_what_it_needs() -> None:
    class Another(Additive):
        pass

    plain = Additive(WEIGHTS)
    fitting = {name for name in RANKERS.names() if RANKERS.load(name).fits(plain)}
    assert fitting >= {"occlusion", "random"}
    assert not fitting & {"latest", "largest", "nearest"}
    assert all(RANKERS.load(name).fits(CASE) for name in ("latest", "largest", "nearest"))
    inside = RankerSpec[Any](RANKERS.load("random").rank, case=Another)
    assert inside.fits(Another(WEIGHTS))
    assert not inside.fits(plain)


@pytest.mark.parametrize("method", ["occlusion", "random"])
def test_there_may_be_nothing_to_order(method: str) -> None:
    assert order(method, Additive(())) == []
