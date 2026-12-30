"""The windows and the licence of each public data set. They were fixed before training anything."""

from collections.abc import Iterable
from datetime import UTC, datetime

import pytest

from graphsentinel.components import DATASETS
from graphsentinel.contracts.timing import Period


def _steps(periods: Iterable[Period]) -> list[tuple[int, int, int, int]]:
    """Give the first and the last step that are learnt, and the first and the last that are scored."""
    return [(p.train_start, p.train_end - 1, p.score_start, p.score_end - 1) for p in periods]


def _days(periods: Iterable[Period]) -> list[list[str]]:
    return [[f"{datetime.fromtimestamp(m * 60, UTC):%d %H:%M}" for m in found] for found in _steps(periods)]


def test_elliptic_is_judged_in_four_windows_and_tested_in_two_halves() -> None:
    source = DATASETS.load("elliptic")
    assert _steps(source.validation) == [(1, 14, 15, 19), (1, 19, 20, 24), (1, 24, 25, 29), (1, 29, 30, 34)]
    assert _steps(source.test) == [(1, 34, 35, 42), (1, 34, 43, 49)]


def test_amlworld_is_judged_by_days_and_nobody_learns_from_the_first() -> None:
    higher, lower = (DATASETS.load(f"ibm_{name}_small") for name in ("hi", "li"))
    second = ["02 00:00", "06 23:59", "07 00:00", "08 23:59"]
    assert _days(higher.validation) == [["02 00:00", "04 23:59", "05 00:00", "06 23:59"], second]
    assert _days(lower.validation) == [second]
    for source in (higher, lower):
        assert _days(source.test) == [["02 00:00", "08 23:59", "09 00:00", "10 23:59"]]
        assert all(datetime.fromtimestamp(p.score_start * 60, UTC).year == 2022 for p in source.test)


@pytest.mark.parametrize(
    ("name", "licence", "allowed"),
    [
        ("elliptic", "CC-BY-NC-ND-4.0", False),
        ("ibm_hi_small", "CDLA-Sharing-1.0", True),
        ("ibm_li_small", "CDLA-Sharing-1.0", True),
    ],
)
def test_the_licence_decides_what_may_leave_this_machine(name: str, licence: str, allowed: bool) -> None:
    said = DATASETS.load(name).publication
    assert (said.licence, said.rows, said.weights) == (licence, allowed, allowed)
