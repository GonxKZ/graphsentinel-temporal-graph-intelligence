"""What an audit lets anybody say, against truths that are known because they are simulated."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.stats import hypergeom

from graphsentinel.monitoring.audit import Audit, Reviewed, audited_sensitivity

# Operations under the threshold, illicit ones among them, audits and illicit ones over the threshold.
# Then, how often the exact interval and the usual one hold the truth, and the exact one with the median
# result. The first rows look like one step of Elliptic; the last ones, like one working day of IBM.
WORLDS = [
    ((3900, 32, 25, 48), (0.983, 0.187, 0.08, 1.00)),
    ((3900, 32, 100, 48), (0.992, 0.566, 0.18, 0.98)),
    ((3900, 32, 400, 48), (0.987, 0.854, 0.36, 0.89)),
    ((39_000, 560, 1000, 240), (0.970, 0.941, 0.21, 0.45)),
    ((478_000, 192, 1000, 288), (0.992, 0.331, 0.14, 1.00)),
    ((478_000, 192, 6000, 288), (0.989, 0.908, 0.33, 0.94)),
    ((478_000, 192, 20_000, 288), (0.972, 0.900, 0.43, 0.78)),
]
COUNT = st.integers(0, 40)


def holds(found: Audit, truth: float) -> bool:
    return found.bounds.low <= truth <= found.bounds.high


@pytest.mark.parametrize(("under", "missed", "audits", "caught"), [world for world, _ in WORLDS])
def test_the_interval_is_right_at_least_95_times_out_of_100(
    under: int, missed: int, audits: int, caught: int
) -> None:
    draw, truth = np.random.default_rng(0), caught / (caught + missed)
    hits, times = np.unique(draw.hypergeometric(missed, under - missed, audits, 4000), return_counts=True)
    right = [
        holds(audited_sensitivity(Reviewed(caught, 0), Reviewed(int(hit), audits - int(hit)), under), truth)
        for hit in hits
    ]
    assert times[right].sum() / times.sum() >= 0.95


@pytest.mark.parametrize(("world", "expected"), WORLDS)
def test_the_exact_interval_keeps_its_promise_and_the_usual_one_does_not(
    world: tuple[int, int, int, int], expected: tuple[float, float, float, float]
) -> None:
    """Add up the chance of every result instead of drawing lots."""
    under, missed, audits, caught = world
    chance, truth = hypergeom(under, missed, audits), caught / (caught + missed)
    hits = np.arange(min(missed, audits) + 1)
    found = [audited_sensitivity(Reviewed(caught, 0), Reviewed(int(h), audits - int(h)), under) for h in hits]
    exact = chance.pmf(hits)[[holds(one, truth) for one in found]].sum()
    part = hits / audits
    error = 1.96 * np.sqrt(part * (1 - part) / audits)
    low, high = (caught / (caught + under * np.maximum(part + side, 0)) for side in (error, -error))
    usual = chance.pmf(hits)[(low <= truth) & (truth <= high)].sum()
    middle = found[int(chance.median())].bounds
    assert (exact, usual) == pytest.approx(expected[:2], abs=0.001)
    assert (middle.low, middle.high) == pytest.approx(expected[2:], abs=0.005)
    assert exact >= 0.95 > usual


def test_it_is_still_right_when_part_of_the_verdicts_are_missing() -> None:
    draw, right = np.random.default_rng(1), list[bool]()
    under, missed, audits, caught = 3900, 32, 400, 48
    for _ in range(1000):
        hits = int(draw.hypergeometric(missed, under - missed, audits))
        # Some of the illicit ones are never confirmed, and some of the licit ones are never cleared.
        doubt_over, doubt_hits = int(draw.binomial(caught, 0.2)), int(draw.binomial(hits, 0.5))
        doubt_rest = int(draw.binomial(audits - hits, 0.02))
        found = audited_sensitivity(
            Reviewed(caught - doubt_over, 0, doubt_over),
            Reviewed(hits - doubt_hits, audits - hits - doubt_rest, doubt_hits + doubt_rest),
            under,
        )
        right.append(holds(found, caught / (caught + missed)))
    assert np.mean(right) >= 0.95


@settings(deadline=None)
@given(COUNT, COUNT, COUNT, COUNT, COUNT, COUNT, st.integers(120, 5000), st.data())
def test_what_nobody_has_decided_widens_the_interval(
    over: int, cleared: int, doubt: int, hits: int, clean: int, unsure: int, under: int, data: st.DataObject
) -> None:
    found = audited_sensitivity(Reviewed(over, cleared, doubt), Reviewed(hits, clean, unsure), under)
    up, down = data.draw(st.integers(0, doubt)), data.draw(st.integers(0, unsure))
    decided = audited_sensitivity(
        Reviewed(over + up, cleared + doubt - up), Reviewed(hits + down, clean + unsure - down), under
    )
    assert decided.all_licit == decided.all_illicit == decided.bounds
    assert found.bounds.low <= decided.bounds.low
    assert decided.bounds.high <= found.bounds.high
    for one in (found.all_licit, found.all_illicit):
        assert found.bounds.low <= one.low <= one.high <= found.bounds.high


def test_the_two_figures_say_how_much_the_doubt_weighs() -> None:
    found = audited_sensitivity(Reviewed(40, 60, 20), Reviewed(2, 90, 8), 3900)
    none, every = (
        audited_sensitivity(Reviewed(40, 80), Reviewed(2, 98), 3900),
        audited_sensitivity(Reviewed(60, 60), Reviewed(10, 90), 3900),
    )
    assert found.all_licit == none.bounds
    assert found.all_illicit == every.bounds


def test_the_limits_of_a_case_worked_out_in_another_way() -> None:
    # Without a single finding in m audits, the upper limit of the part is 1 - 0.025 ** (1 / m).
    found = audited_sensitivity(Reviewed(288, 0), Reviewed(0, 6121), 478_000).bounds
    assert found.high == 1
    assert found.low == pytest.approx(288 / (288 + 478_000 * (1 - 0.025 ** (1 / 6121))))
    assert found.low == pytest.approx(0.5, abs=0.001)


@pytest.mark.parametrize(
    ("alerts", "audits", "under", "expected"),
    [
        (Reviewed(5, 0), Reviewed(0, 0), 100, (5 / 105, 1)),  # nobody has audited: anything could be there
        (Reviewed(5, 3), Reviewed(0, 0), 0, (1, 1)),  # there was nothing under the threshold
        (Reviewed(0, 9), Reviewed(0, 50), 1000, (0, 1)),  # nothing illicit anywhere: nothing to miss
        (Reviewed(0, 9), Reviewed(0, 0), 0, (0, 1)),
        (Reviewed(0, 9), Reviewed(3, 0), 1000, (0, 0)),  # all that is known was missed
    ],
)
def test_the_cases_without_anything_to_divide(
    alerts: Reviewed, audits: Reviewed, under: int, expected: tuple[float, float]
) -> None:
    found = audited_sensitivity(alerts, audits, under).bounds
    assert (found.low, found.high) == pytest.approx(expected)


def test_it_is_enough_only_if_the_lower_limit_gets_there() -> None:
    found = audited_sensitivity(Reviewed(288, 0), Reviewed(0, 6121), 478_000)
    assert found.enough_for(0.49)
    assert not found.enough_for(0.51)


def test_impossible_counts_are_refused() -> None:
    with pytest.raises(ValueError, match="negative"):
        Reviewed(-1, 0)
    with pytest.raises(ValueError, match="more audits"):
        audited_sensitivity(Reviewed(1, 0), Reviewed(5, 6), 10)
