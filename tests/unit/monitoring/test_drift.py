"""What makes a window of operations look like the reference, and what does not."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from scipy.stats import chi2

from graphsentinel.contracts.arrays import Ints, Mask
from graphsentinel.contracts.monitoring import DriftReference
from graphsentinel.monitoring.drift import Drift, Observed, compare, distance, reference

HOURS_6, DAY = 360, 1440
THRESHOLD = 0.5


def observed(seed: int, start: int, days: float, count: int = 4000) -> Observed:
    """Operations scored by a model that does not change, with the bursts that real days have."""
    draw = np.random.default_rng(seed)
    minute = np.sort(start + (draw.beta(2, 3, count) * 0.5 + draw.integers(0, 2, count) * 0.5) * days * DAY)
    amount = draw.normal(5, 2, count)
    amount[draw.random(count) < 0.1] = np.nan
    return Observed(
        minute=minute.astype(np.int64),
        probability=draw.beta(0.3, 3, count),
        unknown=np.zeros(count, dtype=np.bool_),
        late=np.zeros(count, dtype=np.bool_),
        columns={
            "amount": amount,
            "currency": draw.choice([1.0, 2, 3, 7], count, p=[0.7, 0.2, 0.09, 0.01]),
            "events": draw.poisson(30, count).astype(np.float64),
        },
    )


def taken(all_of_them: Observed, chosen: Mask | Ints) -> Observed:
    return Observed(
        all_of_them.minute[chosen],
        all_of_them.probability[chosen],
        all_of_them.unknown[chosen],
        all_of_them.late[chosen],
        {name: values[chosen] for name, values in all_of_them.columns.items()},
    )


def window(all_of_them: Observed, start: int, minutes: int = HOURS_6) -> Observed:
    return taken(all_of_them, (all_of_them.minute >= start) & (all_of_them.minute < start + minutes))


SEEN = observed(0, start=DAY, days=3)
REFERENCE = reference(SEEN, THRESHOLD)
LATER = window(observed(1, start=10 * DAY, days=3), 10 * DAY + 600)


def judged(six_hours: Observed, usual: DriftReference = REFERENCE) -> Drift:
    return compare(usual, six_hours, THRESHOLD, minutes=HOURS_6)


@settings(deadline=None)
@given(st.integers(0, 2**32 - 1), st.integers(2, 20), st.integers(5, 400), st.data())
def test_no_window_of_the_reference_itself_gives_an_alert(
    seed: int, stretches: int, count: int, data: st.DataObject
) -> None:
    minutes = 20
    seen = observed(seed, start=7, days=stretches * minutes / DAY, count=count)
    first, last = int(seen.minute[0]), int(seen.minute[-1])
    if last + 1 - first < 2 * minutes:
        with pytest.raises(ValueError, match="two stretches"):
            reference(seen, 0.1, minutes)
        return
    usual = reference(seen, 0.1, minutes)
    windows = [window(seen, start, minutes) for start in range(first, last + 2 - minutes)]
    windows = [one for one in windows if len(one.minute)]
    # Those at both ends of the range are the ones that a rounding could leave out.
    means = [float(one.probability.mean()) for one in windows]
    for place in (int(np.argmin(means)), int(np.argmax(means)), data.draw(st.integers(0, len(windows) - 1))):
        assert compare(usual, windows[place], 0.1, minutes=minutes).alerts == ()


def test_the_range_of_a_measure_is_the_one_that_its_stretches_covered() -> None:
    starts = range(int(SEEN.minute[0]), int(SEEN.minute[-1]) + 2 - HOURS_6)
    windows = [window(SEEN, start) for start in starts]
    means = [float(one.probability.mean()) for one in windows]
    rates = [float((one.probability >= THRESHOLD).mean()) for one in windows]
    assert REFERENCE.stretch_minutes == HOURS_6
    assert (REFERENCE.score_mean.low, REFERENCE.score_mean.high) == pytest.approx((min(means), max(means)))
    assert (REFERENCE.alert_rate.low, REFERENCE.alert_rate.high) == pytest.approx((min(rates), max(rates)))


@pytest.mark.parametrize("times", [2, 0.3])
def test_a_score_that_moves_gives_an_alert_in_both_directions(times: float) -> None:
    assert judged(LATER).alerts == ()
    moved = replace(LATER, probability=np.minimum(LATER.probability * times, 1))
    assert "score_mean" in judged(moved).alerts


def test_more_alerts_than_ever_are_an_alert_even_if_the_mean_stays() -> None:
    order = np.argsort(LATER.probability)
    more = LATER.probability.copy()
    more[order[-60:]] = THRESHOLD  # one in ten or so, right at the threshold
    more *= LATER.probability.mean() / more.mean()
    more[order[-60:]] = THRESHOLD
    found = judged(replace(LATER, probability=more))
    assert found.alerts == ("alert_rate",)


def test_a_column_that_moves_is_shown_first_and_gives_no_alert() -> None:
    for name, values in (("amount", LATER.columns["amount"] + 4), ("events", LATER.columns["events"] * 3)):
        found = judged(replace(LATER, columns={**LATER.columns, name: values}))
        assert found.alerts == ()
        assert found.columns[0].name == name
        assert found.columns[0].distance > found.columns[0].worst > 0
        excess = [one.distance - one.worst for one in found.columns]
        assert excess == sorted(excess, reverse=True)
        assert excess[1] < 0  # the others stay within what they had already done


def test_a_value_never_seen_and_a_value_that_is_missing_move_a_column() -> None:
    for values in (np.zeros(len(LATER.minute)), np.full(len(LATER.minute), np.nan)):
        columns = {**LATER.columns, "currency": values}
        assert judged(replace(LATER, columns=columns)).columns[0].name == "currency"


@pytest.mark.parametrize("name", ["unknown", "late"])
def test_the_quality_of_the_input_gives_an_alert_when_it_gets_worse(name: str) -> None:
    def with_part(part: float) -> tuple[str, ...]:
        some = np.arange(len(LATER.minute)) < part * len(LATER.minute)
        return judged(replace(LATER, **{name: some})).alerts

    assert with_part(0.05) == (f"{name}_rate",)
    # The reference came from a file, with nothing late and nothing unknown: a few cases are not a change.
    assert with_part(0.005) == ()


def test_the_bins_hold_the_same_number_of_cases_and_the_missing_values_go_last() -> None:
    amount, currency = REFERENCE.columns["amount"], REFERENCE.columns["currency"]
    assert len(amount.edges) == 9
    assert amount.shares[:-1] == pytest.approx([0.09] * 10, abs=0.003)
    assert amount.shares[-1] == pytest.approx(np.isnan(SEEN.columns["amount"]).mean())
    assert currency.edges == (1, 2, 3, 7)
    assert currency.shares == pytest.approx([0, 0.7, 0.2, 0.09, 0.01, 0], abs=0.03)
    assert (currency.seen.low, currency.seen.high) == (1, 7)


def test_the_worst_distance_is_that_of_a_stretch_against_the_others() -> None:
    first = int(SEEN.minute[0])
    column = REFERENCE.columns["events"]
    found = list[float]()
    for number in range((int(SEEN.minute[-1]) + 1 - first) // HOURS_6):
        inside = (SEEN.minute - first) // HOURS_6 == number
        others = _shares(SEEN.columns["events"][~inside], column.edges)
        found.append(distance(others, SEEN.columns["events"][inside], column.edges))
    assert column.worst == pytest.approx(max(found))


def _shares(values: NDArray[Any], edges: tuple[float, ...]) -> tuple[float, ...]:
    place = np.searchsorted(edges, values, side="right")
    return tuple((np.bincount(place, minlength=len(edges) + 2) / len(values)).tolist())


def test_the_distance_behaves_as_the_theory_says_when_nothing_changes() -> None:
    # Divided by 1/N + 1/M it follows a chi-squared with one degree less than bins.
    draw, inner = np.random.default_rng(0), np.arange(1, 10) / 10
    found = list[float]()
    for _ in range(400):
        shares = _shares(draw.random(20_000), tuple(inner.tolist()))
        found.append(distance(shares, draw.random(2000), inner) / (1 / 20_000 + 1 / 2000))
    assert np.mean(found) == pytest.approx(9, abs=0.6)
    assert np.mean(np.array(found) > chi2.ppf(0.95, 9)) == pytest.approx(0.05, abs=0.03)


def test_equal_shares_are_at_no_distance_whatever_the_number_of_cases() -> None:
    assert distance((0.25, 0.75, 0.0, 0.0), np.array([0.0, 1, 1, 1]), (1.0, 5.0)) == pytest.approx(0)


def test_a_number_is_the_same_in_a_table_of_32_bits_and_in_the_service() -> None:
    values = np.random.default_rng(0).choice([0.1, 0.2, 0.3], len(SEEN.minute))  # none is exact in binary
    usual = reference(replace(SEEN, columns={"rate": values.astype(np.float32)}), THRESHOLD)
    found = judged(replace(LATER, columns={"rate": values[: len(LATER.minute)]}), usual)
    assert found.columns[0].distance < 0.05


def test_a_reference_survives_being_written_and_read() -> None:
    again = DriftReference.model_validate_json(REFERENCE.model_dump_json())
    assert again == REFERENCE
    assert judged(LATER, again) == judged(LATER)


@pytest.mark.parametrize("minutes", [60, HOURS_6 - 1, HOURS_6 + 1])
def test_a_window_has_to_last_the_same_as_the_stretches(minutes: int) -> None:
    with pytest.raises(ValueError, match=f"lasts {minutes} minutes, and has to last 360"):
        compare(REFERENCE, window(SEEN, 2 * DAY, minutes), THRESHOLD, minutes=minutes)


def test_the_operations_have_to_fit_in_the_window() -> None:
    two = taken(LATER, np.arange(2))
    inside, outside = (replace(two, minute=np.array([5, 5 + last])) for last in (HOURS_6 - 1, HOURS_6))
    assert judged(inside).operations == 2
    with pytest.raises(ValueError, match="do not fit in 360 minutes"):
        judged(outside)


def test_nothing_can_be_said_of_a_window_without_operations() -> None:
    with pytest.raises(ValueError, match="no operations"):
        judged(window(SEEN, 0))


@pytest.mark.parametrize(("days", "expected"), [(1, 0.305), (2, 0.12), (4, 0.05), (8, 0.025)])
def test_the_more_days_a_reference_has_the_fewer_alerts_it_gives_for_nothing(
    days: int, expected: float
) -> None:
    def steady(seed: int, days: int) -> Observed:
        draw, count = np.random.default_rng(seed), 1000 * days
        never = np.zeros(count, dtype=np.bool_)
        minute = np.sort(draw.integers(0, days * DAY, count))
        return Observed(minute, draw.beta(0.3, 3, count), never, never, {})

    pairs = [(reference(steady(seed, days), THRESHOLD), steady(1000 + seed, 1)) for seed in range(200)]
    alerts = [bool(judged(window(later, 0), usual).alerts) for usual, later in pairs]
    assert np.mean(alerts) == pytest.approx(expected, abs=0.02)


def test_there_is_no_reference_without_operations() -> None:
    with pytest.raises(ValueError, match="two stretches"):
        reference(window(SEEN, 0), THRESHOLD)


def test_every_operation_needs_all_its_numbers() -> None:
    columns: Mapping[str, NDArray[Any]] = {"amount": np.zeros(3)}
    empty = np.zeros(2, dtype=np.bool_)
    with pytest.raises(ValueError, match="amount"):
        Observed(np.array([1, 2]), np.array([0.1, 0.2]), empty, empty, columns)


def test_operations_out_of_order_are_refused() -> None:
    with pytest.raises(ValueError, match="sorted by minute"):
        taken(LATER, np.arange(len(LATER.minute))[::-1])
