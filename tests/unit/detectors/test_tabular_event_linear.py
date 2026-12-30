"""Logistic regression: how it reads the columns, and that it finds the best weights for them."""

from dataclasses import replace

import numpy as np
import pytest

from graphsentinel.contracts.arrays import Columns, Floats, Ints
from graphsentinel.contracts.detectors import TrainingWindow
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.timing import Timing
from graphsentinel.data.synthetic import DAY, START, synthetic_events
from graphsentinel.detectors._tabular import Linear, LinearSettings
from graphsentinel.detectors.event_linear import EventLinear, EventLinearParams

LOG, END = synthetic_events(1).log, START + 7 * DAY
WINDOW = TrainingWindow(START + DAY, END, END)
SIDES = np.repeat([1.0, -1.0], 50)[:, None].astype(np.float32)  # its mean is 0 and its deviation is 1
# Guilty are four out of five on one side, and one out of five on the other.
GUILTY = np.arange(100) % 5 < np.where(SIDES[:, 0] > 0, 4, 1)


def column(*values: float) -> Columns:
    return np.array(values, dtype=np.float32)[:, None]


def fitted(log: EventLog) -> EventLinear:
    detector = EventLinear(EventLinearParams(), Timing())
    detector.fit(log.before(END), WINDOW, seed=0)
    return detector


def test_the_tails_of_a_column_are_folded() -> None:
    """At three deviations a column says twice as much as at one: ln(1 + 3) = 2 ln(1 + 1)."""
    line = Linear.fit(SIDES, GUILTY, ["x"], LinearSettings())
    middle, one, three, other = line.logits(column(0, 1, 3, -1)).tolist()
    assert one > middle
    assert three - middle == pytest.approx(2 * (one - middle))
    assert other - middle == pytest.approx(middle - one)


@pytest.mark.parametrize("l2", [0.1, 10])
def test_no_other_weights_would_fit_better(l2: float) -> None:
    """At the minimum of the loss there is no slope, neither for the bias nor for the penalised weight."""
    line = Linear.fit(SIDES, GUILTY, ["x"], LinearSettings(l2=l2))
    excess = 1 / (1 + np.exp(-line.logits(SIDES))) - GUILTY
    folded: Floats = np.sign(SIDES[:, 0]) * np.log(2)
    middle, one = line.logits(column(0, 1)).tolist()
    assert excess.sum() == pytest.approx(0, abs=1e-6)
    assert excess @ folded + l2 * (one - middle) / np.log(2) == pytest.approx(0, abs=1e-6)


def test_what_is_missing_is_not_an_average_value() -> None:
    rows, guilty = np.append(SIDES, column(*[np.nan] * 20), axis=0), np.append(GUILTY, np.ones(20, np.bool_))
    missing, middle = Linear.fit(rows, guilty, ["x"], LinearSettings()).logits(column(np.nan, 0)).tolist()
    assert missing > middle + 1


def test_a_column_without_any_value_adds_nothing() -> None:
    rows = np.append(SIDES, np.full_like(SIDES, np.nan), axis=1)
    alone = Linear.fit(SIDES, GUILTY, ["x"], LinearSettings()).logits(SIDES)
    np.testing.assert_allclose(
        Linear.fit(rows, GUILTY, ["x", "y"], LinearSettings()).logits(rows), alone, atol=1e-3
    )


def test_a_code_is_a_name_and_not_a_quantity() -> None:
    """Calling the currencies and the formats by other numbers changes nothing."""
    other = np.array([2, 3, 0, 1, 4])  # new code of each one

    def renamed(codes: Ints) -> Ints:
        return other[codes]

    log = replace(
        LOG,
        currency_paid=renamed(LOG.currency_paid),
        currency_received=renamed(LOG.currency_received),
        payment_format=renamed(LOG.payment_format),
    )
    targets = LOG.between(END, END + DAY)
    logits = fitted(LOG).logits(LOG, targets)
    np.testing.assert_allclose(fitted(log).logits(log, targets), logits, atol=1e-6)
    unseen = replace(LOG, payment_format=np.full(len(LOG), 9))
    assert np.isfinite(fitted(LOG).logits(unseen, targets)).all()


def test_there_must_be_something_to_tell_apart() -> None:
    for guilty in (np.zeros(100, dtype=np.bool_), np.ones(100, dtype=np.bool_)):
        with pytest.raises(ValueError, match="both classes"):
            Linear.fit(SIDES, guilty, ["x"], LinearSettings())
