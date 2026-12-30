"""From which probability a target is reviewed."""

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from graphsentinel.evaluation.costs import capacity_threshold, cost_threshold, f1_threshold
from tests.unit.evaluation import reference


@pytest.mark.parametrize("ratio", [0.5, 5, 10, 50])
def test_from_the_threshold_on_reviewing_is_the_cheapest(ratio: float) -> None:
    probability = np.linspace(0, 1, 1002)
    useless_review, missed = 1 - probability, ratio * probability  # expected cost of each decision
    np.testing.assert_array_equal(probability >= cost_threshold(ratio), useless_review <= missed)


@settings(deadline=None)
@given(st.data())
def test_the_threshold_by_capacity_is_the_lowest_that_no_day_exceeds(data: st.DataObject) -> None:
    size = data.draw(st.integers(1, 40))
    probability = data.draw(arrays(np.int64, size, elements=st.integers(0, 10))) / 10
    day = data.draw(arrays(np.int64, size, elements=st.integers(0, 2)))
    capacity = data.draw(st.integers(0, 12))
    threshold = capacity_threshold(probability, day, capacity)

    def busiest(limit: float) -> int:
        return max(int((probability[day == one] >= limit).sum()) for one in np.unique(day))

    assert busiest(threshold) <= capacity
    if threshold > 0:
        assert busiest(np.nextafter(threshold, -1)) > capacity


@settings(deadline=None)
@given(st.data())
def test_no_other_threshold_would_have_given_a_better_f1(data: st.DataObject) -> None:
    size = data.draw(st.integers(1, 30))
    score = data.draw(arrays(np.int64, size, elements=st.integers(-4, 4))) / 2
    illicit = data.draw(arrays(np.bool_, size))
    assume(illicit.any())
    chosen = f1_threshold(score, illicit)
    best = max(reference.f1(illicit, score >= one, "binary") for one in np.unique(score))
    assert reference.f1(illicit, score >= chosen, "binary") == pytest.approx(best)
