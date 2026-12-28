"""An unknown class never becomes a number, and a class only counts from the instant it was known."""

import numpy as np
import pytest

from graphsentinel.contracts.labels import Labels

EVERY = np.arange(4)


def labels() -> Labels:
    return Labels.from_optional([True, None, False, True], np.array([10, 20, 30, 40]))


def test_an_unknown_class_is_never_selected() -> None:
    kept, illicit = labels().select(EVERY)
    assert kept.tolist() == [0, 2, 3]
    assert illicit.tolist() == [True, False, True]


def test_a_class_counts_strictly_after_the_instant_it_was_known() -> None:
    assert labels().known(before=30).tolist() == [True, False, False, False]
    assert labels().select(EVERY, before=31)[0].tolist() == [0, 2]


def test_the_value_behind_a_hidden_class_cannot_be_read() -> None:
    hidden = np.array([True, False, True, False])
    ones, zeros = (Labels.from_optional([value] * 4, EVERY).hide(hidden) for value in (True, False))
    assert ones.select(EVERY)[0].tolist() == zeros.select(EVERY)[0].tolist() == [1, 3]


def test_each_class_travels_with_its_instant() -> None:
    kept, illicit = labels().take(np.array([3, 1, 0])).select(np.arange(3), before=20)
    assert (kept.tolist(), illicit.tolist()) == ([2], [True])


def test_the_mistake_made_on_purpose_only_changes_the_unknown_ones() -> None:
    wrong = labels().unknown_as_licit(np.zeros(4, dtype=np.int64))
    kept, illicit = wrong.select(EVERY)
    assert kept.tolist() == [0, 1, 2, 3]
    assert illicit.tolist() == [True, False, False, True]


def test_every_class_needs_an_instant() -> None:
    with pytest.raises(ValueError, match="instant"):
        Labels.from_optional([True], np.array([10, 20]))
