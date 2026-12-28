"""The order of the rows comes from what they say, and it is the same on every machine."""

import numpy as np

from graphsentinel.data.order import fingerprints


def test_the_fingerprints_are_the_ones_that_name_the_published_events() -> None:
    # A release, a run and the store name an event by its position. Another fingerprint would move them all.
    assert fingerprints(["27699860 1 A 2 B", ""]).tolist() == [540223219512459353, 6976149707631050989]


def test_they_fit_in_a_signed_integer_and_are_never_negative() -> None:
    found = fingerprints(str(number) for number in range(10_000))
    assert found.dtype == np.int64
    assert found.min() >= 0
    assert found.max() > 2**62  # none of the 63 bits is wasted
    assert len(np.unique(found)) == 10_000


def test_no_rows_have_no_fingerprints() -> None:
    assert fingerprints([]).tolist() == []
