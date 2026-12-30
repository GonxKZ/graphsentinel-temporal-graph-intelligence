"""Small sets of scored operations, with ties, transfers from an account to itself and repeated risks."""

import numpy as np
from hypothesis import strategies as st

from graphsentinel.contracts.signals import ScoredEvents

ACCOUNTS = 7


def scored(*rows: tuple[int, int, int, int, float]) -> ScoredEvents:
    """Each row: minute, payer, payee, cents and probability."""
    minute, payer, payee, cents = np.array([row[:4] for row in rows], dtype=np.int64).reshape(-1, 4).T
    probability = np.array([row[4] for row in rows], dtype=np.float64)
    return ScoredEvents(np.arange(len(rows)) + 10, minute, payer, payee, cents, probability)


@st.composite
def scored_events(draw: st.DrawFn, *, most: int = 30) -> ScoredEvents:
    account = st.integers(0, ACCOUNTS - 1)
    row = st.tuples(
        st.integers(0, 50),
        account,
        account,
        st.sampled_from([-1, 0, 5, 10**12]),
        st.sampled_from([0.0, 0.01, 0.3, 1.0]) | st.floats(0, 1),
    )
    return scored(*sorted(draw(st.lists(row, max_size=most)), key=lambda one: one[0]))
