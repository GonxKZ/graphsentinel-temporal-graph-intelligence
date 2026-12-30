"""Tiny logs drawn by Hypothesis: repeated minutes, accounts without a past and transfers to oneself."""

import numpy as np
from hypothesis import strategies as st

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.events import EventLog, Vocabulary
from graphsentinel.contracts.labels import Labels
from graphsentinel.contracts.timing import Moment, Timing

TIMINGS = st.one_of(
    st.builds(Timing, snapshot=st.integers(1, 20)),
    st.builds(Timing, moment=st.just(Moment.CLOSE), delay=st.integers(0, 40)),
)


@st.composite
def tiny_logs(draw: st.DrawFn, *, ties: bool = True, largest: int = 25) -> EventLog:
    """Return up to 25 events in 30 minutes among 6 accounts, some of which never appear."""
    minutes = draw(st.lists(st.integers(0, 30), min_size=1, max_size=largest, unique=not ties))
    events, start = len(minutes), draw(st.sampled_from([0, 7, 28_333_440]))

    def ints(values: st.SearchStrategy[int]) -> Ints:
        return np.array(draw(st.lists(values, min_size=events, max_size=events)), dtype=np.int64)

    time = np.sort(np.array(minutes, dtype=np.int64)) + start
    return EventLog(
        time=time,
        payer=ints(st.integers(0, 4)),
        payee=ints(st.integers(0, 4)),
        usd_cents=ints(st.one_of(st.just(-1), st.integers(0, 10**12))),
        currency_paid=ints(st.integers(0, 3)),
        currency_received=ints(st.integers(0, 3)),
        payment_format=ints(st.integers(0, 3)),
        labels=Labels.from_optional([None] * events, time),
        accounts=6,
        vocabulary=Vocabulary(currencies=(), payment_formats=()),
    )
