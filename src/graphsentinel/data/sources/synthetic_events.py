"""Operations between accounts, generated here."""

from collections.abc import Iterator
from pathlib import Path
from typing import Final

from graphsentinel.contracts.datasets import DatasetSpec, LoadOptions, Publication
from graphsentinel.contracts.events import EventLog, RawOperations, Truth
from graphsentinel.contracts.timing import Period
from graphsentinel.data.synthetic import DAY, START, raw_operations, synthetic_events

SEED: Final = 9  # the first one that gives ten known illicit operations, or more, to every window


def _load(_: LoadOptions) -> EventLog:
    return synthetic_events(SEED).log


def _truth(_: Path) -> Truth:
    return synthetic_events(SEED).truth


def _raw(_: Path, until: int) -> Iterator[RawOperations]:
    data = synthetic_events(SEED)
    chosen = data.log.between(START, until)
    for start in range(0, len(chosen), 5000):
        yield raw_operations(data, chosen[start : start + 5000])


def _days(*day: int) -> Period:
    first, end, start, last = (START + DAY * value for value in day)
    return Period(train_start=first, train_end=end, score_start=start, score_end=last)


SOURCE = DatasetSpec(
    world=EventLog,
    load=_load,
    validation=(_days(1, 5, 5, 6), _days(1, 6, 6, 7)),
    test=(_days(1, 7, 7, 10),),
    publication=Publication(licence="MIT", rows=True, weights=True),
    truth=_truth,
    raw=_raw,
    synthetic=True,
)
