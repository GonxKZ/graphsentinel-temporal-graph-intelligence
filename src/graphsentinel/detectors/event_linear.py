"""Logistic regression on each operation and on the causal history of its two accounts."""

from pathlib import Path
from typing import Self

from graphsentinel.contracts.detectors import DetectorSpec, TrainingWindow
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.timing import Moment
from graphsentinel.detectors._tabular import (
    EventParams,
    EventTable,
    Linear,
    LinearSettings,
    Saved,
    known_rows,
)
from graphsentinel.graph.columns import CODES


class EventLinearParams(EventParams):
    linear: LinearSettings = LinearSettings()


class EventLinear(EventTable[EventLinearParams, Linear]):
    """Nothing is left to chance here: every seed gives the same model."""

    def _learn(self, data: EventLog, window: TrainingWindow, seed: int) -> Linear:
        settings = self._params.linear
        rows, illicit = known_rows(data, window, settings.licit_fraction, self._rows)
        return Linear.fit(rows, illicit, self._names(data), settings, CODES)

    @classmethod
    def load(cls, folder: Path) -> Self:
        saved = Saved[EventLinearParams].read(folder)
        return cls(saved.params, saved.timing, Linear.load(folder))


SPEC = DetectorSpec(
    world=EventLog,
    params=EventLinearParams,
    quick=EventLinearParams(),
    moments=frozenset(Moment),
    build=EventLinear,
    load=EventLinear.load,
)
