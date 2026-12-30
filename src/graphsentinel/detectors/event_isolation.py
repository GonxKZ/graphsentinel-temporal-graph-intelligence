"""Isolation forest on each operation and its history: it points at what is rare, and reads no class."""

from pathlib import Path
from typing import Self

from graphsentinel.contracts.detectors import DetectorSpec, TrainingWindow
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.timing import Moment
from graphsentinel.detectors._tabular import (
    EventParams,
    EventTable,
    Isolation,
    IsolationSettings,
    Saved,
    sample,
)


class EventIsolationParams(EventParams):
    isolation: IsolationSettings = IsolationSettings()


class EventIsolation(EventTable[EventIsolationParams, Isolation]):
    def _learn(self, data: EventLog, window: TrainingWindow, seed: int) -> Isolation:
        settings = self._params.isolation
        rows = self._rows(data, sample(data, window, settings.fraction))
        return Isolation.fit(rows, self._names(data), settings, seed)

    @classmethod
    def load(cls, folder: Path) -> Self:
        saved = Saved[EventIsolationParams].read(folder)
        return cls(saved.params, saved.timing, Isolation.load(folder))


SPEC = DetectorSpec(
    world=EventLog,
    params=EventIsolationParams,
    quick=EventIsolationParams(isolation=IsolationSettings(trees=20)),
    moments=frozenset(Moment),
    build=EventIsolation,
    load=EventIsolation.load,
)
