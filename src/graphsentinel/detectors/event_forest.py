"""Random forest on each operation and on the causal history of its two accounts."""

from pathlib import Path
from typing import Self

from graphsentinel.contracts.detectors import DetectorSpec, TrainingWindow
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.timing import Moment
from graphsentinel.detectors._tabular import (
    EventParams,
    EventTable,
    ForestSettings,
    RandomForest,
    Saved,
    known_rows,
)


class EventForestParams(EventParams):
    forest: ForestSettings = ForestSettings()


class EventForest(EventTable[EventForestParams, RandomForest]):
    def _learn(self, data: EventLog, window: TrainingWindow, seed: int) -> RandomForest:
        settings = self._params.forest
        rows, illicit = known_rows(data, window, settings.licit_fraction, self._rows)
        return RandomForest.fit(rows, illicit, self._names(data), settings, seed)

    @classmethod
    def load(cls, folder: Path) -> Self:
        saved = Saved[EventForestParams].read(folder)
        return cls(saved.params, saved.timing, RandomForest.load(folder))


SPEC = DetectorSpec(
    world=EventLog,
    params=EventForestParams,
    quick=EventForestParams(forest=ForestSettings(trees=20, min_leaf=5)),
    moments=frozenset(Moment),
    build=EventForest,
    load=EventForest.load,
)
