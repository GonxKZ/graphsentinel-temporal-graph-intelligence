"""XGBoost on each operation and on the causal history of its two accounts."""

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Self

import numpy as np

from graphsentinel.contracts.arrays import Columns, Floats, Ints
from graphsentinel.contracts.detectors import DetectorSpec, FitReport, TrainingWindow
from graphsentinel.contracts.events import EventLog, Operation
from graphsentinel.contracts.history import HistoryView
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.detectors._boosting import Trees, TreeSettings
from graphsentinel.detectors._tabular import EventParams, Saved, known_rows
from graphsentinel.graph.cache import cached_history
from graphsentinel.graph.columns import HistoryColumns


class EventBoostingParams(EventParams):
    trees: TreeSettings = TreeSettings()


class EventBoosting:
    def __init__(self, params: EventBoostingParams, timing: Timing, trees: Trees | None = None) -> None:
        self._params = params
        self._timing = timing
        self._columns = HistoryColumns(params.windows, params.history)
        self._trees = trees

    @property
    def _fitted(self) -> Trees:
        if self._trees is None:
            raise RuntimeError("the detector has not been fitted")
        return self._trees

    def fit(self, data: EventLog, window: TrainingWindow, *, seed: int) -> FitReport:
        started, settings = time.perf_counter(), self._params.trees
        rows, illicit = known_rows(data, window, settings.licit_fraction, self._rows)
        self._trees = Trees.fit(rows, illicit, self._columns.names, settings, seed)
        return FitReport(self._trees.epochs, (), self._trees.parameters, time.perf_counter() - started)

    def _rows(self, data: EventLog, targets: Ints) -> Columns:
        return cached_history(data, targets, self._columns, self._timing.cuts(data.time[targets]))

    def logits(self, data: EventLog, targets: Ints) -> Floats:
        return self._fitted.logits(self._rows(data, targets))

    def _row(self, operation: Operation, view: HistoryView) -> Columns:
        return np.array([self._columns.row(operation, view)], dtype=np.float32)

    def logit(self, operation: Operation, view: HistoryView) -> float:
        return float(self._fitted.logits(self._row(operation, view))[0])

    def inputs(self, operation: Operation, view: HistoryView) -> Mapping[str, float]:
        return dict(zip(self._columns.names, self._row(operation, view)[0].tolist(), strict=True))

    def contributions(self, operation: Operation, view: HistoryView) -> Mapping[str, float]:
        return self._fitted.contributions(self._row(operation, view))[0]

    def save(self, folder: Path) -> None:
        Saved(params=self._params, timing=self._timing).write(folder)
        self._fitted.save(folder)

    @classmethod
    def load(cls, folder: Path) -> Self:
        saved = Saved[EventBoostingParams].read(folder)
        return cls(saved.params, saved.timing, Trees.load(folder, saved.params.trees.threads))


SPEC = DetectorSpec(
    world=EventLog,
    params=EventBoostingParams,
    quick=EventBoostingParams(trees=TreeSettings(trees=20, depth=4)),
    moments=frozenset(Moment),
    build=EventBoosting,
    load=EventBoosting.load,
)
