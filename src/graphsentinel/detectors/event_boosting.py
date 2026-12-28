"""XGBoost on each operation and on the causal history of its two accounts."""

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated

import numpy as np
from pydantic import Field

from graphsentinel.contracts.arrays import Columns, Floats, Ints
from graphsentinel.contracts.detectors import DetectorSpec, FitReport, TrainingWindow
from graphsentinel.contracts.events import EventLog, Operation
from graphsentinel.contracts.history import HistoryView
from graphsentinel.contracts.timing import Moment, Strict, Timing
from graphsentinel.detectors._boosting import Trees, TreeSettings, sample
from graphsentinel.graph.columns import DAY, WEEK, HistoryColumns
from graphsentinel.graph.history import history_table


class EventBoostingParams(Strict):
    windows: tuple[Annotated[int, Field(gt=0)], ...] = Field(default=(DAY, WEEK), min_length=1)
    trees: TreeSettings = TreeSettings()


class _Saved(Strict):
    params: EventBoostingParams
    timing: Timing


class EventBoosting:
    def __init__(self, params: EventBoostingParams, timing: Timing, trees: Trees | None = None) -> None:
        self._params = params
        self._timing = timing
        self._columns = HistoryColumns(params.windows)
        self._trees = trees

    @property
    def _fitted(self) -> Trees:
        if self._trees is None:
            raise RuntimeError("the detector has not been fitted")
        return self._trees

    def fit(self, data: EventLog, window: TrainingWindow, *, seed: int) -> FitReport:
        started = time.perf_counter()
        targets, illicit = window.targets(data)
        settings = self._params.trees
        kept = sample(illicit, settings.licit_fraction, seed)  # before the history, which is the slow part
        rows = self._rows(data, targets[kept])
        self._trees = Trees.fit(rows, illicit[kept], self._columns.names, settings, seed)
        return FitReport(
            self._params.trees.trees,
            (),
            self._trees.leaves,
            time.perf_counter() - started,
        )

    def _rows(self, data: EventLog, targets: Ints) -> Columns:
        return history_table(data, targets, self._columns, self._timing.cuts(data.time[targets]))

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
        folder.mkdir(parents=True, exist_ok=True)
        self._fitted.save(folder / "trees.ubj")
        saved = _Saved(params=self._params, timing=self._timing)
        (folder / "detector.json").write_text(saved.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "EventBoosting":
        saved = _Saved.model_validate_json((folder / "detector.json").read_text(encoding="utf-8"))
        return cls(saved.params, saved.timing, Trees.load(folder / "trees.ubj"))


SPEC = DetectorSpec(
    world=EventLog,
    params=EventBoostingParams,
    quick=EventBoostingParams(trees=TreeSettings(trees=20, depth=4, threads=1)),
    moments=frozenset(Moment),
    build=EventBoosting,
    load=EventBoosting.load,
)
