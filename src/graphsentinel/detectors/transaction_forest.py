"""Random forest on the columns of each transaction."""

from pathlib import Path
from typing import Self

from graphsentinel.contracts.detectors import DetectorSpec, TrainingWindow
from graphsentinel.contracts.timing import Moment
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.detectors._tabular import (
    ForestSettings,
    RandomForest,
    Saved,
    TransactionParams,
    TransactionTable,
    known_rows,
)


class TransactionForestParams(TransactionParams):
    forest: ForestSettings = ForestSettings()


class TransactionForest(TransactionTable[TransactionForestParams, RandomForest]):
    def _learn(self, data: TransactionGraph, window: TrainingWindow, seed: int) -> RandomForest:
        settings = self._params.forest
        rows, illicit = known_rows(data, window, settings.licit_fraction, self._rows)
        return RandomForest.fit(rows, illicit, self._names(data), settings, seed)

    @classmethod
    def load(cls, folder: Path) -> Self:
        saved = Saved[TransactionForestParams].read(folder)
        return cls(saved.params, saved.timing, RandomForest.load(folder))


SPEC = DetectorSpec(
    world=TransactionGraph,
    params=TransactionForestParams,
    quick=TransactionForestParams(forest=ForestSettings(trees=20, min_leaf=5)),
    moments=frozenset(Moment),
    build=TransactionForest,
    load=TransactionForest.load,
)
