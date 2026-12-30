"""Isolation forest on the columns of each transaction: it points at what is rare, and reads no class."""

from pathlib import Path
from typing import Self

from graphsentinel.contracts.detectors import DetectorSpec, TrainingWindow
from graphsentinel.contracts.timing import Moment
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.detectors._tabular import (
    Isolation,
    IsolationSettings,
    Saved,
    TransactionParams,
    TransactionTable,
    sample,
)


class TransactionIsolationParams(TransactionParams):
    isolation: IsolationSettings = IsolationSettings()


class TransactionIsolation(TransactionTable[TransactionIsolationParams, Isolation]):
    def _learn(self, data: TransactionGraph, window: TrainingWindow, seed: int) -> Isolation:
        settings = self._params.isolation
        rows = self._rows(data, sample(data, window, settings.fraction))
        return Isolation.fit(rows, self._names(data), settings, seed)

    @classmethod
    def load(cls, folder: Path) -> Self:
        saved = Saved[TransactionIsolationParams].read(folder)
        return cls(saved.params, saved.timing, Isolation.load(folder))


SPEC = DetectorSpec(
    world=TransactionGraph,
    params=TransactionIsolationParams,
    quick=TransactionIsolationParams(isolation=IsolationSettings(trees=20)),
    moments=frozenset(Moment),
    build=TransactionIsolation,
    load=TransactionIsolation.load,
)
