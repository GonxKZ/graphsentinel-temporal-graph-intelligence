"""Logistic regression on the columns of each transaction."""

from pathlib import Path
from typing import Self

from graphsentinel.contracts.detectors import DetectorSpec, TrainingWindow
from graphsentinel.contracts.timing import Moment
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.detectors._tabular import (
    Linear,
    LinearSettings,
    Saved,
    TransactionParams,
    TransactionTable,
    known_rows,
)


class TransactionLinearParams(TransactionParams):
    linear: LinearSettings = LinearSettings()


class TransactionLinear(TransactionTable[TransactionLinearParams, Linear]):
    """Nothing is left to chance here: every seed gives the same model."""

    def _learn(self, data: TransactionGraph, window: TrainingWindow, seed: int) -> Linear:
        settings = self._params.linear
        rows, illicit = known_rows(data, window, settings.licit_fraction, self._rows)
        return Linear.fit(rows, illicit, self._names(data), settings)

    @classmethod
    def load(cls, folder: Path) -> Self:
        saved = Saved[TransactionLinearParams].read(folder)
        return cls(saved.params, saved.timing, Linear.load(folder))


SPEC = DetectorSpec(
    world=TransactionGraph,
    params=TransactionLinearParams,
    quick=TransactionLinearParams(),
    moments=frozenset(Moment),
    build=TransactionLinear,
    load=TransactionLinear.load,
)
