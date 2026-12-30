"""XGBoost on the columns of each transaction and, if asked, on the means of its neighbours."""

from pathlib import Path
from typing import Self

from pydantic import Field

from graphsentinel.contracts.arrays import Columns, Ints
from graphsentinel.contracts.detectors import DetectorSpec, TrainingWindow
from graphsentinel.contracts.timing import Moment
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.detectors._boosting import Trees, TreeSettings
from graphsentinel.detectors._tabular import Saved, TransactionParams, TransactionTable, known_rows
from graphsentinel.graph.neighbours import neighbour_means, neighbour_names


class TransactionBoostingParams(TransactionParams):
    hops: int = Field(default=2, ge=0, le=3)  # 0 leaves the graph out
    trees: TreeSettings = TreeSettings()


class TransactionBoosting(TransactionTable[TransactionBoostingParams, Trees]):
    def _names(self, data: TransactionGraph) -> tuple[str, ...]:
        return neighbour_names(super()._names(data), self._params.hops)

    def _rows(self, data: TransactionGraph, targets: Ints) -> Columns:
        return neighbour_means(self._seen(data), self._timing.moment, self._params.hops)[targets]

    def _learn(self, data: TransactionGraph, window: TrainingWindow, seed: int) -> Trees:
        settings = self._params.trees
        rows, illicit = known_rows(data, window, settings.licit_fraction, self._rows)
        return Trees.fit(rows, illicit, self._names(data), settings, seed)

    @classmethod
    def load(cls, folder: Path) -> Self:
        saved = Saved[TransactionBoostingParams].read(folder)
        return cls(saved.params, saved.timing, Trees.load(folder, saved.params.trees.threads))


SPEC = DetectorSpec(
    world=TransactionGraph,
    params=TransactionBoostingParams,
    quick=TransactionBoostingParams(trees=TreeSettings(trees=20, depth=4)),
    moments=frozenset(Moment),
    build=TransactionBoosting,
    load=TransactionBoosting.load,
)
