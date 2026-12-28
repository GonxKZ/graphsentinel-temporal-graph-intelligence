"""XGBoost on the columns of each transaction and, if asked, on the means of its neighbours."""

import time
from pathlib import Path

import numpy as np
from pydantic import Field
from scipy import sparse

from graphsentinel.contracts.arrays import Columns, Floats, Ints
from graphsentinel.contracts.detectors import DetectorSpec, FitReport, TrainingWindow
from graphsentinel.contracts.timing import Moment, Strict, Timing
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.detectors._boosting import Trees, TreeSettings, sample


class TransactionBoostingParams(Strict):
    hops: int = Field(default=2, ge=0, le=3)  # 0 leaves the graph out
    trees: TreeSettings = TreeSettings()


class _Saved(Strict):
    params: TransactionBoostingParams
    timing: Timing


def neighbour_means(graph: TransactionGraph, moment: Moment, hops: int) -> Columns:
    """Append how many neighbours each transaction has and the mean of their columns, hop after hop.

    Without neighbours there is no mean, and it counts as zero in the mean of the next hop.
    """
    ones = np.ones(len(graph.spent), dtype=np.float32)
    reach = sparse.csr_array((ones, (graph.spender, graph.spent)), shape=(len(graph), len(graph)))
    if moment is Moment.CLOSE:
        reach = (reach + reach.T).tocsr()
    degree = np.asarray(reach.sum(axis=1), dtype=np.float32)
    found, last = [graph.columns, degree[:, None]], graph.columns
    for _ in range(hops):
        last = np.asarray(reach @ np.nan_to_num(last), dtype=np.float32) / np.maximum(degree, 1)[:, None]
        found.append(np.where(degree[:, None] > 0, last, np.nan).astype(np.float32))
    return np.concatenate(found if hops else found[:1], axis=1)


class TransactionBoosting:
    def __init__(
        self,
        params: TransactionBoostingParams,
        timing: Timing,
        trees: Trees | None = None,
    ) -> None:
        self._params = params
        self._timing = timing
        self._trees = trees

    @property
    def _fitted(self) -> Trees:
        if self._trees is None:
            raise RuntimeError("the detector has not been fitted")
        return self._trees

    def _names(self, graph: TransactionGraph) -> list[str]:
        hops = range(1, self._params.hops + 1)
        means = [f"hop{hop}_{name}" for hop in hops for name in graph.names]
        return [*graph.names, *(["neighbours", *means] if means else [])]

    def _rows(self, graph: TransactionGraph, targets: Ints) -> Columns:
        return neighbour_means(graph, self._timing.moment, self._params.hops)[targets]

    def fit(self, data: TransactionGraph, window: TrainingWindow, *, seed: int) -> FitReport:
        started = time.perf_counter()
        targets, illicit = window.targets(data)
        settings = self._params.trees
        kept = sample(illicit, settings.licit_fraction, seed)
        rows = self._rows(data, targets[kept])
        self._trees = Trees.fit(rows, illicit[kept], self._names(data), settings, seed)
        return FitReport(
            self._params.trees.trees,
            (),
            self._trees.leaves,
            time.perf_counter() - started,
        )

    def logits(self, data: TransactionGraph, targets: Ints) -> Floats:
        return self._fitted.logits(self._rows(data, targets))

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self._fitted.save(folder / "trees.ubj")
        saved = _Saved(params=self._params, timing=self._timing)
        (folder / "detector.json").write_text(saved.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "TransactionBoosting":
        saved = _Saved.model_validate_json((folder / "detector.json").read_text(encoding="utf-8"))
        return cls(saved.params, saved.timing, Trees.load(folder / "trees.ubj"))


SPEC = DetectorSpec(
    world=TransactionGraph,
    params=TransactionBoostingParams,
    quick=TransactionBoostingParams(trees=TreeSettings(trees=20, depth=4, threads=1)),
    moments=frozenset(Moment),
    build=TransactionBoosting,
    load=TransactionBoosting.load,
)
