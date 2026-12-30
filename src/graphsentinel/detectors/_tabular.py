"""Shared by the detectors that read a table with one row for each target."""

import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Annotated, Any, Final, Protocol, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field, model_validator

from graphsentinel.contracts.arrays import Columns, Floats, Ints, Mask
from graphsentinel.contracts.datasets import World
from graphsentinel.contracts.detectors import FitReport, TrainingWindow
from graphsentinel.contracts.events import EventLog
from graphsentinel.contracts.timing import Strict, Timing
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.errors import UserError
from graphsentinel.graph.cache import cached_history
from graphsentinel.graph.columns import DAY, WEEK, HistoryColumns

type Fraction = Annotated[float, Field(gt=0, le=1)]
type Count = Annotated[int, Field(ge=1)]

DRAW: Final = 0  # seed of the draw, the same for everybody
BATCH: Final = 100_000  # rows that a regression prepares at once
# Slope of the mean loss at which a regression stops. With a rare class the slope is small from the start.
TOLERANCE: Final = 1e-8


def sample(data: World, window: TrainingWindow, fraction: float) -> Ints:
    """Return that part of the targets of the window, whether or not their class is known.

    Neither the seed of a model nor any class decides the draw: every seed, every model and every delay
    of the classes ask for the same rows, which are what takes time.
    """
    targets = data.between(window.loss_start, window.loss_end)
    return targets[np.random.default_rng(DRAW).random(len(targets)) < fraction]


def known_rows[W: World](
    data: W, window: TrainingWindow, licit_fraction: float, rows: Callable[[W, Ints], Columns]
) -> tuple[Columns, Mask]:
    """Return what a model learns from, and its classes: every known illicit target and part of the others.

    The targets are drawn before asking for their rows. The illicit ones that the draw left out are
    asked for apart: they are few, and they change with what was known by then.
    """
    known, illicit = window.targets(data)
    chosen = sample(data, window, licit_fraction)
    drawn = np.isin(known, chosen, assume_unique=True)
    left_out = illicit & ~drawn
    found = rows(data, chosen)[np.isin(chosen, known, assume_unique=True)]
    if left_out.any():
        found = np.concatenate([found, rows(data, known[left_out])])
    return found, np.concatenate([illicit[drawn], illicit[left_out]])


def demand_both_classes(illicit: Mask) -> None:
    if illicit.all() or not illicit.any():
        raise ValueError("there is nothing to learn without known targets of both classes")


class Model(Protocol):
    """What has been learnt from a table."""

    @property
    def names(self) -> tuple[str, ...]: ...

    @property
    def epochs(self) -> int:
        """Return how many trees it has, or how many steps it took."""
        ...

    @property
    def parameters(self) -> int:
        """Return how many leaves or weights it has."""
        ...

    def logits(self, rows: Columns) -> Floats: ...

    def save(self, folder: Path) -> None: ...


@dataclass(frozen=True, slots=True)
class _Arrays:
    """A model made of arrays. Its file holds nothing else, so opening it never runs anything."""

    columns: NDArray[np.str_]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.columns.tolist())

    def save(self, folder: Path) -> None:
        with (folder / "model.npz").open("wb") as file:
            np.savez(file, allow_pickle=False, **{one.name: getattr(self, one.name) for one in fields(self)})

    @classmethod
    def load(cls, folder: Path) -> Self:
        with np.load(folder / "model.npz", allow_pickle=False) as arrays:
            return cls(**arrays)


class LinearSettings(Strict):
    l2: float = Field(default=1, gt=0)
    licit_fraction: Fraction = 1  # of the licit targets; the logits are corrected


@dataclass(frozen=True, slots=True)
class Linear(_Arrays):
    """A logistic regression, with what it needs to read the columns as it did when it learnt.

    A quantity z, in deviations from its mean, enters as sign(z)·ln(1 + |z|), and as zero when it is
    missing. Whether it was missing enters apart, and so does each code that a column may hold.
    """

    quantity: Ints  # position of each one
    mean: Floats
    deviation: Floats
    gap: Ints  # positions of those that were missing at some time
    coded: Ints  # position of the column of each code
    code: Columns
    weight: Floats
    bias: Floats
    steps: Ints

    @classmethod
    def fit(
        cls,
        rows: Columns,
        illicit: Mask,
        names: Sequence[str],
        settings: LinearSettings,
        codes: Collection[str] = (),
    ) -> Self:
        """Fit on rows that `known_rows` has chosen. The columns called `codes` hold names, not quantities."""
        from sklearn.linear_model import LogisticRegression  # pyright: ignore[reportMissingTypeStubs]

        demand_both_classes(illicit)
        quantity = np.array([place for place, name in enumerate(names) if name not in codes], dtype=np.int64)
        values, there = rows[:, quantity].astype(np.float64), ~np.isnan(rows[:, quantity])
        count = np.maximum(there.sum(axis=0), 1)
        mean = np.where(there, values, 0).sum(axis=0) / count
        deviation = np.sqrt((np.where(there, values - mean, 0) ** 2).sum(axis=0) / count)
        found = [
            (place, code)
            for place, name in enumerate(names)
            if name in codes
            for code in np.unique(rows[:, place]).tolist()
        ]
        line = cls(
            columns=np.array(names),
            quantity=quantity,
            mean=mean,
            deviation=np.where(deviation > 0, deviation, 1),
            gap=quantity[~there.all(axis=0)],
            coded=np.array([place for place, _ in found], dtype=np.int64),
            code=np.array([code for _, code in found], dtype=np.float32),
            weight=np.empty(0),
            bias=np.zeros(1),
            steps=np.zeros(1, dtype=np.int64),
        )
        model: Any = LogisticRegression(alpha=settings.l2, solver="newton-cholesky", tol=TOLERANCE)
        model.fit(line._read(rows), illicit)
        bias = model.intercept_ + math.log(settings.licit_fraction)
        return replace(line, weight=model.coef_[0], bias=bias, steps=model.n_iter_.astype(np.int64))

    @property
    def epochs(self) -> int:
        return int(self.steps[0])

    @property
    def parameters(self) -> int:
        return len(self.weight) + 1

    def _read(self, rows: Columns) -> Floats:
        z = (rows[:, self.quantity] - self.mean) / self.deviation
        folded = np.nan_to_num(np.sign(z) * np.log1p(np.abs(z)))
        return np.concatenate([folded, np.isnan(rows[:, self.gap]), rows[:, self.coded] == self.code], axis=1)

    def logits(self, rows: Columns) -> Floats:
        parts = [rows[start : start + BATCH] for start in range(0, max(len(rows), 1), BATCH)]
        return np.concatenate([self._read(part) @ self.weight for part in parts]) + self.bias


@dataclass(frozen=True, slots=True)
class _Forest(_Arrays):
    """Trees as arrays, one behind another. The kinds of forest differ only in what a leaf is worth."""

    root: Ints  # where each tree begins
    feature: Ints
    threshold: Floats
    left: Ints  # -1 in a leaf
    right: Ints
    null_left: Mask  # to which side a node sends a null
    value: Floats

    @classmethod
    def _grown(
        cls, estimators: Sequence[Any], names: Sequence[str], value: Callable[[Any], Floats], **others: Floats
    ) -> Self:
        """Take the trees out of scikit-learn."""
        trees = [one.tree_ for one in estimators]
        sizes = [tree.node_count for tree in trees]
        root = np.cumsum([0, *sizes[:-1]])

        def joined(what: str) -> NDArray[Any]:
            return np.concatenate([getattr(tree, what) for tree in trees])

        def children(side: str) -> Ints:
            place = joined(side)
            return np.where(place < 0, -1, place + np.repeat(root, sizes))

        return cls(
            columns=np.array(names),
            root=root,
            feature=joined("feature"),
            threshold=joined("threshold"),
            left=children("children_left"),
            right=children("children_right"),
            null_left=joined("missing_go_to_left") != 0,
            value=np.concatenate([value(tree) for tree in trees]),
            **others,
        )

    @property
    def epochs(self) -> int:
        return len(self.root)

    @property
    def parameters(self) -> int:
        return int((self.left < 0).sum())

    def mean(self, rows: Columns) -> Floats:
        """Average over the trees what the leaf of each row is worth."""
        columns, total = np.asfortranarray(rows), np.zeros(len(rows))
        for root in self.root:
            waiting = [(root, np.arange(len(rows)))]
            while waiting:
                node, here = waiting.pop()
                if self.left[node] < 0:
                    total[here] += self.value[node]
                    continue
                value = columns[here, self.feature[node]]
                goes_left = value <= self.threshold[node]
                if self.null_left[node]:
                    goes_left |= np.isnan(value)
                both = ((self.left[node], here[goes_left]), (self.right[node], here[~goes_left]))
                waiting += [(child, some) for child, some in both if len(some)]
        return total / len(self.root)


class ForestSettings(Strict):
    trees: Count = 100
    depth: Count | None = None  # if absent, until each leaf has a single class
    min_leaf: Count = 1
    row_share: Fraction = 1  # drawn for each tree, with replacement
    split_columns: Count | None = None  # looked at in each split; if absent, the square root of them all
    licit_fraction: Fraction = 1  # of the licit targets; the logits are corrected
    threads: Count = 1


@dataclass(frozen=True, slots=True)
class RandomForest(_Forest):
    """A leaf is worth its share of illicit targets."""

    share: Floats  # of illicit targets among all that it learnt from
    correction: Floats

    @classmethod
    def fit(
        cls, rows: Columns, illicit: Mask, names: Sequence[str], settings: ForestSettings, seed: int
    ) -> Self:
        """Fit on rows that `known_rows` has chosen, and keep their fraction to correct the logits."""
        from sklearn.ensemble import RandomForestClassifier  # pyright: ignore[reportMissingTypeStubs]

        demand_both_classes(illicit)
        options: dict[str, Any] = {
            "n_estimators": settings.trees,
            "max_depth": settings.depth,
            "min_samples_leaf": settings.min_leaf,
            "max_samples": float(settings.row_share),  # a whole number would be a count of rows
            "max_features": settings.split_columns or "sqrt",
            "n_jobs": settings.threads,
            "random_state": seed,
        }
        model: Any = RandomForestClassifier(**options)
        model.fit(rows, illicit)
        return cls._grown(
            model.estimators_,
            names,
            lambda tree: tree.value[:, 0, 1],
            share=np.array([illicit.mean()]),
            correction=np.array([math.log(settings.licit_fraction)]),
        )

    def logits(self, rows: Columns) -> Floats:
        """Add a tree that only knows the share of illicit targets.

        A unanimous forest is then not infinitely sure, and the mean of its probabilities does not move.
        """
        votes = len(self.root) * self.mean(rows) + self.share
        return np.log(votes / (len(self.root) + 1 - votes)) + self.correction


class IsolationSettings(Strict):
    trees: Count = 100
    rows_per_tree: int = Field(default=256, ge=2)
    fraction: Fraction = 1  # of the targets, whatever their class
    threads: Count = 1


@dataclass(frozen=True, slots=True)
class Isolation(_Forest):
    """An isolation forest: a leaf is worth how many random cuts it takes to be alone there."""

    usual: Floats  # what they are on average for a row like any other

    @classmethod
    def fit(cls, rows: Columns, names: Sequence[str], settings: IsolationSettings, seed: int) -> Self:
        from sklearn.ensemble import IsolationForest  # pyright: ignore[reportMissingTypeStubs]

        if len(rows) < 2:
            raise ValueError("isolating a row takes at least two of them")
        size = min(settings.rows_per_tree, len(rows))
        options: dict[str, Any] = {
            "n_estimators": settings.trees,
            "max_samples": size,
            "n_jobs": settings.threads,
            "random_state": seed,
        }
        model: Any = IsolationForest(**options)
        model.fit(rows)

        def cuts(tree: Any) -> Floats:
            return tree.compute_node_depths() - 1.0 + _cuts_to_isolate(tree.n_node_samples)

        return cls._grown(model.estimators_, names, cuts, usual=_cuts_to_isolate(np.array([size])))

    def logits(self, rows: Columns) -> Floats:
        """Return ln(s / (1 - s)), with s = 2^(-cuts / usual) the score of the original article."""
        return -np.log(np.expm1(math.log(2) * self.mean(rows) / self.usual))


def _cuts_to_isolate(rows: Ints) -> Floats:
    """Return how many random cuts it takes on average to isolate one of so many rows."""
    several = np.maximum(rows, 2).astype(np.float64)
    harmonic = np.where(rows > 2, np.log(np.maximum(several - 1, 1)) + np.euler_gamma, 1)
    return np.where(rows > 1, 2 * harmonic - 2 * (several - 1) / several, 0)


class Saved[P: BaseModel](Strict):
    """What a detector needs, besides its model, to be the same again."""

    params: P
    timing: Timing

    def write(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "detector.json").write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def read(cls, folder: Path) -> Self:
        return cls.model_validate_json((folder / "detector.json").read_text(encoding="utf-8"))


class TableDetector[W: World, P: BaseModel, M: Model](ABC):
    """Reads a row for each target and gives it to a model. Each world says which rows."""

    def __init__(self, params: P, timing: Timing, model: M | None = None) -> None:
        self._params = params
        self._timing = timing
        self._model = model

    @property
    def _fitted(self) -> M:
        if self._model is None:
            raise RuntimeError("the detector has not been fitted")
        return self._model

    @abstractmethod
    def _names(self, data: W) -> tuple[str, ...]: ...

    @abstractmethod
    def _rows(self, data: W, targets: Ints) -> Columns: ...

    @abstractmethod
    def _learn(self, data: W, window: TrainingWindow, seed: int) -> M: ...

    def fit(self, data: W, window: TrainingWindow, *, seed: int) -> FitReport:
        started = time.perf_counter()
        self._model = self._learn(data, window, seed)
        return FitReport(self._fitted.epochs, (), self._fitted.parameters, time.perf_counter() - started)

    def logits(self, data: W, targets: Ints) -> Floats:
        names, learnt = self._names(data), self._fitted.names
        if names != learnt:
            raise ValueError(f"it learnt from {', '.join(learnt)}, and these are {', '.join(names)}")
        return self._fitted.logits(self._rows(data, targets))

    def save(self, folder: Path) -> None:
        Saved(params=self._params, timing=self._timing).write(folder)
        self._fitted.save(folder)


class EventParams(Strict):
    """The columns that a detector of operations reads."""

    windows: tuple[int, ...] = (DAY, WEEK)  # minutes
    history: bool = True  # without it, only what the operation says about itself

    @model_validator(mode="after")
    def _possible(self) -> Self:
        HistoryColumns(self.windows, self.history)  # it says what is wrong with them
        return self


class EventTable[P: EventParams, M: Model](TableDetector[EventLog, P, M]):
    """Each operation with the history of its two accounts."""

    def __init__(self, params: P, timing: Timing, model: M | None = None) -> None:
        super().__init__(params, timing, model)
        self._columns = HistoryColumns(params.windows, params.history)

    def _names(self, data: EventLog) -> tuple[str, ...]:
        return self._columns.names

    def _rows(self, data: EventLog, targets: Ints) -> Columns:
        return cached_history(data, targets, self._columns, self._timing.cuts(data.time[targets]))


class TransactionParams(Strict):
    """The columns that a detector of transactions reads."""

    without: tuple[str, ...] = ()  # names of those left out


class TransactionTable[P: TransactionParams, M: Model](TableDetector[TransactionGraph, P, M]):
    """Each transaction by itself."""

    def __init__(self, params: P, timing: Timing, model: M | None = None) -> None:
        if timing.delay or timing.snapshot > 1:
            raise UserError(
                "a transaction is scored with its own step and nothing else, "
                "so a delay or a snapshot would do nothing"
            )
        super().__init__(params, timing, model)

    def _seen(self, data: TransactionGraph) -> TransactionGraph:
        """Return the graph without the columns that are left out."""
        without = self._params.without
        if not without:
            return data
        if unknown := set(without) - set(data.names):
            raise UserError(f"there is no column called {', '.join(sorted(unknown))}")
        kept = [place for place, name in enumerate(data.names) if name not in without]
        return replace(data, columns=data.columns[:, kept], names=tuple(data.names[place] for place in kept))

    def _names(self, data: TransactionGraph) -> tuple[str, ...]:
        return self._seen(data).names

    def _rows(self, data: TransactionGraph, targets: Ints) -> Columns:
        return self._seen(data).columns[targets]
