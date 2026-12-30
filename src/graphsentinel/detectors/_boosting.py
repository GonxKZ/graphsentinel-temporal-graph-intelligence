"""Shared by the detectors built on XGBoost."""

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Self

import numpy as np
import xgboost as xgb
from pydantic import Field

from graphsentinel.contracts.arrays import Columns, Floats, Mask
from graphsentinel.contracts.timing import Strict
from graphsentinel.detectors._tabular import Count, Fraction, demand_both_classes
from graphsentinel.detectors._tabular import sample as sample  # the planted detectors look for it here


class TreeSettings(Strict):
    trees: Count = 300
    depth: Count = 6
    learning_rate: Fraction = 0.1
    row_share: Fraction = 0.8  # that each tree sees
    column_share: Fraction = 0.8
    min_child_weight: float = Field(default=1, ge=0)
    l2: float = Field(default=1, ge=0)
    licit_fraction: Fraction = 1  # of the licit targets; the logits are corrected
    threads: Count = 1  # several models at once finish earlier than one with several threads


class Trees:
    """A binary XGBoost model that keeps its columns by name."""

    def __init__(self, booster: xgb.Booster) -> None:
        self._booster = booster

    @classmethod
    def fit(
        cls,
        rows: Columns,
        illicit: Mask,
        names: Sequence[str],
        settings: TreeSettings,
        seed: int,
    ) -> Self:
        """Fit on rows that `known_rows` has chosen, and keep their fraction to correct the logits."""
        demand_both_classes(illicit)
        matrix = xgb.DMatrix(rows, label=illicit.astype(np.float32), feature_names=list(names))
        options = {
            "objective": "binary:logistic",
            "tree_method": "hist",
            "max_depth": settings.depth,
            "eta": settings.learning_rate,
            "subsample": settings.row_share,
            "colsample_bytree": settings.column_share,
            "min_child_weight": settings.min_child_weight,
            "lambda": settings.l2,
            "nthread": settings.threads,
            "seed": seed,
        }
        booster = xgb.train(options, matrix, num_boost_round=settings.trees)
        booster.set_attr(licit_fraction=repr(settings.licit_fraction))
        return cls(booster)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._booster.feature_names or ())

    @property
    def epochs(self) -> int:
        return self._booster.num_boosted_rounds()

    @property
    def parameters(self) -> int:
        return sum(tree.count("leaf=") for tree in self._booster.get_dump())

    @property
    def _correction(self) -> float:
        """Undo in the logit the licit targets that were left out of training."""
        return math.log(float(self._booster.attr("licit_fraction") or 1))

    def _matrix(self, rows: Columns) -> xgb.DMatrix:
        return xgb.DMatrix(rows, feature_names=self._booster.feature_names)

    def logits(self, rows: Columns) -> Floats:
        margin = np.asarray(
            self._booster.predict(self._matrix(rows), output_margin=True),
            dtype=np.float64,
        )
        return margin + self._correction

    def contributions(self, rows: Columns) -> list[Mapping[str, float]]:
        """Return the exact Shapley value of each column. With `base` they add up to the logit."""
        names = [*self.names, "base"]
        values = np.asarray(
            self._booster.predict(self._matrix(rows), pred_contribs=True),
            dtype=np.float64,
        )
        values[:, -1] += self._correction
        return [dict(zip(names, row.tolist(), strict=True)) for row in values]

    def save(self, folder: Path) -> None:
        self._booster.save_model(folder / "trees.ubj")

    @classmethod
    def load(cls, folder: Path, threads: int) -> Self:
        """Open a saved model. XGBoost does not save its threads, and left to itself it takes every core."""
        return cls(xgb.Booster({"nthread": threads}, model_file=folder / "trees.ubj"))
