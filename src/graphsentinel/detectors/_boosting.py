"""Shared by the detectors built on XGBoost."""

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import xgboost as xgb
from pydantic import Field

from graphsentinel.contracts.arrays import Columns, Floats, Mask
from graphsentinel.contracts.timing import Strict


class TreeSettings(Strict):
    trees: int = Field(default=300, ge=1)
    depth: int = Field(default=6, ge=1)
    learning_rate: float = Field(default=0.1, gt=0, le=1)
    sampling: float = Field(default=0.8, gt=0, le=1)  # of rows and of columns, for each tree
    licit_fraction: float = Field(default=1, gt=0, le=1)  # of the licit targets; the logits are corrected
    threads: int = Field(default=4, ge=1)


def sample(illicit: Mask, licit_fraction: float, seed: int) -> Mask:
    """Keep every illicit target and that part of the others."""
    return illicit | (np.random.default_rng(seed).random(len(illicit)) < licit_fraction)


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
    ) -> "Trees":
        """Fit on rows already sampled with `sample`, whose fraction is kept to correct the logits."""
        if illicit.all() or not illicit.any():
            raise ValueError("there is nothing to learn without known targets of both classes")
        matrix = xgb.DMatrix(rows, label=illicit.astype(np.float32), feature_names=list(names))
        options = {
            "objective": "binary:logistic",
            "tree_method": "hist",
            "max_depth": settings.depth,
            "eta": settings.learning_rate,
            "subsample": settings.sampling,
            "colsample_bytree": settings.sampling,
            "nthread": settings.threads,
            "seed": seed,
        }
        booster = xgb.train(options, matrix, num_boost_round=settings.trees)
        booster.set_attr(licit_fraction=repr(settings.licit_fraction))
        return cls(booster)

    @property
    def _correction(self) -> float:
        """Undo in the logit the licit targets that were left out of training."""
        return math.log(float(self._booster.attr("licit_fraction") or 1))

    @property
    def leaves(self) -> int:
        return sum(tree.count("leaf=") for tree in self._booster.get_dump())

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
        names = [*(self._booster.feature_names or ()), "base"]
        values = np.asarray(
            self._booster.predict(self._matrix(rows), pred_contribs=True),
            dtype=np.float64,
        )
        values[:, -1] += self._correction
        return [dict(zip(names, row.tolist(), strict=True)) for row in values]

    def save(self, path: Path) -> None:
        self._booster.save_model(path)

    @classmethod
    def load(cls, path: Path) -> "Trees":
        return cls(xgb.Booster(model_file=path))
