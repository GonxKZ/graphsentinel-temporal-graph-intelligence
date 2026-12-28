"""How the columns get to a network. Trees read them as they are and do not need this."""

from collections.abc import Sequence
from typing import Self

import numpy as np

from graphsentinel.contracts.arrays import Columns
from graphsentinel.contracts.timing import Strict


class Scaling(Strict):
    """sign(z)·ln(1 + |z|), with z the column standardised with the mean and deviation of the training rows.

    The logarithm folds the tails: in Elliptic there are values at more than two hundred deviations. A null
    becomes the mean, and a column that had some in training gets another one that says where they were.
    """

    names: tuple[str, ...]
    means: tuple[float, ...]
    deviations: tuple[float, ...]
    missing: tuple[bool, ...]

    @classmethod
    def fit(cls, rows: Columns, names: Sequence[str]) -> Self:
        values, there = rows.astype(np.float64), ~np.isnan(rows)
        counts = np.maximum(there.sum(axis=0), 1)
        means = np.where(there, values, 0).sum(axis=0) / counts
        deviations = np.sqrt((np.where(there, values - means, 0) ** 2).sum(axis=0) / counts)
        return cls(
            names=tuple(names),
            means=tuple(means.tolist()),
            deviations=tuple(np.where(deviations > 0, deviations, 1).tolist()),
            missing=tuple((~there).any(axis=0).tolist()),
        )

    @property
    def outputs(self) -> tuple[str, ...]:
        """Name the columns that `apply` returns."""
        absent = (f"{name}_missing" for name, some in zip(self.names, self.missing, strict=True) if some)
        return (*self.names, *absent)

    def apply(self, rows: Columns, names: Sequence[str]) -> Columns:
        if tuple(names) != self.names:
            raise ValueError(f"it learnt from the columns {', '.join(self.names)}, not {', '.join(names)}")
        z = (rows.astype(np.float64) - np.array(self.means)) / np.array(self.deviations)
        folded = np.sign(z) * np.log1p(np.abs(z))
        absent = np.isnan(rows)[:, np.array(self.missing, dtype=np.bool_)]
        return np.concatenate([np.nan_to_num(folded), absent], axis=1).astype(np.float32)
