"""What the scores and the inputs of a model looked like before it was released."""

from collections.abc import Mapping

from pydantic import Field

from graphsentinel.contracts.timing import Strict


class Span(Strict):
    low: float
    high: float

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high


class ColumnReference(Strict):
    """One input of the model over the whole reference."""

    edges: tuple[float, ...]  # inner limits of the bins; a categorical column uses its codes
    shares: tuple[float, ...]  # part of the reference in each bin, with the missing values at the end
    seen: Span  # lowest and highest value; outside it the model is guessing
    worst: float  # largest distance reached by a stretch of the reference itself


class DriftReference(Strict):
    """Ranges over equal stretches of the reference. A window to compare has to last the same."""

    stretch_minutes: int = Field(gt=0)
    score_mean: Span
    alert_rate: Span
    unknown_rate: Span
    late_rate: Span
    columns: Mapping[str, ColumnReference]
