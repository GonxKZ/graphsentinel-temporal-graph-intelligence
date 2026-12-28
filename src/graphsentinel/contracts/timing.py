"""When a target is scored, and with which periods a model is trained and judged."""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from graphsentinel.contracts.arrays import Ints


class Moment(StrEnum):
    """`arrival`: only what happened before. `close`: also what is known once its window has ended."""

    ARRIVAL = "arrival"
    CLOSE = "close"


class Strict(BaseModel):
    """Base of everything that is read from a file or from the network."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class Timing(Strict):
    """When the decision is taken and up to which instant it looks. Nobody else computes a cut."""

    moment: Moment = Moment.ARRIVAL
    delay: int = Field(default=0, ge=0)  # minutes that a decision at close waits for later operations
    snapshot: int = Field(default=1, ge=1)  # on arrival, look only at stretches of this length already closed

    @model_validator(mode="after")
    def _possible(self) -> Self:
        if self.moment is Moment.ARRIVAL and self.delay:
            raise ValueError("a decision taken on arrival cannot wait")
        if self.moment is Moment.CLOSE and self.snapshot > 1:
            raise ValueError("a decision taken at close already sees every minute")
        return self

    def cuts(self, time: Ints) -> Ints:
        """Return, for each target, the instant before which everything is visible."""
        return time // self.snapshot * self.snapshot + self.delay


class Period(Strict):
    """Train on `train_start <= t < train_end` and measure on `score_start <= t < score_end`."""

    train_start: int
    train_end: int
    score_start: int
    score_end: int

    @model_validator(mode="after")
    def _in_order(self) -> Self:
        if not self.train_start < self.train_end <= self.score_start < self.score_end:
            raise ValueError("a period needs train_start < train_end <= score_start < score_end")
        return self
