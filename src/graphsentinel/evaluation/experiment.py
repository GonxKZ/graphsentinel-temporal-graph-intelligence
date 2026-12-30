"""What an experiment file says. Every variant is written out: there are no hidden grids."""

import re
from collections.abc import Iterable, Mapping
from typing import Annotated, Final, Literal, Self

from pydantic import Field, JsonValue, StringConstraints, model_validator

from graphsentinel.contracts.timing import Strict, Timing

_NAME: Final = r"[a-z0-9][a-z0-9.-]*"
type Name = Annotated[str, StringConstraints(pattern=rf"^{_NAME}$")]
type Seed = Annotated[int, Field(ge=0)]
type Position = Annotated[int, Field(ge=0)]


class Variant(Strict):
    name: Name
    detector: str
    params: Mapping[str, JsonValue] = Field(default_factory=dict[str, JsonValue])
    timing: Timing = Timing()
    control: str | None = None
    label_delay: int | None = Field(default=None, ge=0)  # if absent, the one of the file
    train_last: int | None = Field(default=None, ge=1)  # learn only from that much time before the end
    refit: Literal["once", "every_step"] = "once"  # again before each step, with what is known by then
    retrospective: bool = False
    score_on: str | None = None  # another data set of the same world, scored with this model as it is
    periods: tuple[Position, ...] | None = Field(default=None, min_length=1)  # in the list of the data set
    seeds: tuple[Seed, ...] | None = Field(default=None, min_length=1)  # if absent, those of the file


class Comparison(Strict):
    """A question, written before looking. The answer is computed, never typed."""

    name: Name
    question: str  # the hypothesis it answers
    variant: Name
    # Another variant of this file, one of another file (`<area>/<experiment>/<variant>`, and without the
    # area if it is the same), or a number.
    against: str | float
    metric: str = "average_precision"
    expects: Literal["better", "not_worse", "worse"] = "better"
    margin: float = Field(default=0, ge=0)  # better by more than this, or not worse by more than this
    family: Name = "main"  # those of a family are corrected together
    periods: tuple[Position, ...] | None = Field(default=None, min_length=1)  # that decide; all if absent

    @model_validator(mode="after")
    def _possible(self) -> Self:
        if isinstance(self.against, str) and not re.fullmatch(
            rf"(({_NAME}/)?{_NAME}/)?{_NAME}", self.against
        ):
            raise ValueError(f"{self.name}: {self.against!r} is not the name of a variant")
        if self.against == self.variant:
            raise ValueError(f"{self.name} compares {self.variant} with itself")
        if self.expects == "not_worse" and not self.margin:
            raise ValueError(f"{self.name} needs a margin: without one, not worse means better")
        return self


class ExperimentFile(Strict):
    dataset: str
    partition: Literal["validation", "test"] = "validation"
    seeds: tuple[Seed, ...] = Field(min_length=1)
    label_delay: int = Field(ge=0)
    calibration: str = "platt"
    strata: tuple[str, ...] = ()
    variant: tuple[Variant, ...] = Field(min_length=1)
    comparison: tuple[Comparison, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        names = [variant.name for variant in self.variant]
        if twice := _repeated(names):
            raise ValueError(f"two variants are called {twice}")
        if twice := _repeated(one.name for one in self.comparison):
            raise ValueError(f"two comparisons are called {twice}")
        if twice := _repeated(self.strata):
            raise ValueError(f"the targets are split by {twice} twice")
        for given in (self.seeds, *(variant.seeds or () for variant in self.variant)):
            if _repeated(given) is not None:
                raise ValueError("the same seed twice is the same training twice")
        for one in self.comparison:
            here = isinstance(one.against, str) and "/" not in one.against
            missing = {one.variant, *([one.against] if here else [])} - set(names)
            if missing:
                raise ValueError(
                    f"{one.name} compares {', '.join(map(str, missing))}, which is not a variant"
                )
        for variant in self.variant:
            if 0 < variant.timing.delay >= self.delay(variant):
                raise ValueError(
                    f"{variant.name} waits until its class is known, so there is nothing to predict"
                )
        return self

    def delay(self, variant: Variant) -> int:
        return self.label_delay if variant.label_delay is None else variant.label_delay


def _repeated[T](values: Iterable[T]) -> T | None:
    seen: set[T] = set()
    return next((value for value in values if value in seen or seen.add(value)), None)
