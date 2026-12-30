"""What is known of the original files, written in TOML: where they are and what their columns mean."""

from pathlib import Path
from typing import Final, Literal

from pydantic import Field

from graphsentinel.contracts.arrays import Columns
from graphsentinel.contracts.timing import Strict

FOLDER: Final = Path(__file__).parent


class Scale(Strict):
    """How to read a column that was published standardized."""

    unit: str
    mean: float
    deviation: float = Field(gt=0)

    def value(self, column: Columns | float) -> Columns | float:
        return column * self.deviation + self.mean


class Column(Strict):
    # `close`: known when its time step ends. `retrospective`: computed later, with what nobody knew yet.
    available: Literal["arrival", "close", "retrospective"]
    meaning: str | None = None  # None: nobody has identified it
    original: Scale | None = None
    by_default: bool = True  # False: a detector only receives it when somebody asks for it by its name
