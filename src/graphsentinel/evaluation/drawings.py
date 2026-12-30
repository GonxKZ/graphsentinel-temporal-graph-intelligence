"""What a figure shows, and whether the file that there is shows it. Only drawing it needs matplotlib."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from graphsentinel.evaluation import ExperimentError

type Stroke = list[tuple[float, float]]


@dataclass(frozen=True, slots=True)
class Lines:
    """Up to four things along time or along a parameter. A stroke is what one model said without a break."""

    title: str
    x: str
    panels: Mapping[str, Mapping[str, list[Stroke]]]  # each measure has its own scale
    context: Mapping[str, list[Stroke]]  # in grey, in the first panel


@dataclass(frozen=True, slots=True)
class Row:
    name: str
    value: float
    interval: tuple[float, float]
    seen: bool = True  # whether it can be told apart from the bar


@dataclass(frozen=True, slots=True)
class Intervals:
    """What each row is worth, and between which values it may be."""

    title: str
    rows: Sequence[Row]
    bar: tuple[str, float] | None = None  # what has to be passed


type Drawing = Lines | Intervals


def write(drawing: Drawing, path: Path) -> None:
    try:
        from graphsentinel.evaluation.figures import svg
    except ModuleNotFoundError as error:
        raise ExperimentError(f"drawing needs {error.name}: `uv sync --group figures`") from error
    text = svg(drawing)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{text}<!-- {_stamp(drawing, text)} -->\n", encoding="utf-8")


def is_up_to_date(drawing: Drawing, path: Path) -> bool:
    """Tell whether a file draws exactly this, without drawing it again."""
    if not path.is_file():
        return False
    text, _, stamp = path.read_text(encoding="utf-8").rpartition("<!-- ")
    return stamp == f"{_stamp(drawing, text)} -->\n"


def _stamp(drawing: Drawing, text: str) -> str:
    """Hash what is drawn and how it was drawn, so that a change in either is noticed."""
    return sha256(f"{json.dumps(asdict(drawing), sort_keys=True)}\n{text}".encode()).hexdigest()
