"""Writes in the documents the tables and figures that come from `results/`, between two marks.

    <!-- report: summary elliptic/layers metrics=average_precision,roc_auc -->
    <!-- /report -->

After `report:` go the kind, one of those in `tables.py`, the result and its options. A figure needs
`file=`, from the folder of the document. Nobody types a number: `--check` says which ones somebody did.
"""

import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from inspect import signature
from os.path import normpath
from pathlib import Path
from typing import Final

from pydantic import TypeAdapter, ValidationError

from graphsentinel.components import DATASETS
from graphsentinel.contracts.runs import Table
from graphsentinel.evaluation import ExperimentError
from graphsentinel.evaluation.drawings import Drawing, is_up_to_date
from graphsentinel.evaluation.drawings import write as draw
from graphsentinel.evaluation.plan import EXPERIMENTS
from graphsentinel.evaluation.results import RESULTS, ExperimentResult
from graphsentinel.evaluation.tables import FIGURES, TABLES

_OPEN: Final = re.compile(r"^<!-- report: (?P<asked>.*) -->$", re.MULTILINE)
_CLOSE: Final = "<!-- /report -->"
# The end of the columns that say which target, or which account, a row is about.
_ROW: Final = re.compile(
    r"(^|[\W_])(account|address|event|id|node|operation|payee|payer|target|transaction|txid)$", re.IGNORECASE
)
_KINDS: Final[TypeAdapter[ExperimentResult | Table]] = TypeAdapter(ExperimentResult | Table)


@dataclass(frozen=True, slots=True)
class _Block:
    """What a document has between two marks, and what the results say."""

    document: Path
    asked: str
    start: int  # where the text between the marks begins and ends
    end: int
    found: str
    wanted: str
    figure: tuple[Drawing, Path] | None

    @property
    def is_right(self) -> bool:
        return self.found == self.wanted and (self.figure is None or is_up_to_date(*self.figure))


class Report:
    """The documents of a repository and its results."""

    def __init__(self, root: Path) -> None:
        self._root = root
        folder = root / RESULTS
        self._results = {
            path.relative_to(folder).with_suffix("").as_posix(): self._read(path)
            for path in sorted(folder.rglob("*.json"))
        }

    def wrong(self, documents: Iterable[Path] = ()) -> list[str]:
        """Name every table and every figure that is not what the results say."""
        blocks = (block for path in self._documents(documents) for block in self._blocks(path))
        return [f"{one.document}: {one.asked}" for one in blocks if not one.is_right]

    def write(self, documents: Iterable[Path] = ()) -> list[Path]:
        """Put them right, and return the files that have changed."""
        changed: list[Path] = []
        for path in self._documents(documents):
            text = _text(path)
            for block in reversed([one for one in self._blocks(path) if not one.is_right]):
                text = text[: block.start] + block.wanted + text[block.end :]
                changed.append(path)
                if block.figure is not None:
                    draw(*block.figure)
                    changed.append(block.figure[1])
            if path in changed:
                path.write_text(text, encoding="utf-8")
        return list(dict.fromkeys(changed))

    def _documents(self, chosen: Iterable[Path]) -> list[Path]:
        found = list(chosen) or sorted([*self._root.glob("*.md"), *(self._root / "docs").rglob("*.md")])
        if not found:
            raise ExperimentError("there are no documents here: go to the root of the repository")
        return found

    def _read(self, path: Path) -> ExperimentResult | Table:
        """Read a result that still answers its experiment, or a table that may leave this machine."""
        try:
            found = _KINDS.validate_json(path.read_bytes())
        except ValidationError as error:
            raise ExperimentError(f"{path} is neither the result of an experiment nor a table") from error
        if isinstance(found, Table):
            _demand_that_it_may_be_published(found, path)
            return found
        file = self._root / EXPERIMENTS / f"{found.experiment}.toml"
        if not file.is_file() or sha256(file.read_bytes()).hexdigest() != found.file_sha256:
            raise ExperimentError(f"{path} answers what {file} no longer asks. Run it again")
        return found

    def _blocks(self, document: Path) -> Iterator[_Block]:
        text = _text(document)
        for mark in _OPEN.finditer(text):
            start, end = mark.end(), text.find(_CLOSE, mark.end())
            if end < 0 or _OPEN.search(text, start, end):
                raise ExperimentError(f"{document}: nothing closes `{mark['asked']}`")
            try:
                wanted, figure = self._answer(document, mark["asked"])
            except ExperimentError as error:
                raise ExperimentError(f"{document}: `{mark['asked']}`: {error}") from error
            yield _Block(document, mark["asked"], start, end, text[start:end], f"\n\n{wanted}\n", figure)

    def _answer(self, document: Path, asked: str) -> tuple[str, tuple[Drawing, Path] | None]:
        words = asked.split()
        if len(words) < 2:
            raise ExperimentError("a mark needs a kind and a result")
        kind, name, *given = words
        options = {option: value for option, _, value in (one.partition("=") for one in given)}
        if name not in self._results:
            raise ExperimentError(f"there is no {RESULTS}/{name}.json")
        result = self._results[name]
        if kind in TABLES:
            return _call(TABLES[kind], result, options), None
        if kind not in FIGURES:
            raise ExperimentError(f"there is no {kind!r}, but {', '.join((*TABLES, *FIGURES))}")
        file = options.pop("file", "")
        if not file.endswith(".svg"):
            raise ExperimentError("a figure needs `file=<name>.svg`")
        path = Path(normpath(document.parent / file))
        if not path.resolve().is_relative_to(self._root.resolve()):
            raise ExperimentError(f"{file} is out of the repository")
        drawing = _call(FIGURES[kind], result, options)
        return f"![{drawing.title}]({file})\n", (drawing, path)


def _text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as error:
        raise ExperimentError(f"{path}: {error.strerror}") from error


def _call[T](kind: Callable[..., T], result: ExperimentResult | Table, options: dict[str, str]) -> T:
    try:
        signature(kind).bind(result, **options)
    except TypeError as error:
        raise ExperimentError(str(error)) from error
    if isinstance(result, Table) and kind not in (TABLES["table"], FIGURES["lines"]):
        raise ExperimentError("it is a table, not the result of an experiment. Use `table` or `lines`")
    return kind(result, **options)


def _demand_that_it_may_be_published(table: Table, path: Path) -> None:
    """Refuse a table that tells one target from another when the licence of its data forbids it."""
    named = [name for name in table.columns if _ROW.search(name)]
    if not named:
        return
    if "dataset" not in table.columns:
        raise ExperimentError(f"{path} has one row for each {named[0]}, and no column `dataset` says whose")
    place = table.columns.index("dataset")
    for dataset in sorted({str(row[place]) for row in table.rows}):
        if not DATASETS.load(dataset).publication.rows:
            raise ExperimentError(f"{path} tells apart rows of {dataset}, and its licence keeps them here")
