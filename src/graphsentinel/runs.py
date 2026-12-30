"""Keeps every training on this machine and finds it by what decided its result."""

import ast
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields, is_dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final, Literal, Self, cast

import numpy as np
import polars as pl
from polars.exceptions import PolarsError
from pydantic import Field, JsonValue, ValidationError

from graphsentinel.components import DETECTORS
from graphsentinel.contracts.arrays import Floats, Ints
from graphsentinel.contracts.datasets import World
from graphsentinel.contracts.detectors import Detector, FitReport
from graphsentinel.contracts.labels import Labels
from graphsentinel.contracts.releases import Sha256
from graphsentinel.contracts.runs import Provenance, RunRecord
from graphsentinel.contracts.timing import Period, Strict, Timing
from graphsentinel.errors import UserError
from graphsentinel.settings import data_root

_PACKAGE: Final = Path(__file__).parent
_REQUEST, _RECORD, _SCORES, _DETECTOR = "request.json", "record.json", "scores.parquet", "detector"


class RunError(UserError):
    """The folder of a training is not what was saved."""


class Request(Strict):
    """Everything that decides the result of a training, and nothing else: not even who asks for it."""

    detector: str
    params: Mapping[str, JsonValue]  # all of them, also the defaults
    control: str | None
    dataset: str
    dataset_sha256: Sha256
    partition: Literal["validation", "test"]
    retrospective: bool
    timing: Timing
    period: Period
    label_delay: int = Field(ge=0)
    train_last: int | None
    scored_on: str
    scored_on_sha256: Sha256
    seed: int
    code: Sha256  # of the modules that train and score

    def content(self) -> bytes:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, indent=1).encode()

    @property
    def sha256(self) -> str:
        """Name the run. It is also the SHA-256 of the file `request.json` that is kept with it."""
        return sha256(self.content()).hexdigest()


@dataclass(frozen=True, slots=True)
class Run:
    """A training that is already done."""

    folder: Path
    record: RunRecord

    def scores(self) -> tuple[Ints, Floats]:
        """Return the targets, in canonical order, and one logit for each."""
        try:
            table = pl.read_parquet(self.folder / _SCORES)
            targets, logits = (table[name].to_numpy() for name in ("target", "logit"))
        except (OSError, PolarsError) as error:
            raise RunError(f"{self.folder} is damaged. Delete it and run again: {error}") from error
        return targets, logits

    def detector(self) -> Detector[Any]:
        return DETECTORS.load(self.record.detector).load(self.folder / _DETECTOR)

    @classmethod
    def find(cls, request: Request) -> Self | None:
        """Return the training that somebody already did with exactly this request."""
        folder = data_root() / "runs" / request.sha256
        return cls.open(folder) if folder.exists() else None

    @classmethod
    def open(cls, folder: Path) -> Self:
        try:
            return cls(folder, RunRecord.model_validate_json((folder / _RECORD).read_bytes()))
        except (OSError, ValidationError) as error:
            raise RunError(f"{folder} is damaged. Delete it and run again: {error}") from error

    @classmethod
    def save(
        cls,
        request: Request,
        provenance: Provenance,
        report: FitReport,
        detector: Detector[Any],
        scores: tuple[Ints, Floats],
    ) -> Self:
        """Keep the detector, its scores and where they come from. The folder appears whole or not at all."""
        folder, (targets, logits) = data_root() / "runs" / request.sha256, scores
        folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder.parent, prefix=".unfinished-") as unfinished:
            draft = Path(unfinished) / folder.name
            draft.mkdir()
            detector.save(draft / _DETECTOR)
            pl.DataFrame({"target": targets, "logit": logits}).write_parquet(draft / _SCORES)
            record = RunRecord(
                run_sha256=request.sha256,
                provenance=provenance,
                **request.model_dump(exclude={"scored_on_sha256", "code"}),
                epochs=report.epochs,
                losses=report.losses,
                parameters=report.parameters,
                peak_memory_mb=report.peak_memory_mb,
                diagnostics=report.diagnostics,
                detector_sha256=_digest(draft / _DETECTOR),
                scored=len(targets),
            )
            (draft / _REQUEST).write_bytes(request.content())
            (draft / _RECORD).write_text(record.model_dump_json(indent=1) + "\n", encoding="utf-8")
            try:
                draft.rename(folder)
            except OSError:
                if not folder.exists():
                    raise  # otherwise somebody else finished the same training first, and theirs is kept
        return cls.open(folder)


def _digest(folder: Path) -> str:
    """Hash the files of a folder, with their names."""
    found = sha256()
    for path in sorted(one for one in folder.rglob("*") if one.is_file()):
        with path.open("rb") as file:
            found.update(f"{file_digest(file, 'sha256').hexdigest()}  {path.relative_to(folder)}\n".encode())
    return found.hexdigest()


def fingerprint(world: World) -> str:
    """Hash the data as they were loaded: a change in the tables, or in how they are read, is noticed."""
    found = sha256()
    for part in _parts(world):
        found.update(part)
    return found.hexdigest()


def _parts(value: object) -> Iterator[bytes | memoryview]:
    if isinstance(value, np.ndarray):
        array = cast(np.ndarray[Any, Any], value)
        yield f"{array.dtype.str}{array.shape}".encode()
        yield array.ravel().data
    elif isinstance(value, Labels) and not value.known().all():
        # What is stored behind an unknown class is nobody's business.
        known = np.flatnonzero(value.known())
        yield from _parts(known)
        yield from _parts(value.take(known))
    elif is_dataclass(value):
        for one in fields(value):
            yield one.name.encode()
            yield from _parts(getattr(value, one.name))
    else:
        yield repr(value).encode()


def code(*modules: str, alone: str) -> str:
    """Hash the source of some modules of this package and of all those that they use, and one more alone.

    Comments, blank lines and docstrings decide nothing, so they are left out. Of a package, everything
    counts: its modules are often found by their name while the program runs.
    """
    found: dict[str, str] = {}
    pending = [*modules]
    while pending:
        path = _path(name := pending.pop())
        if path is None or name in found:
            continue
        tree = _bare(path)
        found[name] = ast.dump(tree)
        pending += _used(tree, name if path.name == "__init__.py" else name.rpartition(".")[0])
        if path.name == "__init__.py" and path.parent != _PACKAGE:
            pending += [f"{name}.{one.stem}" for one in path.parent.glob("*.py") if one != path]
    if (path := _path(alone)) is None:
        raise LookupError(f"{alone} is not a module of this package")
    found[alone] = ast.dump(_bare(path))
    return sha256(json.dumps(found, sort_keys=True).encode()).hexdigest()


def _path(module: str) -> Path | None:
    """Return the file of a module of this package, or None if that name is something else."""
    root, *parts = module.split(".")
    if root != _PACKAGE.name:
        return None
    place = _PACKAGE.joinpath(*parts)
    files = (place / "__init__.py", place.with_suffix(".py"))
    return next((path for path in files if path.is_file()), None)


def _bare(path: Path) -> ast.Module:
    """Read a module without its docstrings. The tree has no comments and no blank lines."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) and (
            ast.get_docstring(node, clean=False) is not None
        ):
            del node.body[0]
    return tree


def _used(tree: ast.Module, package: str) -> Iterator[str]:
    """List the modules that this one imports, also inside its functions."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (one.name for one in node.names)
        elif isinstance(node, ast.ImportFrom):
            above = package.rsplit(".", node.level - 1)[0] if node.level else ""
            source = ".".join(filter(None, (above, node.module)))
            names = (f"{source}.{one.name}" for one in node.names)
            yield from (name if _path(name) else source for name in names)
