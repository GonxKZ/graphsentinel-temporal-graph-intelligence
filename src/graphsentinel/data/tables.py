"""Keeps the converted tables of each data set in a folder, with a manifest that says what they come from."""

import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final, Literal

import polars as pl
from polars.exceptions import PolarsError
from pydantic import ValidationError

from graphsentinel.contracts.releases import Sha256
from graphsentinel.contracts.timing import Strict
from graphsentinel.data import UNFINISHED, DataError
from graphsentinel.data.downloads import Inside, RemoteFile, digest, obtain

MANIFEST: Final = "manifest.json"
_logger = logging.getLogger(__name__)

type Converted = tuple[Mapping[str, pl.DataFrame], Mapping[str, int]]  # the tables, and what to count of them


class Manifest(Strict):
    """It holds neither dates nor machines: the same rows always give the same manifest."""

    # Raise it whenever the same original files would give other tables, also when it is the catalogue that
    # has changed. Nothing else says that the ones that somebody already made are old.
    version: Literal[1] = 1
    sources: Mapping[Inside, Sha256]  # original files, by their path among the downloads
    tables: Mapping[Inside, Sha256]
    counts: Mapping[str, int]


def prepare(
    folder: Path, downloads: Path, files: Sequence[RemoteFile], convert: Callable[..., Converted]
) -> None:
    """Convert these files into the tables of the folder, unless it already holds what they give."""
    try:
        if _comes_from(folder, files):
            _logger.info("%s was already prepared", folder.name)
            return
        paths = [obtain(file, downloads) for file in files]
        _logger.info("Converting %s", folder.name)
        frames, counts = convert(*paths)
        sources = {file.path: file.sha256 or digest(path) for file, path in zip(files, paths, strict=True)}
        write(folder, frames, sources=sources, counts=counts)
    except (OSError, PolarsError, UnicodeError) as error:  # with a full disk, Polars raises one of its own
        raise DataError(f"{folder.name} cannot be prepared: {error}") from error


def _comes_from(folder: Path, files: Sequence[RemoteFile]) -> bool:
    try:
        found = manifest(folder)
    except DataError:
        return False
    same = {file.path: file.sha256 or found.sources.get(file.path) for file in files} == found.sources
    return same and not list(altered(folder, found.tables))


def write(
    folder: Path,
    frames: Mapping[str, pl.DataFrame],
    *,
    sources: Mapping[str, str],
    counts: Mapping[str, int],
) -> None:
    """Replace the folder with these tables. The new one appears whole or it does not appear.

    The old one is taken away an instant before. A process that is killed right then leaves no tables, and
    they have to be made again.
    """
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=UNFINISHED) as unfinished:
        draft = Path(unfinished) / folder.name
        draft.mkdir()
        for name, frame in frames.items():
            frame.rechunk().write_parquet(draft / f"{name}.parquet")  # the chunks would change the bytes
        found = {path.name: digest(path) for path in sorted(draft.iterdir())}
        manifest = Manifest(sources=sources, tables=found, counts=counts)
        (draft / MANIFEST).write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        if folder.exists():
            folder.rename(draft.with_suffix(".replaced"))  # it is deleted with the temporary folder
        draft.rename(folder)


def manifest(folder: Path) -> Manifest:
    order = f"`graphsentinel data prepare {folder.name}`"
    try:
        found = Manifest.model_validate_json((folder / MANIFEST).read_bytes())
    except FileNotFoundError as error:
        raise DataError(f"{folder} has no tables yet: {order}") from error
    except ValidationError as error:
        raise DataError(f"{folder} was made by another version of the program: {order}") from error
    missing = [name for name in found.tables if not (folder / name).is_file()]
    if missing:
        raise DataError(f"{folder} lacks {', '.join(missing)}: {order}")
    return found


def read(folder: Path, name: str, columns: Sequence[str] | None = None) -> pl.DataFrame:
    path = folder / f"{name}.parquet"
    try:
        manifest(folder)
        return pl.read_parquet(path, columns=None if columns is None else list(columns))
    except (OSError, PolarsError) as error:
        order = f"`graphsentinel data verify {folder.name}`"
        raise DataError(f"{path} cannot be read: {error}. To know whether it has changed: {order}") from error


def altered(folder: Path, expected: Mapping[str, str]) -> Iterator[Path]:
    """Hash those files again. Delete the ones that have changed and say which they are."""
    for name, sha256 in expected.items():
        path = folder / name
        if path.exists() and digest(path) != sha256:
            _logger.warning("Deleting %s: it has changed", path)  # now, because what comes next may fail
            path.unlink()
            yield path
